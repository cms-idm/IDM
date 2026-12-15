from __future__ import with_statement
import coffea
from coffea.nanoevents import NanoEventsFactory, NanoAODSchema, BaseSchema
from coffea import processor
import uproot
import awkward as ak
#import vector
#vector.register_awkward()
import numba as nb
import awkward.numba
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import time
import importlib
import pandas as pd
from XRootD import client
NanoAODSchema.warn_missing_crossrefs = False
import xgboost as xgb
import correctionlib
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../trainBDT"))
from feature_sets import FEATURE_SETS
# Don't put analysisTools/ itself on sys.path: its analysisTools.py would then shadow the
# analysisTools namespace package in spawned (futures/loky) workers.
try:
    from analysisTools.cmsswParticlePropagator import ecalEntranceEtaPhi
except ModuleNotFoundError:  # imported as top-level analysisSubroutines (../analysisTools on sys.path)
    from cmsswParticlePropagator import ecalEntranceEtaPhi

# Helper functions
def deltaPhi(v1,v2):
    # copy of the ROOT RVec DeltaPhi function
    # see here https://root.cern/doc/master/RVec_8hxx_source.html#l02742
    M_PI = 3.14159265358979323846264338328
    dPhi = np.fmod(v1-v2,2*M_PI)
    under = ak.values_astype(dPhi < -1*M_PI,np.float32)
    over = ak.values_astype(dPhi > M_PI,np.float32)
    fine = ak.values_astype((dPhi <= M_PI) & (dPhi >= -1*M_PI),np.float32)
    output = fine*dPhi + under*(dPhi + 2.0*M_PI) + over*(dPhi - 2.0*M_PI)
    return output

def deltaR(eta1,phi1,eta2,phi2):
    return np.sqrt((eta1-eta2)**2 + deltaPhi(phi1,phi2)**2)

@nb.njit()
def deltaPhiSingle(phi1,phi2):
    M_PI = 3.14159265358979323846264338328
    dPhi = np.fmod(phi1-phi2,2*M_PI)
    if dPhi < -1*M_PI:
        dPhi += 2*M_PI
    elif dPhi > M_PI:
        dPhi -= 2*M_PI
    return dPhi

@nb.njit()
def deltaRSingle(eta1,phi1,eta2,phi2):
    return np.sqrt((eta1-eta2)**2 + deltaPhiSingle(phi1,phi2)**2)

def runJitOutput(func,*args):
    b = ak.ArrayBuilder()
    func(b,*args)
    out = b.snapshot()
    del b
    return out

# Routines to produce additional variables (e.g. best vertex, good electrons, etc) for cuts
def electronJetSeparation(events):
    """
    Function to compute angular separations between electrons and jets
    """
    j0_eta = events.PFJet.eta[:,0]
    j0_phi = events.PFJet.phi[:,0]
    j1_eta = ak.fill_none(ak.pad_none(events.PFJet.eta,2),-999)[:,1]
    j1_phi = ak.fill_none(ak.pad_none(events.PFJet.phi,2),-999)[:,1]

    # Defining some extra branches for electron/low-pT electrons
    events["Electron","dRj0"] = np.sqrt(deltaPhi(events.Electron.phi,j0_phi)**2 + (events.Electron.eta-j0_eta)**2)
    events["Electron","dPhij0"] = np.abs(deltaPhi(events.Electron.phi,j0_phi))
    events["Electron","dRj1"] = np.sqrt(deltaPhi(events.Electron.phi,j1_phi)**2 + (events.Electron.eta-j1_eta)**2)
    events["Electron","dPhij1"] = ak.where(j1_phi != -999, ak.fill_none(ak.firsts(np.abs(deltaPhi(events.Electron.phi,j1_phi))),999), 999)
    events["Electron","mindRj"] = np.minimum(events.Electron.dRj0,events.Electron.dRj1)
    events["Electron","mindPhiJ"] = np.minimum(events.Electron.dPhij0,events.Electron.dPhij1)
    
    events["LptElectron","dRj0"] = np.sqrt(deltaPhi(events.LptElectron.phi,j0_phi)**2 + (events.LptElectron.eta-j0_eta)**2)
    events["LptElectron","dPhij0"] = np.abs(deltaPhi(events.LptElectron.phi,j0_phi))
    events["LptElectron","dRj1"] = np.sqrt(deltaPhi(events.LptElectron.phi,j1_phi)**2 + (events.LptElectron.eta-j1_eta)**2)
    events["LptElectron","dPhij1"] = ak.where(j1_phi != -999, ak.fill_none(ak.firsts(np.abs(deltaPhi(events.LptElectron.phi,j1_phi))),999), 999)
    events["LptElectron","mindRj"] = np.minimum(events.LptElectron.dRj0,events.LptElectron.dRj1)
    events["LptElectron","mindPhiJ"] = np.minimum(events.LptElectron.dPhij0,events.LptElectron.dPhij1)

def electronID(events,info):
    """
    Function to tag electrons as good/bad according to cuts we define
    """
    eles = events.Electron
    lpt_eles = events.LptElectron

    # define branches with the same name to store relevant MVA ID score for electrons/low-pT electrons
    events['Electron','IDscore'] = ak.zeros_like(eles.pt) # 'loose' mva score for regular electrons (just a dummy value)
    events['LptElectron','IDscore'] = lpt_eles.ID # use the actual MVA score for low-pT electrons

    # lowpT ID
    lpt_ele_kinematic_cut = (lpt_eles.pt > 1) & (np.abs(lpt_eles.eta) < 2.4)
    lpt_ele_id_cut = lpt_eles.pt > 0 # dummy always True
    events["LptElectron","passID"] = lpt_ele_kinematic_cut & lpt_ele_id_cut & (lpt_eles.mindRj > 0.4)
    events["LptElectron","passIDBasic"] = lpt_ele_kinematic_cut & lpt_ele_id_cut

    # AllLptElectron ID (same definition as LptElectron) -- needed for lptvtx good-vertex selection,
    # since lptvtx.e1/e2 are always drawn from AllLptElectron rather than LptElectron.
    # Not present in every ntuple era (e.g. 2018) -- skip rather than crash.
    if 'AllLptElectron' in events.fields:
        all_lpt_eles = events.AllLptElectron
        events['AllLptElectron','mindRj'] = ak.fill_none(ak.min(all_lpt_eles.dRJets,axis=-1),999)
        alpt_ele_kinematic_cut = (all_lpt_eles.pt > 1) & (np.abs(all_lpt_eles.eta) < 2.4)
        alpt_ele_id_cut = all_lpt_eles.pt > 0 # dummy always True
        events["AllLptElectron","passID"] = alpt_ele_kinematic_cut & alpt_ele_id_cut & (events.AllLptElectron.mindRj > 0.4)
        events["AllLptElectron","passIDBasic"] = alpt_ele_kinematic_cut & alpt_ele_id_cut

    # regular ID
    """if info['type'] == 'signal':
        ele_kinematic_cut = (eles.pt > 1) & (np.abs(eles.eta) < 2.4)
        ele_id_cut = eles.IDcutLoose==1
        getLptMatchInfoForReg(events)
        events["Electron","passIDTemp"] = ele_kinematic_cut & ele_id_cut & (eles.mindRj > 0.4)
        events["Electron","passIDBasicTemp"] = ele_kinematic_cut & ele_id_cut
        
        events["Electron","passEitherID"] = ak.values_astype(events.Electron.passIDTemp | events.Electron.lptMatchPassID,bool)
        events["Electron","passEitherIDBasic"] = ak.values_astype(events.Electron.passIDBasicTemp | events.Electron.lptMatchPassIDBasic,bool)
        events["LptElectron","passEitherID"] = ak.values_astype(events.LptElectron.passID,bool)
        events["LptElectron","passEitherIDBasic"] = ak.values_astype(events.LptElectron.passIDBasic,bool)

        events["Electron","passID"] = events.Electron.passEitherID
        events["Electron","passIDBasic"] = events.Electron.passEitherIDBasic
    else:
        ele_kinematic_cut = (eles.pt > 1) & (np.abs(eles.eta) < 2.4)
        ele_id_cut = eles.IDcutLoose==1
        events["Electron","passID"] = ele_kinematic_cut & ele_id_cut & (eles.mindRj > 0.4)
        events["Electron","passIDBasic"] = ele_kinematic_cut & ele_id_cut"""
    ele_kinematic_cut = (eles.pt > 1) & (np.abs(eles.eta) < 2.4)
    #ele_id_cut = eles.IDcutLoose == 1
    ele_id_cut = eles.IDmva90 == 1
    events["Electron","passID"] = ele_kinematic_cut & ele_id_cut & (eles.mindRj > 0.4)
    events["Electron","passIDBasic"] = ele_kinematic_cut & ele_id_cut
    
def defineGoodAptrkCandidates(events,version='v1_Nov2026'):
    """
    Tag "good" aptrk candidates among AllLptElectron and store all
    of them (every passing electron, with all of its fields) as
    events.aptrk_candidates, with their per-event count as
    events.nAptrkCandidates. Use selectBestAptrkCandidate to pick one per
    event. Every version requires AllLptElectron.passID (set by electronID,
    which must run first); the additional criteria depend on `version`:

    none -- no additional requirement beyond passID.

    v0_iso -- isolation only:
      - dR >= 0.4 to the nearest other AllLptElectron (self excluded)
      - dR >= 0.4 to the nearest PFJet with pt > 30, ignoring any jet that is
        the electron itself (dR < 0.1 and pT(e)/pT(jet) > 0.3) -- a merged ee
        pair is often clustered into a PFJet of its own

    v1_Nov2026 -- an AllLptElectron is good iff:
      - dR > 0.2 to the nearest other AllLptElectron (self excluded)
      - dR > 0.4 to the nearest PFJet with pt > 30, ignoring self-jet
      - |dxy| > 0.001 cm (10 microns)
      - log10(|dxy/dz|) > -3
      - cos(dPhi(e, ptmiss)) > 0.2
      - track chi2 < 15

    Signal only (GenEle present): AllLptElectron.isGenAptrk (and so
    aptrk_candidates.isGenAptrk) marks the gen-truth aptrk electron in events
    whose truth_category is 'aptrk' -- see setEventTruthCats, which is run
    here if it hasn't been already.
    """
    eles = events.AllLptElectron

    # dR to nearest other AllLptElectron in the same event (self excluded)
    idx = ak.local_index(eles,axis=1)
    dr_ee = deltaR(eles.eta[:,:,None],eles.phi[:,:,None],eles.eta[:,None,:],eles.phi[:,None,:])
    dr_ee = ak.where(idx[:,:,None] == idx[:,None,:],np.inf,dr_ee)
    min_dr_ee = ak.fill_none(ak.min(dr_ee,axis=-1),999)

    # dR to nearest PFJet with pt > 30, ignoring the jet that is the
    # electron itself (dR < 0.1 and pT(e)/pT(jet) > 0.3)
    jets = events.PFJet
    jets = jets[jets.pt > 30]
    dr_ej = deltaR(eles.eta[:,:,None],eles.phi[:,:,None],jets.eta[:,None,:],jets.phi[:,None,:])
    self_jet = (dr_ej < 0.1) & (eles.pt[:,:,None]/jets.pt[:,None,:] > 0.3)
    dr_ej = ak.where(self_jet,np.inf,dr_ej)
    min_dr_j = ak.fill_none(ak.min(dr_ej,axis=-1),999)
    abs_dxy = np.abs(eles.dxy)
    log_dxy_dz = np.log10(abs_dxy/np.abs(eles.dz))
    cos_dphi_met = np.cos(deltaPhi(eles.phi,events.PFMET.phi))

    ele_iso = min_dr_ee > 0.2
    jet_iso = min_dr_j > 0.4
    dxy = abs_dxy > 0.001
    logdxydz = log_dxy_dz > -3
    met_dphi = cos_dphi_met > 0.2
    chi2 = eles.trkChi2 < 15

    if version == 'none':
        events['AllLptElectron','isGoodAptrk'] = ak.values_astype(ak.ones_like(eles.pt),bool)
    elif version == 'v0_iso':
        events['AllLptElectron','isGoodAptrk'] = (min_dr_ee >= 0.4) & (min_dr_j >= 0.4)
    elif version == 'v1_Nov2026':
        events['AllLptElectron','isGoodAptrk'] = ele_iso & jet_iso & dxy & logdxydz & met_dphi & chi2
    else:
        raise ValueError(f"defineGoodAptrkCandidates: unknown version '{version}'")

    # all versions: candidates must also pass the electron ID defined in electronID
    events['AllLptElectron','isGoodAptrk'] = events.AllLptElectron.isGoodAptrk & events.AllLptElectron.passID

    if 'GenEle' in events.fields and 'isGenAptrk' not in events.AllLptElectron.fields:
        setEventTruthCats(events)

    events.__setitem__("aptrk_candidates",events.AllLptElectron[events.AllLptElectron.isGoodAptrk])
    events.__setitem__("nAptrkCandidates",ak.count(events.aptrk_candidates.pt,axis=1))

def selectBestAptrkCandidate(events,version='v1_Nov2026'):
    """
    Pick one aptrk candidate per event from events.aptrk_candidates
    (see defineGoodAptrkCandidates). Stored as events.best_aptrk, the
    selected AllLptElectron record (all fields intact), or None if the event
    has no candidates. `version` should match the one passed to
    defineGoodAptrkCandidates; the ranking depends on it:

    none, v0_iso, v1_Nov2026 -- smallest |dPhi(e, ptmiss)|
    """
    cands = events.aptrk_candidates
    if version in ('none','v0_iso','v1_Nov2026'):
        score = np.abs(deltaPhi(cands.phi,events.PFMET.phi))
    else:
        raise ValueError(f"selectBestAptrkCandidate: unknown version '{version}'")
    best_aptrk = ak.firsts(cands[ak.argmin(score,axis=1,keepdims=True)])
    events.__setitem__("best_aptrk",best_aptrk)

def computeAptrkVars(events,good_aptrk='v1_Nov2026'):
    """
    Run defineGoodAptrkCandidates and selectBestAptrkCandidate with version
    good_aptrk. Needs electronID first. No-op without AllLptElectron.
    """
    if 'AllLptElectron' not in events.fields:
        return
    defineGoodAptrkCandidates(events,version=good_aptrk)
    selectBestAptrkCandidate(events,version=good_aptrk)

TRUTH_MATCH_DR = 0.1
# ECAL entrance surface used by ecalEntranceVariables (cmsswParticlePropagator):
# barrel radius and endcap |z|, in cm, and the CMS solenoid field in T
_ECAL_R_CM, _ECAL_Z_CM, _BFIELD_T = 129.0, 320.9, 3.8

def _ecalBendPhi(pt, ecal_eta):
    """Azimuthal bending (rad, unsigned) of a track of transverse momentum pt
    (GeV) from the beamline to the ECAL entrance at pseudorapidity ecal_eta:
    asin(0.3 B r / (2 pT)), with r the transverse radius of the entrance
    point (barrel radius, or the endcap face radius |z|/|sinh(eta)|).
    Origin at the beamline, so displacement is ignored. Saturates at pi/2 for
    tracks that curl up before reaching r.
    """
    r_m = np.minimum(_ECAL_R_CM, _ECAL_Z_CM / np.abs(np.sinh(ecal_eta))) / 100.
    pt_safe = ak.where(pt > 0, pt, np.nan)
    return np.arcsin(np.minimum(1., 0.3 * _BFIELD_T * r_m / (2. * pt_safe)))

def truthMatch(reco, gen):
    """
    Gen-match definition shared by every setEventTruthCats category. Gen and
    reco are compared at the ECAL surface: the gen's ecalEta/ecalPhi against
    the reco object's ecalEta/ecalPhi (both set by ecalEntranceVariables),
    or the reco object's eta/phi if it has no ecalEta (photons, whose eta/phi
    already points from the PV to the supercluster).

    Photons (no ecalEta): plain cone, dR < TRUTH_MATCH_DR.
    Tracks (ecalEta present): a mismeasured track pT changes only the bending
    to the ECAL, i.e. shifts the extrapolated position in phi, not eta. The
    window is therefore widened in phi by the difference in bending between
    the reco and the gen pT (_ecalBendPhi, evaluated at the gen's ECAL eta):
        |dEta| < TRUTH_MATCH_DR  and
        |dPhi| < TRUTH_MATCH_DR + |bend(pT_reco) - bend(pT_gen)|
    Without this, a partner whose pT is under-measured by ~2x lands
    0.1-0.35 in phi from its gen at the ECAL and fails the match, so a
    resolved pair is categorized as aptrk.

      reco -- jagged per-event object collection (e.g. events.AllLptElectron,
              events.Photon)
      gen  -- one gen particle per event (events.GenEle or events.GenPos)
    Returns (mask, score), both shaped like reco:
      mask  -- bool, inside the window above
      score -- dR at the ECAL surface, lower = better (not the window, so
               electron and photon scores stay comparable); inf where it
               can't be computed (gen or reco propagation failed, ecalEta NaN)
    pT and charge requirements are applied by the categories themselves, not
    here.
    """
    if 'ecalEta' in reco.fields:
        reco_eta, reco_phi = reco.ecalEta, reco.ecalPhi
    else:
        reco_eta, reco_phi = reco.eta, reco.phi
    dr = deltaR(reco_eta, reco_phi, gen.ecalEta, gen.ecalPhi)
    score = ak.where(np.isnan(dr), np.inf, dr)
    if 'ecalEta' not in reco.fields:
        return score < TRUTH_MATCH_DR, score

    deta = np.abs(reco_eta - gen.ecalEta)
    dphi = np.abs(deltaPhi(reco_phi, gen.ecalPhi))
    dphi_max = TRUTH_MATCH_DR + np.abs(_ecalBendPhi(reco.pt, gen.ecalEta)
                                       - _ecalBendPhi(gen.pt, gen.ecalEta))
    # NaN anywhere (failed propagation) compares False -> no match
    mask = (deta < TRUTH_MATCH_DR) & (dphi < dphi_max) & np.isfinite(score)
    return mask, score

# setEventTruthCats category names, in priority order (first one that applies wins)
# aptrk: a Photon within this dR of an electron's supercluster (Photon eta/phi
# vs AllLptElectron scEta/scPhi) is taken to be that electron's own ECAL cluster
SAME_CLUSTER_DR = 0.05

TRUTH_CATS = ['vertexed','resolved','aptrk','merged_photon','ele_photon','two_photon',
              'single_photon','zero','other']

def setEventTruthCats(events):
    """
    Set events.truth_category: one string per event naming the first of these
    truth categories that applies (earlier entries take priority). Signal MC
    only: no-op if GenEle isn't present. "Matched" always means truthMatch.
    pT within 100% means |pT(reco) - pT(gen)|/pT(gen) < 1.

    vertexed      -- at least one good lptvtx (defineGoodLptVertices, version
                     'v15acr'), and the selected (lowest-chi2) one is
                     truth-matched (sel_lptvtx.isMatched)
    resolved      -- GenEle and GenPos each matched to a different AllLptElectron,
                     each with pT within 100% of its gen and the same charge
    aptrk         -- one gen matched to an AllLptElectron with pT within 100%
                     of that gen and the same charge, and the other gen matched
                     to no other AllLptElectron and no Photon other than the
                     electron's own ECAL cluster (Photon within SAME_CLUSTER_DR
                     of the electron's scEta/scPhi). The other gen may match the
                     same electron (merged) or nothing (single)
    merged_photon -- one Photon matched to both gens; for each gen, no other AllLptElectron or Photon has a
                     better (lower) match score; reco pT within 100% of the
                     leading gen pT or of the gen pT sum
    ele_photon    -- one gen matched to an AllLptElectron with pT within 100% and
                     the same charge, the other gen matched to a Photon with pT
                     within 100%
    two_photon    -- GenEle and GenPos each matched to a different Photon, each
                     with pT within 100% of its gen
    single_photon -- one gen matched to a Photon with pT within 100%, and the
                     other gen matched to no AllLptElectron and no other Photon
    zero          -- neither gen matched to any AllLptElectron or Photon
    other         -- none of the above

    Side effect: the vertexed step (re)sets lptvtx.isGood, good_lptvtx,
    nGoodLptVtx and sel_lptvtx using version 'v15acr'. Needs
    AllLptElectron.passID (electronID) to have run. Runs ecalEntranceVariables
    if GenEle.ecalEta isn't set yet.
    """
    if 'GenEle' not in events.fields:
        return
    if 'ecalEta' not in events.GenEle.fields:
        ecalEntranceVariables(events)

    ge, gp = events.GenEle, events.GenPos
    eles, phos = events.AllLptElectron, events.Photon

    def _pt_ok(obj_pt, gen_pt):
        return np.abs(obj_pt - gen_pt) / gen_pt < 1.0

    def _best(mask, score):
        # per-event lowest score among matched objects (inf if none)
        return ak.fill_none(ak.min(ak.where(mask, score, np.inf), axis=1), np.inf)

    def _n(mask):
        return ak.sum(mask, axis=1)

    # vertexed: lowest-chi2 good lptvtx is truth-matched
    if 'e1' not in events.lptvtx.fields:
        lptvtxElectronConnection(events)
    defineGoodLptVertices(events, version='v15acr')
    selectBestLptVertex(events)
    vertexed = (events.nGoodLptVtx > 0) & ak.fill_none(events.sel_lptvtx.isMatched, False)

    mE_ge, sE_ge = truthMatch(eles, ge)
    mE_gp, sE_gp = truthMatch(eles, gp)
    mP_ge, sP_ge = truthMatch(phos, ge)
    mP_gp, sP_gp = truthMatch(phos, gp)

    gen_sum_pt  = ge.pt + gp.pt
    gen_lead_pt = np.maximum(ge.pt, gp.pt)

    # best match score per gen over all AllLptElectrons and Photons
    best_ge = np.minimum(_best(mE_ge, sE_ge), _best(mP_ge, sP_ge))
    best_gp = np.minimum(_best(mE_gp, sE_gp), _best(mP_gp, sP_gp))

    # resolved: the charge requirement (-1 for GenEle, +1 for GenPos) means
    # one electron can't satisfy both, so the two electrons are automatically different
    ele_ge = mE_ge & _pt_ok(eles.pt, ge.pt) & (eles.charge == -1)
    ele_gp = mE_gp & _pt_ok(eles.pt, gp.pt) & (eles.charge == +1)
    resolved = ak.any(ele_ge, axis=1) & ak.any(ele_gp, axis=1)

    # aptrk: electron i good for one gen; other gen matched to no electron
    # except i (so i may be merged), and to no photon except ones that are
    # i's own ECAL cluster (photon within SAME_CLUSTER_DR of i's supercluster)
    pairs = ak.cartesian({'e': eles,
                          'p': ak.zip({'eta': phos.eta, 'phi': phos.phi,
                                       'm_ge': mP_ge, 'm_gp': mP_gp})},
                         nested=True)  # [event][electron][photon]
    same_cluster = deltaR(pairs.p.eta, pairs.p.phi, pairs.e.scEta, pairs.e.scPhi) < SAME_CLUSTER_DR
    # per electron: photons matched to each gen that are not that electron's cluster
    nP_ge_other = ak.sum(pairs.p.m_ge & ~same_cluster, axis=2)
    nP_gp_other = ak.sum(pairs.p.m_gp & ~same_cluster, axis=2)
    aptrk_i = (
        (ele_ge & (_n(mE_gp) - mE_gp == 0) & (nP_gp_other == 0)) |
        (ele_gp & (_n(mE_ge) - mE_ge == 0) & (nP_ge_other == 0))
    )
    aptrk = ak.any(aptrk_i, axis=1)

    # merged_photon: one Photon is the best (or tied-best) match for both gens
    merged_photon = ak.any(mP_ge & mP_gp
                           & (sP_ge <= best_ge) & (sP_gp <= best_gp)
                           & (_pt_ok(phos.pt, gen_lead_pt) | _pt_ok(phos.pt, gen_sum_pt)),
                           axis=1)

    pho_ge = mP_ge & _pt_ok(phos.pt, ge.pt)
    pho_gp = mP_gp & _pt_ok(phos.pt, gp.pt)

    # ele_photon: good electron for one gen, good photon for the other
    # (different collections, so automatically different objects)
    ele_photon = (
        (ak.any(ele_ge, axis=1) & ak.any(pho_gp, axis=1)) |
        (ak.any(ele_gp, axis=1) & ak.any(pho_ge, axis=1))
    )

    # two_photon: good photon for each gen, and they are different photons.
    # Photons have no charge cut, so one photon can pass both; the only case
    # with no distinct pair is when each gen has exactly one good photon and
    # it's the same one.
    n_pho_ge, n_pho_gp = _n(pho_ge), _n(pho_gp)
    two_photon = ((n_pho_ge > 0) & (n_pho_gp > 0)
                  & ~((n_pho_ge == 1) & (n_pho_gp == 1) & ak.any(pho_ge & pho_gp, axis=1)))

    # single_photon: photon j good for one gen; other gen matched to no
    # electron, and to no photon except j
    single_photon = (
        ak.any(pho_ge & (_n(mP_gp) - mP_gp == 0) & (_n(mE_gp) == 0), axis=1) |
        ak.any(pho_gp & (_n(mP_ge) - mP_ge == 0) & (_n(mE_ge) == 0), axis=1)
    )

    zero = ~ak.any(mE_ge | mE_gp, axis=1) & ~ak.any(mP_ge | mP_gp, axis=1)

    flags = [vertexed, resolved, aptrk, merged_photon, ele_photon, two_photon,
             single_photon, zero]
    flags = [ak.to_numpy(ak.fill_none(f, False)).astype(bool) for f in flags]
    codes = np.select(flags, np.arange(len(flags)), default=len(flags))
    events['truth_category'] = ak.Array(np.array(TRUTH_CATS)[codes].tolist())
    # per electron: the aptrk electron, in an event whose (priority-ordered)
    # category is aptrk, i.e. not vertexed or resolved
    events['AllLptElectron', 'isGenAptrk'] = aptrk_i & (events.truth_category == 'aptrk')

def setEventTruthNMatches(events):
    """
    Set per-event counts (0, 1 or 2) of reco objects gen-matched to GenEle/GenPos,
    using the same "good" match definitions as setEventTruthCats:
      electron -- AllLptElectron, truthMatch, pT within 100% of the gen, same charge
                  (-1 for GenEle, +1 for GenPos)
      photon   -- Photon, truthMatch, pT within 100% of the gen
    Each gen picks its single best (lowest-dR) good match; the count is the number
    of distinct objects picked, so one object that is best for both gens (merged)
    counts once.

      events.nRecoEleMatches -- best match searched among AllLptElectrons only
      events.nRecoPhoMatches -- best match searched among Photons only
      events.nRecoMatches    -- best match searched among AllLptElectrons and Photons
                                together (an electron wins a dR tie), so this is
                                not in general nRecoEleMatches + nRecoPhoMatches

    Signal MC only: no-op if GenEle isn't present. Runs ecalEntranceVariables if
    GenEle.ecalEta isn't set yet.
    """
    if 'GenEle' not in events.fields:
        return
    if 'ecalEta' not in events.GenEle.fields:
        ecalEntranceVariables(events)

    ge, gp = events.GenEle, events.GenPos
    eles, phos = events.AllLptElectron, events.Photon

    def _pt_ok(obj_pt, gen_pt):
        return np.abs(obj_pt - gen_pt) / gen_pt < 1.0

    def _best(mask, score):
        # per event: (lowest score among good matches or inf, its index or -1)
        s = ak.where(mask, score, np.inf)
        idx = ak.argmin(s, axis=1, keepdims=True)
        best = ak.to_numpy(ak.fill_none(ak.firsts(s[idx]), np.inf))
        idx = ak.to_numpy(ak.fill_none(ak.firsts(idx), -1))
        return best, np.where(np.isfinite(best), idx, -1)

    mE_ge, sE_ge = truthMatch(eles, ge)
    mE_gp, sE_gp = truthMatch(eles, gp)
    mP_ge, sP_ge = truthMatch(phos, ge)
    mP_gp, sP_gp = truthMatch(phos, gp)

    bE_ge, iE_ge = _best(mE_ge & _pt_ok(eles.pt, ge.pt) & (eles.charge == -1), sE_ge)
    bE_gp, iE_gp = _best(mE_gp & _pt_ok(eles.pt, gp.pt) & (eles.charge == +1), sE_gp)
    bP_ge, iP_ge = _best(mP_ge & _pt_ok(phos.pt, ge.pt), sP_ge)
    bP_gp, iP_gp = _best(mP_gp & _pt_ok(phos.pt, gp.pt), sP_gp)

    def _n_distinct(id_ge, id_gp):
        # id = -1 means no match; equal ids >= 0 mean the same object
        has_ge, has_gp = id_ge >= 0, id_gp >= 0
        return (has_ge.astype(int) + has_gp.astype(int)
                - (has_ge & has_gp & (id_ge == id_gp)).astype(int))

    events['nRecoEleMatches'] = _n_distinct(iE_ge, iE_gp)
    events['nRecoPhoMatches'] = _n_distinct(iP_ge, iP_gp)

    # combined: encode the chosen object as a global id (electrons 0..N-1,
    # photons offset by the per-event electron count) so ids are comparable
    n_eles = ak.to_numpy(ak.num(eles, axis=1))
    def _combined_id(bE, iE, bP, iP):
        use_ele = (iE >= 0) & (bE <= bP)
        return np.where(use_ele, iE, np.where(iP >= 0, iP + n_eles, -1))
    events['nRecoMatches'] = _n_distinct(_combined_id(bE_ge, iE_ge, bP_ge, iP_ge),
                                         _combined_id(bE_gp, iE_gp, bP_gp, iP_gp))

def jetBtag(events,year):
    year = str(year)
    loose,med,tight = getBtagWPs(year)
    events["PFJet","passLooseID"] = events.PFJet.bTag > loose
    events["PFJet","passMedID"] = events.PFJet.bTag > med
    events["PFJet","passTightID"] = events.PFJet.bTag > tight

def getBtagWPs(year):
    year = str(year)
    if year == '2024':
       loose,med,tight = 0.0485, 0.2480, 0.6708
    if year == '2022':
       loose,med,tight = 0.0583, 0.3086, 0.7183
    if year == '2018':
        loose,med,tight = 0.0490, 0.2783, 0.7100
    if year == '2017':
        loose,med,tight = 0.0532, 0.3040, 0.7476
    if year == '2016':
        loose,med,tight = 0.0480, 0.2489, 0.6377
    if year == "2016APV":
        loose,med,tight = 0.0508, 0.2598, 0.6502
    return loose,med,tight

def electronIsoConePtSum(events):
    all_eles = ak.concatenate((events.Electron,events.LptElectron),axis=1)
    lpt_eles = events.LptElectron
    reg_eles = events.Electron
    events["LptElectron","elePtSumIsoCone"] = runJitOutput(sumPtInCone,lpt_eles.eta,lpt_eles.phi,all_eles.eta,all_eles.phi,all_eles.pt)
    events["Electron","elePtSumIsoCone"] = runJitOutput(sumPtInCone,reg_eles.eta,reg_eles.phi,all_eles.eta,all_eles.phi,all_eles.pt)

def vtxElectronConnection(events):
    """
    Function to associate electrons to vertices, so they can be easily accessed as vtx.e1 and vtx.e2
    """
    all_eles = ak.concatenate((events.Electron,events.LptElectron),axis=1)
    n_reg = ak.count(events.Electron.pt,axis=1)
    vtx = events.vtx

    # shitty fix for weird bug when there's just 1 event with 1 vertex
    # (guard len(vtx.pt[0])==1 too -- an event with 0 vertices makes vtx.e1_typ[0][0] an
    # out-of-bounds index into an empty per-event array; the general branch below already
    # handles that case fine via elementwise/jagged indexing)
    if len(events) == 1 and len(vtx.pt) == 1 and len(vtx.pt[0]) == 1:
        events["vtx","e1"] = events.LptElectron[vtx.e1_idx] if vtx.e1_typ[0][0]=="L" else events.Electron[vtx.e1_idx]
        events["vtx","e2"] = events.LptElectron[vtx.e2_idx] if vtx.e2_typ[0][0]=="L" else events.Electron[vtx.e2_idx]
    else:
        isLow1 = ak.values_astype(vtx.e1_typ=="L","int")
        isLow2 = ak.values_astype(vtx.e2_typ=="L","int")
    
        vtx_e1_flatIdx = events.vtx.e1_idx + isLow1*n_reg
        vtx_e2_flatIdx = events.vtx.e2_idx + isLow2*n_reg

        events["vtx","e1"] = all_eles[vtx_e1_flatIdx]
        events["vtx","e2"] = all_eles[vtx_e2_flatIdx]

    events["vtx","e1","refit_dxy"] = vtx.e1_refit_dxy
    events["vtx","e2","refit_dxy"] = vtx.e2_refit_dxy

def lptvtxElectronConnection(events):
    """
    Associate electrons to lptvtx candidates (the all-low-pT-only vertex pool),
    so they can be accessed as lptvtx.e1 and lptvtx.e2.

    Unlike vtx (which mixes Electron and LptElectron via e1_typ/e2_typ), every
    lptvtx leg is always drawn from AllLptElectron (ElectronSkimmer fills
    lptvtx_e{1,2}_typ_ as "A" for every entry) -- so e{1,2}_idx index directly
    into events.AllLptElectron with no type check or index offset needed.
    """
    lptvtx = events.lptvtx

    events["lptvtx","e1"] = events.AllLptElectron[lptvtx.e1_idx]
    events["lptvtx","e2"] = events.AllLptElectron[lptvtx.e2_idx]

    events["lptvtx","e1","refit_dxy"] = lptvtx.e1_refit_dxy
    events["lptvtx","e2","refit_dxy"] = lptvtx.e2_refit_dxy

def getDeltaR(e1, e2):
     dR_sq = (e1.eta - e2.eta)**2 + (e1.phi - e2.phi)**2
     print(dR_sq)
 
     return np.sqrt(dR_sq)
 
def getInvariantMass(pts, etas, phis):
     mass_sq = (2 * pts[0] * pts[1]) * (np.cosh(etas[0] - etas[1]) - np.cos(phis[0] - phis[1]))
 
     return np.sqrt(mass_sq)
 
def getBtagInfo(events):
     isTrueB = events.PFJet.truth == 5
     isTrueC = events.PFJet.truth == 4
     isTrueLight = events.PFJet.truth == 0
 
     taggedMed = events.PFJet.passMedID
 
     isBtagB = isTrueB & taggedMed
     isCtagB = isTrueC & taggedMed
     isLightTagB = isTrueLight & taggedMed
 
     btagNum = ak.count_nonzero(isBtagB)
     btagDenom = ak.count_nonzero(isTrueB)
     btagEff = btagNum / btagDenom
 
     #print(f'b tagging eff: {btagNum}/{btagDenom}={btagEff}')
 
     events["PFJet","btagNum"] = btagNum
     events["PFJet","btagDenom"] = btagDenom

def defineGoodVertices(events,version='v9',ele_id='dR'):
    # Selecting electrons that pass basic pT and eta cuts
    if ele_id == 'basic':
        IDcut = events.vtx.e1.passIDBasic & events.vtx.e2.passIDBasic
    if ele_id == 'dR':
        IDcut = events.vtx.e1.passID & events.vtx.e2.passID
    ossf = events.vtx.sign == -1
    chi2 = events.vtx.reduced_chi2 < 5
    chi2_loose = events.vtx.reduced_chi2 < 15
    mass = events.vtx.refit_m < 20
    eleDphi = events.vtx.eleDphi < 2
    mindxy = events.vtx.min_dxy > 0.01
    mindxy_refit = np.minimum(np.abs(events.vtx.e1.refit_dxy), np.abs(events.vtx.e2.refit_dxy)) > 0.001
    mindxy_refit_tight = np.minimum(np.abs(events.vtx.e1.refit_dxy), np.abs(events.vtx.e2.refit_dxy)) > 0.01
    mindxyLoose = events.vtx.min_dxy > 0.005
    maxMiniIso = np.maximum(events.vtx.e1.miniRelIsoEleCorr,events.vtx.e2.miniRelIsoEleCorr) < 0.9 
    passConvVeto = events.vtx.e1.conversionVeto & events.vtx.e2.conversionVeto
    mass_lo = events.vtx.m > 0.325
    mass_lo_refit = events.vtx.refit_m > 0.1
    logdxydz = np.minimum(np.log10(np.abs(events.vtx.e1.dxy/events.vtx.e1.dz)), np.log10(np.abs(events.vtx.e2.dxy/events.vtx.e2.dz))) > -1.25
    logdxydz_loose = np.minimum(np.log10(np.abs(events.vtx.e1.dxy/events.vtx.e1.dz)), np.log10(np.abs(events.vtx.e2.dxy/events.vtx.e2.dz))) > -2
    if version == 'none':
        events['vtx','isGood'] = ak.values_astype(ak.ones_like(events.vtx.m),bool)
    if version == 'default':
        events["vtx","isGood"] = IDcut & ossf # base definition
    if version == 'v1':
        events["vtx","isGood"] = IDcut & ossf & chi2 # v1 definition
    if version == 'v2':
        events["vtx","isGood"] = IDcut & ossf & chi2 & mass # v2 definition
    if version == 'v3':
        events["vtx","isGood"] = IDcut & ossf & chi2 & mass & mindxy # v3 definition
    if version == 'v4':
        events["vtx","isGood"] = IDcut & ossf & chi2 & mass & mindxy & maxMiniIso # v4 definition
    if version == 'v5':
        events['vtx','isGood'] = IDcut & ossf & chi2 & mass & mindxy & maxMiniIso & passConvVeto # v5 definition
    if version == 'v6':
        events['vtx','isGood'] = IDcut & ossf & chi2 & mass & mindxy & maxMiniIso & passConvVeto & mass_lo # v6 definition
    if version == 'v7':
        events['vtx','isGood'] = IDcut & ossf & chi2 & mindxyLoose & maxMiniIso & passConvVeto # v7 definition
    if version == 'v8':
        events["vtx","isGood"] = IDcut & ossf & chi2 & mindxyLoose & maxMiniIso & passConvVeto & mass_lo_refit # v8 definition
    if version == "v9":
        events["vtx","isGood"] = IDcut & ossf & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit
    if version == "v10":
        events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit
    if version == 'v11':
         events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit # remove OSSF

    if version == 'v11_LL':
        vtx_type = ((events.vtx.e1_typ == 'L') & (events.vtx.e2_typ == 'L'))
        events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit & vtx_type # remove OSSF
    if version == 'v11_RR':
        vtx_type = ((events.vtx.e1_typ == 'R') & (events.vtx.e2_typ == 'R'))
        events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit & vtx_type # remove OSSF
    if version == 'v11_RL':
        vtx_type = ((events.vtx.e1_typ == 'R') & (events.vtx.e2_typ == 'L'))|((events.vtx.e1_typ == 'L') & (events.vtx.e2_typ == 'R'))
        events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit # remove OSSF
        
    if version == 'v12':
         events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit_tight # tighten mindxy
    if version == 'v13':
         events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit_tight & logdxydz # add logdxydz
    if version == 'v14':
         events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit & logdxydz # loosen mindxy

    if version == 'v15':
         events["vtx","isGood"] = IDcut & chi2 & maxMiniIso & passConvVeto & mass_lo_refit & mindxy_refit & logdxydz_loose # loosen mindxy
    if version == 'v15acr':
        events["vtx","isGood"] = IDcut & maxMiniIso & chi2_loose & mindxy_refit & passConvVeto & mass_lo_refit & logdxydz_loose # up-to-date with AN

    if version == 'v40': # For SF studies
         vtx_type = ((events.vtx.e1_typ == 'L') & (events.vtx.e2_typ == 'L'))
         #vtx_type = ((events.vtx.e1_typ == 'R') & (events.vtx.e2_typ == 'R'))
         #vtx_type = ((events.vtx.e1_typ == 'R') & (events.vtx.e2_typ == 'L'))|((events.vtx.e1_typ == 'L') & (events.vtx.e2_typ == 'R'))
         events['vtx','isGood'] =  IDcut & chi2 & maxMiniIso & mindxy_refit & vtx_type

    events.__setitem__("good_vtx",events.vtx[events.vtx.isGood])
    events.__setitem__("nGoodVtx",ak.count(events.good_vtx.vxy,axis=1))

def selectBestVertex(events):
    sel_vtx = ak.flatten(events.good_vtx[ak.argmin(events.good_vtx.reduced_chi2,axis=1,keepdims=True)])
    events.__setitem__("sel_vtx",sel_vtx)

def hasGoodVertex(events, info, good_vtx='v15acr'):
    defineGoodVertices(events,version=good_vtx) # define "good" vertices based on whether associated electrons pass ID cuts
    events = events[events.nGoodVtx > 0]
    events = defineVertexInfo(events, info)
    return events

def defineGoodLptVertices(events,version='v15acr',ele_id='dR'):
    """
    Same cut definitions as defineGoodVertices, but applied to the lptvtx
    collection (the all-low-pT-only vertex pool, built from AllLptElectron
    pairs regardless of cross-cleaning) instead of the mixed vtx collection.

    Only 'v15acr' (the only version any current cut/histo config actually
    invokes) and 'none' are implemented here -- add more branches only if
    defineGoodVertices grows a new version that needs a like-for-like
    comparison on lptvtx too.
    """
    if ele_id == 'basic':
        IDcut = events.lptvtx.e1.passIDBasic & events.lptvtx.e2.passIDBasic
    if ele_id == 'dR':
        IDcut = events.lptvtx.e1.passID & events.lptvtx.e2.passID
    chi2_loose = events.lptvtx.reduced_chi2 < 15
    mindxy_refit = np.minimum(np.abs(events.lptvtx.e1.refit_dxy), np.abs(events.lptvtx.e2.refit_dxy)) > 0.001
    maxMiniIso = np.maximum(events.lptvtx.e1.miniRelIsoEleCorr,events.lptvtx.e2.miniRelIsoEleCorr) < 0.9
    passConvVeto = events.lptvtx.e1.conversionVeto & events.lptvtx.e2.conversionVeto
    mass_lo_refit = events.lptvtx.refit_m > 0.1
    logdxydz_loose = np.minimum(np.log10(np.abs(events.lptvtx.e1.dxy/events.lptvtx.e1.dz)), np.log10(np.abs(events.lptvtx.e2.dxy/events.lptvtx.e2.dz))) > -2

    if version == 'none':
        events['lptvtx','isGood'] = ak.values_astype(ak.ones_like(events.lptvtx.m),bool)
    if version == 'v15acr':
        events["lptvtx","isGood"] = IDcut & maxMiniIso & chi2_loose & mindxy_refit & passConvVeto & mass_lo_refit & logdxydz_loose # up-to-date with AN

    events.__setitem__("good_lptvtx",events.lptvtx[events.lptvtx.isGood])
    events.__setitem__("nGoodLptVtx",ak.count(events.good_lptvtx.vxy,axis=1))

def selectBestLptVertex(events):
    sel_lptvtx = ak.flatten(events.good_lptvtx[ak.argmin(events.good_lptvtx.reduced_chi2,axis=1,keepdims=True)])
    events.__setitem__("sel_lptvtx",sel_lptvtx)

def hasGoodLptVertex(events, info, good_vtx='v15acr'):
    defineGoodLptVertices(events,version=good_vtx) # lptvtx analog of hasGoodVertex, for comparing v15acr on the all-low-pT-only pool
    events = events[events.nGoodLptVtx > 0]
    selectBestLptVertex(events)
    return events

def defineVertexInfo(events, info):

    # define "selected" vertex based on selection criteria in the routine (nominally: lowest chi2)
    selectBestVertex(events)
    if 'good_lptvtx' in events.fields: # set by defineGoodLptVertices
        selectBestLptVertex(events)
    #if info['type'] == "signal":
    #    events = selectTrueVertex(events,events.good_vtx)
    #    #routines.selectBestVertex(events)
    #else:
    #    selectBestVertex(events)
    prepareBDT(events, None) # prepare BDT inference if the cuts include BDT-based cut

    # Vtx SF related stuff (shitty hack, disabled for now....)
    if False and info['apply_vtx_SF'] == True:
        #print('apply_vtx_SF', events["eventWgt"], events.sel_vtx.sf)
        events["eventWgt"] = events["eventWgt"] * events.sel_vtx.sf

    # For signal, (1) check if the vertex ee are gen-matched (2) check if the event has ee that are gen-matched
    #if info['type'] == "signal":
    #
    #    projectGenLxy(events)
    #    vtx_matched_events = events[events.sel_vtx.isMatched]
    #    cutflow_vtx_matched['hasVtx'] += ak.sum(vtx_matched_events.genWgt)/ak.sum(events.genWgt)

    return events
    


def computeExtraVariables(events,info):
    events['Electron','mindRj'] = ak.fill_none(ak.min(events.Electron.dRJets,axis=-1),999)
    events['Electron','mindPhiJ'] = ak.fill_none(ak.min(np.abs(events.Electron.dPhiJets),axis=-1),999)
    events['LptElectron','mindRj'] = ak.fill_none(ak.min(events.LptElectron.dRJets,axis=-1),999)
    events['LptElectron','mindPhiJ'] = ak.fill_none(ak.min(np.abs(events.LptElectron.dPhiJets),axis=-1),999)
    # dR/dPhi to the leading jet -- sort PFJets by pT explicitly rather than relying on the ntuple's jet order
    sorted_jets = events.PFJet[ak.argsort(events.PFJet.pt,axis=1,ascending=False)]
    # keep the leading jet as a 0/1-length list and broadcast ele x jet, so jetless events give per-electron None -> 999
    # (an event-level None from ak.firsts would instead wipe out the event's whole electron list)
    lead_jet = sorted_jets[:,:1]
    lj_eta, lj_phi = lead_jet.eta[:,None,:], lead_jet.phi[:,None,:]
    events['Electron','dRj0'] = ak.fill_none(ak.firsts(deltaR(events.Electron.eta[:,:,None],events.Electron.phi[:,:,None],lj_eta,lj_phi),axis=-1),999)
    events['Electron','dPhij0'] = ak.fill_none(ak.firsts(np.abs(deltaPhi(events.Electron.phi[:,:,None],lj_phi)),axis=-1),999)
    events['LptElectron','dRj0'] = ak.fill_none(ak.firsts(deltaR(events.LptElectron.eta[:,:,None],events.LptElectron.phi[:,:,None],lj_eta,lj_phi),axis=-1),999)
    events['LptElectron','dPhij0'] = ak.fill_none(ak.firsts(np.abs(deltaPhi(events.LptElectron.phi[:,:,None],lj_phi)),axis=-1),999)
    events['vtx','mindRj'] = ak.fill_none(ak.min(events.vtx.dRJets,axis=-1),999)
    events['vtx','mindPhiJ'] = ak.fill_none(ak.min(np.abs(events.vtx.dPhiJets),axis=-1),999)
    events['vtx','corrMinDxy'] = ak.fill_none(np.minimum(np.abs(events.vtx.e1_refit_dxy),np.abs(events.vtx.e2_refit_dxy)),999)
    projectLxy(events)
    electronID(events,info) # electron kinematic/ID definition
    jetBtag(events,info['year'])
    if info['type'] == "signal":
        events['GenJetMETdPhi'] = np.abs(deltaPhi(events.GenJet.phi[:,0],events.GenMET.phi))
        events['GenEle','dr'] = events.genEE.dr
        events['GenPos','dr'] = events.genEE.dr
        if "vxy" not in events.genEE.fields:
            events['genEE','vxy'] = events.GenEle.vxy
        genElectronKinematicBins(events)
        genMatchRecoQuantities(events)
    # associate electrons to vertices after all electron-related stuff has been computed
    vtxElectronConnection(events) # associate electrons to vertices
    if 'AllLptElectron' in events.fields:
        events['AllLptElectron','mindRj'] = ak.fill_none(ak.min(events.AllLptElectron.dRJets,axis=-1),999)
        events['AllLptElectron','mindPhiJ'] = ak.fill_none(ak.min(np.abs(events.AllLptElectron.dPhiJets),axis=-1),999)
        events['AllLptElectron','dRj0'] = ak.fill_none(ak.firsts(deltaR(events.AllLptElectron.eta[:,:,None],events.AllLptElectron.phi[:,:,None],lj_eta,lj_phi),axis=-1),999)
        events['AllLptElectron','dPhij0'] = ak.fill_none(ak.firsts(np.abs(deltaPhi(events.AllLptElectron.phi[:,:,None],lj_phi)),axis=-1),999)
        # AllLptElectron has no 'IDscore' (unlike Electron/LptElectron, see electronID); alias the raw MVA
        # score so lptvtx.e1/e2 expose the same field name as vtx.e1/e2. Must precede lptvtxElectronConnection.
        events['AllLptElectron','IDscore'] = events.AllLptElectron.ID
        allLptNearestEle(events)
        lptvtxElectronConnection(events) # same, for the all-low-pT-only lptvtx pool (not present in all ntuple eras)
        projectLptvtx(events)
        if info['type'] == 'signal':
            allLptGenDR(events)
    if 'Photon' in events.fields:
        photonJetSeparation(events)
    events['vtx','min_dxy'] = np.minimum(np.abs(events.vtx.e1.dxy),np.abs(events.vtx.e2.dxy))
    events['vtx','eleDphi'] = np.abs(deltaPhi(events.vtx.e1.phi,events.vtx.e2.phi))
    events['vtx','vxy_fromPV'] = ((events.vtx.vx-events.PV.x)**2+(events.vtx.vy-events.PV.y)**2)
    if info['type'] == 'signal':
        projectGenLxy(events)
        if 'lptvtx' in events.fields:
            projectGenLxyLptvtx(events)
        events['GenJetMETdPhi'] = np.abs(deltaPhi(events.GenJet.phi[:,0],events.GenMET.phi))
    ecalEntranceVariables(events) # eta/phi at the ECAL entrance for gen (signal) and reco electrons
    # gen-truth categories / match counts (need the ECAL-entrance variables above);
    # both use AllLptElectron and Photon, which aren't present in all ntuple eras
    if info['type'] == 'signal' and 'AllLptElectron' in events.fields and 'Photon' in events.fields:
        setEventTruthCats(events)
        setEventTruthNMatches(events)
    return events

def miscExtraVariablesSignal(events):
    # record if signal is reconstructed
    events["signalReco"] = events.GenEle.matched & events.GenPos.matched

    # separation between jets and gen e+/e-
    genj_phi_pt30 = ak.fill_none(ak.pad_none(events.GenJet.phi[events.GenJet.pt>30],1),999)
    genj_eta_pt30 = ak.fill_none(ak.pad_none(events.GenJet.eta[events.GenJet.pt>30],1),999)
    events["GenEle","mindRj"] = ak.min(np.sqrt(deltaPhi(events.PFJet.phi,events.GenEle.phi)**2 + (events.PFJet.eta-events.GenEle.eta)**2),axis=1)
    events["GenEle","mindPhiJ"] = ak.min(np.abs(deltaPhi(events.PFJet.phi,events.GenEle.phi)),axis=1)
    events["GenEle","mindRjGen"] = ak.min(np.sqrt(deltaPhi(genj_phi_pt30,events.GenEle.phi)**2 + (genj_eta_pt30-events.GenEle.eta)**2),axis=1)
    events["GenEle","mindPhiJGen"] = ak.min(ak.where(genj_phi_pt30 != 999,np.abs(deltaPhi(genj_phi_pt30,events.GenEle.phi)),999),axis=1)
    
    events["GenPos","mindRj"] = ak.min(np.sqrt(deltaPhi(events.PFJet.phi,events.GenPos.phi)**2 + (events.PFJet.eta-events.GenPos.eta)**2),axis=1)
    events["GenPos","mindPhiJ"] = ak.min(np.abs(deltaPhi(events.PFJet.phi,events.GenPos.phi)),axis=1)
    events["GenPos","mindRjGen"] = ak.min(np.sqrt(deltaPhi(genj_phi_pt30,events.GenPos.phi)**2 + (genj_eta_pt30-events.GenPos.eta)**2),axis=1)
    events["GenPos","mindPhiJGen"] = ak.min(ak.where(genj_phi_pt30 != 999,np.abs(deltaPhi(genj_phi_pt30,events.GenPos.phi)),999),axis=1)

    events["genEE","mindRj"] = ak.min(np.sqrt(deltaPhi(events.PFJet.phi,events.genEE.phi)**2 + (events.PFJet.eta-events.genEE.eta)**2),axis=1)
    events["genEE","mindPhiJ"] = ak.min(np.abs(deltaPhi(events.PFJet.phi,events.genEE.phi)),axis=1)
    events["genEE","mindRjGen"] = ak.min(np.sqrt(deltaPhi(genj_phi_pt30,events.genEE.phi)**2 + (genj_eta_pt30-events.genEE.eta)**2),axis=1)
    events["genEE","mindPhiJGen"] = ak.min(ak.where(genj_phi_pt30 != 999,np.abs(deltaPhi(genj_phi_pt30,events.genEE.phi)),999),axis=1)

    # collinear angle & projectedLxy, calculating ctau with gen info
    projectLxy(events)
    #calculateCtau(events)

def ecalEntranceVariables(events, first_loop=False):
    """
    Adds ecalEta, ecalPhi, ecalSuccess (cmsswParticlePropagator.ecalEntranceEtaPhi) to the
    signal gen e-/e+ (GenEle, GenPos) and to Electron, LptElectron, AllLptElectron.
    Reco electrons store only rho (vxy) and z of the track position at the PCA to the beamline,
    so x/y are rebuilt perpendicular to the momentum on the side given by dxy:
    (x, y) = sign(dxy) * vxy * (-sin(phi), cos(phi)). vxy = -999 (no track) gives NaN.
    """
    for coll in ['GenEle', 'GenPos']:
        if coll not in events.fields:
            continue
        g = events[coll]
        eta, phi, success = ecalEntranceEtaPhi(g.charge, g.px, g.py, g.pz, g.vx, g.vy, g.vz,
                                               first_loop=first_loop)
        events[coll, 'ecalEta'] = eta
        events[coll, 'ecalPhi'] = phi
        events[coll, 'ecalSuccess'] = success

    for coll in ['Electron', 'LptElectron', 'AllLptElectron']:
        if coll not in events.fields:
            continue
        e = events[coll]
        d0 = np.sign(e.dxy) * ak.where(e.vxy < 0, np.nan, e.vxy)
        eta, phi, success = ecalEntranceEtaPhi(e.charge,
                                               e.pt * np.cos(e.phi), e.pt * np.sin(e.phi), e.pt * np.sinh(e.eta),
                                               -d0 * np.sin(e.phi), d0 * np.cos(e.phi), e.vz,
                                               first_loop=first_loop)
        events[coll, 'ecalEta'] = eta
        events[coll, 'ecalPhi'] = phi
        events[coll, 'ecalSuccess'] = success

def projectGenLxy(events):
    ee_vx_fromPV = events.GenEle.vx - events.GenPart.vx[events.GenPart.ID == 1000023]
    ee_vy_fromPV = events.GenEle.vy - events.GenPart.vy[events.GenPart.ID == 1000023]
    ee_px = events.GenEle.px + events.GenPos.px
    ee_py = events.GenEle.py + events.GenPos.py

    ee_dotprod = ee_vx_fromPV * ee_px + ee_vy_fromPV * ee_py
    ee_vxy_fromPV = np.sqrt(ee_vx_fromPV*ee_vx_fromPV + ee_vy_fromPV*ee_vy_fromPV)
    ee_pxy = np.sqrt(ee_px*ee_px + ee_py*ee_py)
    cos = ee_dotprod / (ee_vxy_fromPV*ee_pxy)
    #print(cos)

    events["vtx","gen_cos_collinear_fromPV"] = ak.flatten(cos)

def photonJetSeparation(events):
    """
    Photon.mindRj / Photon.mindPhiJ: min dR / |dPhi| to any PFJet (999 if none). Photon has no
    precomputed dRJets/dPhiJets branch (unlike the electron collections), so compute directly.
    """
    _pho_dphi_j = np.abs(deltaPhi(events.Photon.phi[:, :, None], events.PFJet.phi[:, None, :]))
    _pho_dr_j   = deltaR(events.Photon.eta[:, :, None], events.Photon.phi[:, :, None],
                          events.PFJet.eta[:, None, :], events.PFJet.phi[:, None, :])
    events['Photon', 'mindRj']   = ak.fill_none(ak.min(_pho_dr_j,   axis=-1), 999)
    events['Photon', 'mindPhiJ'] = ak.fill_none(ak.min(_pho_dphi_j, axis=-1), 999)

def allLptNearestEle(events):
    """AllLptElectron.drNearestEle: dR to the nearest other AllLptElectron in the event (self excluded; 999 if none)."""
    idx_e = ak.local_index(events.AllLptElectron, axis=1)
    dr_ee = deltaR(events.AllLptElectron.eta[:, :, None], events.AllLptElectron.phi[:, :, None],
                    events.AllLptElectron.eta[:, None, :], events.AllLptElectron.phi[:, None, :])
    dr_ee = ak.where(idx_e[:, :, None] == idx_e[:, None, :], np.inf, dr_ee)
    events['AllLptElectron', 'drNearestEle'] = ak.fill_none(ak.min(dr_ee, axis=-1), 999)

def allLptGenDR(events):
    """AllLptElectron.dr_to_ge / dr_to_gp: dR to the gen electron / positron (signal only)."""
    eles = events.AllLptElectron
    events['AllLptElectron', 'dr_to_ge'] = deltaR(eles.eta, eles.phi, events.GenEle.eta, events.GenEle.phi)
    events['AllLptElectron', 'dr_to_gp'] = deltaR(eles.eta, eles.phi, events.GenPos.eta, events.GenPos.phi)

def projectLptvtx(events):
    """
    lptvtx analog of the vtx-level fields set in computeExtraVariables/projectLxy/projectLxyFromPV
    (mindRj, mindPhiJ, eleDphi, bothElePassID[Basic], vxy_fromPV, cos_collinear, projectedLxy,
    cos_collinear_fromPV[_refit]). Needs lptvtx.e1/e2 (lptvtxElectronConnection) and
    AllLptElectron.passID/passIDBasic (electronID).
    """
    lv = events.lptvtx
    events['lptvtx','mindRj']   = ak.fill_none(ak.min(lv.dRJets, axis=-1), 999)
    events['lptvtx','mindPhiJ'] = ak.fill_none(ak.min(np.abs(lv.dPhiJets), axis=-1), 999)
    events['lptvtx','eleDphi']  = np.abs(deltaPhi(lv.e1.phi, lv.e2.phi))
    events['lptvtx','bothElePassID']      = lv.e1.passID & lv.e2.passID
    events['lptvtx','bothElePassIDBasic'] = lv.e1.passIDBasic & lv.e2.passIDBasic
    events['lptvtx','vxy_fromPV'] = ((lv.vx-events.PV.x)**2+(lv.vy-events.PV.y)**2)

    # cos_collinear / projectedLxy (mirrors projectLxy)
    lv_dotprod  = lv.vx*lv.px + lv.vy*lv.py
    lv_vxy_mag  = np.sqrt(lv.vx*lv.vx + lv.vy*lv.vy)
    lv_pxy_mag  = np.sqrt(lv.px*lv.px + lv.py*lv.py)
    lv_cos      = lv_dotprod / (lv_vxy_mag * lv_pxy_mag)
    events['lptvtx','cos_collinear'] = lv_cos
    events['lptvtx','projectedLxy']  = lv.vxy * lv_cos

    # cos_collinear_fromPV / cos_collinear_fromPV_refit (mirrors projectLxyFromPV)
    lv_vx_fromPV = lv.vx - events.PV.x
    lv_vy_fromPV = lv.vy - events.PV.y
    lv_vxy_mag_fromPV = np.sqrt(lv_vx_fromPV*lv_vx_fromPV + lv_vy_fromPV*lv_vy_fromPV)

    lv_px_refit = lv.refit_pt * np.cos(lv.refit_phi)
    lv_py_refit = lv.refit_pt * np.sin(lv.refit_phi)
    lv_dotprod_fromPV_refit = lv_vx_fromPV*lv_px_refit + lv_vy_fromPV*lv_py_refit
    lv_pxy_mag_refit = np.sqrt(lv_px_refit*lv_px_refit + lv_py_refit*lv_py_refit)
    events['lptvtx','cos_collinear_fromPV_refit'] = lv_dotprod_fromPV_refit / (lv_vxy_mag_fromPV * lv_pxy_mag_refit)

    lv_dotprod_fromPV = lv_vx_fromPV*lv.px + lv_vy_fromPV*lv.py
    events['lptvtx','cos_collinear_fromPV'] = lv_dotprod_fromPV / (lv_vxy_mag_fromPV * lv_pxy_mag)

def projectGenLxyLptvtx(events):
    """
    lptvtx analog of projectGenLxy (signal only). chi2 comes from ak.firsts, so it is already flat
    per event and broadcasts into lptvtx's jagged list with no ak.flatten.
    """
    chi2 = ak.firsts(events.GenPart[np.abs(events.GenPart.ID) == 1000023])
    ee_vx_fromPV = events.GenEle.vx - chi2.vx
    ee_vy_fromPV = events.GenEle.vy - chi2.vy
    ee_px = events.GenEle.px + events.GenPos.px
    ee_py = events.GenEle.py + events.GenPos.py
    ee_dotprod = ee_vx_fromPV*ee_px + ee_vy_fromPV*ee_py
    ee_vxy_fromPV = np.sqrt(ee_vx_fromPV*ee_vx_fromPV + ee_vy_fromPV*ee_vy_fromPV)
    ee_pxy = np.sqrt(ee_px*ee_px + ee_py*ee_py)
    events['lptvtx','gen_cos_collinear_fromPV'] = ee_dotprod / (ee_vxy_fromPV*ee_pxy)

def projectLxyFromPV(events):
    vtx = events.vtx

    # (vx, vy)
    vx_fromPV = vtx.vx - events.PV.x
    vy_fromPV = vtx.vy - events.PV.y

    vxy_mag_fromPV = np.sqrt(vx_fromPV * vx_fromPV + vy_fromPV * vy_fromPV)

    # (px, py) Refitted
    px_refit = vtx.refit_pt * np.cos(vtx.refit_phi)
    py_refit = vtx.refit_pt * np.sin(vtx.refit_phi)

    vx_fromPV_px_refit = vx_fromPV * px_refit
    vy_fromPV_py_refit = vy_fromPV * py_refit

    dotprod_fromPV_refit = vx_fromPV_px_refit + vy_fromPV_py_refit

    pxy_mag_refit = np.sqrt(px_refit * px_refit + py_refit * py_refit)
    cos_fromPV_refit = dotprod_fromPV_refit / (vxy_mag_fromPV * pxy_mag_refit)
    
    # (px, py)
    vx_fromPV_px = vx_fromPV * vtx.px
    vy_fromPV_py = vy_fromPV * vtx.py
    
    dotprod_fromPV = vx_fromPV_px + vy_fromPV_py

    pxy_mag = np.sqrt(vtx.px * vtx.px + vtx.py * vtx.py)
    cos_fromPV = dotprod_fromPV / (vxy_mag_fromPV * pxy_mag)
    
    #mask_dotprod_neg = dotprod < 0

    events["vtx","cos_collinear_fromPV"] = cos_fromPV
    events["vtx","cos_collinear_fromPV_refit"] = cos_fromPV_refit

def projectLxy(events):
    vtx = events.vtx

    vxpx = vtx.vx * vtx.px
    vypy = vtx.vy * vtx.py
    dotprod = vxpx + vypy
    vxy_mag = np.sqrt(vtx.vx * vtx.vx + vtx.vy * vtx.vy)
    pxy_mag = np.sqrt(vtx.px * vtx.px + vtx.py * vtx.py)
    cos = dotprod / (vxy_mag * pxy_mag)
    events["vtx","cos_collinear"] = cos
    events["vtx","projectedLxy"] =  vtx.vxy * cos

    projectLxyFromPV(events) # cancel out beamspot mis-modeling effect

def calculateCtau(events):
    # chi2
    mask_chi2 = events.GenPart.ID == 1000023
    vx_chi2 = ak.flatten(events.GenPart.vx[mask_chi2])
    vy_chi2 = ak.flatten(events.GenPart.vy[mask_chi2])
    vz_chi2 = ak.flatten(events.GenPart.vz[mask_chi2])

    gamma_chi2 = ak.flatten(events.GenPart.e[mask_chi2])/ak.flatten(events.GenPart.mass[mask_chi2])

    # gen e-
    mask_genele = events.GenPart.ID == 11
    vx_genele = ak.flatten(events.GenPart.vx[mask_genele])
    vy_genele = ak.flatten(events.GenPart.vy[mask_genele])
    vz_genele = ak.flatten(events.GenPart.vz[mask_genele])

    #gamma_genele = ak.flatten(events.GenPart.e[mask_genele])/ak.flatten(events.GenPart.mass[mask_genele])

    # gen e+
    mask_genpos = events.GenPart.ID == -11
    vx_genpos = ak.flatten(events.GenPart.vx[mask_genpos])
    vy_genpos = ak.flatten(events.GenPart.vy[mask_genpos])
    vz_genpos = ak.flatten(events.GenPart.vz[mask_genpos])

    #gamma_genpos = ak.flatten(events.GenPart.e[mask_genpos])/ak.flatten(events.GenPart.mass[mask_genpos])

    # decay length of chi2 in the lab frame
    decaylength_chi2 = 10 * np.sqrt( (vx_genele-vx_chi2)**2 + (vy_genele-vy_chi2)**2 + (vz_genele-vz_chi2)**2 ) # in [mm]

    ctau_chi2 = decaylength_chi2 / gamma_chi2

    events.__setitem__("ctau",ctau_chi2)
    
@nb.njit
def ele_dRcategory(b,ele_arr):
    nEvents = len(ele_arr)
    for n in range(nEvents):
        if ele_arr[n] <= 0.1:
            b.append(0)
        elif ele_arr[n] > 0.1 and ele_arr[n] <= 0.5:
            b.append(1)
        else:
            b.append(2)

@nb.njit
def ele_vxyCategory(b,ele_arr):
    nEvents = len(ele_arr)
    for n in range(nEvents):
        if ele_arr[n] <= 1:
            b.append(0)
        elif ele_arr[n] > 1 and ele_arr[n] <= 5:
            b.append(1)
        elif ele_arr[n] > 5 and ele_arr[n] <= 10:
            b.append(2)
        elif ele_arr[n] > 10 and ele_arr[n] <= 15:
            b.append(3)
        else:
            b.append(4)

@nb.njit
def ele_ptCategory(b,ele_arr):
    nEvents = len(ele_arr)
    for n in range(nEvents):
        if ele_arr[n] <= 5:
            b.append(0)
        elif ele_arr[n] > 5 and ele_arr[n] <= 10:
            b.append(1)
        elif ele_arr[n] > 10 and ele_arr[n] <= 20:
            b.append(2)
        else:
            b.append(3)

def genElectronKinematicBins(events):
    dR_map = ak.Array(["0to0p1","0p1to0p5","0p5toInf"])
    vxy_map = ak.Array(["0to1","1to5","5to10","10to15","15toInf"])
    pt_map = ak.Array(["0to5","5to10","10to20","20toInf"])

    events["GenEle","dRbin"] = dR_map[runJitOutput(ele_dRcategory,ak.materialize(events.GenEle.dr))]
    events["GenEle","vxyBin"] = vxy_map[runJitOutput(ele_vxyCategory,ak.materialize(events.GenEle.vxy))]
    events["GenEle","ptBin"] = pt_map[runJitOutput(ele_ptCategory,ak.materialize(events.GenEle.pt))]

    events["GenPos","dRbin"] = dR_map[runJitOutput(ele_dRcategory,ak.materialize(events.GenPos.dr))]
    events["GenPos","vxyBin"] = vxy_map[runJitOutput(ele_vxyCategory,ak.materialize(events.GenPos.vxy))]
    events["GenPos","ptBin"] = pt_map[runJitOutput(ele_ptCategory,ak.materialize(events.GenPos.pt))]
    
@nb.njit
def regEle_lptMatchID(b,ele_lptMatchIdx,lpt_ele_id):
    nEvents = len(ele_lptMatchIdx)
    for n in range(nEvents):
        b.begin_list()
        n_ele = len(ele_lptMatchIdx[n])
        for ie in range(n_ele):
            if ele_lptMatchIdx[n][ie] >= 0:
                b.append(int(lpt_ele_id[n][ele_lptMatchIdx[n][ie]]))
            else:
                b.append(0)
        b.end_list()

def getLptMatchInfoForReg(events):
    events["Electron","lptMatchPassID"] = runJitOutput(regEle_lptMatchID,events.Electron.lptMatchIdx,events.LptElectron.passID)
    events["Electron","lptMatchPassIDBasic"] = runJitOutput(regEle_lptMatchID,events.Electron.lptMatchIdx,events.LptElectron.passIDBasic)

@nb.njit
def getGenMatchRecoQuantity(b,genMatchTyp,genMatchIdx,RegQuantity,LptQuantity,unMatched_value):
    nEvents = len(genMatchTyp)
    for n in range(nEvents):
        typ = genMatchTyp[n]
        idx = genMatchIdx[n]
        if typ == "None":
            b.append(unMatched_value)
        elif typ == "R":
            b.append(int(RegQuantity[n][idx]))
        elif typ == "L":
            b.append(int(LptQuantity[n][idx]))

def genMatchRecoQuantities(events):
    #events["GenEle","matchPassID"] = runJitOutput(getGenMatchRecoQuantity,events.GenEle.matchType.to_numpy(),events.GenEle.matchIdxLocal.to_numpy(),events.Electron.passEitherID,events.LptElectron.passID,0)
    #events["GenEle","matchPassIDBasic"] = runJitOutput(getGenMatchRecoQuantity,events.GenEle.matchType.to_numpy(),events.GenEle.matchIdxLocal.to_numpy(),events.Electron.passEitherIDBasic,events.LptElectron.passIDBasic,0)

    #events["GenPos","matchPassID"] = runJitOutput(getGenMatchRecoQuantity,events.GenPos.matchType.to_numpy(),events.GenPos.matchIdxLocal.to_numpy(),events.Electron.passEitherID,events.LptElectron.passID,0)
    #events["GenPos","matchPassIDBasic"] = runJitOutput(getGenMatchRecoQuantity,events.GenPos.matchType.to_numpy(),events.GenPos.matchIdxLocal.to_numpy(),events.Electron.passEitherIDBasic,events.LptElectron.passIDBasic,0)

    events["GenEle","matchPassID"] = runJitOutput(getGenMatchRecoQuantity,events.GenEle.matchType.to_numpy(),events.GenEle.matchIdxLocal.to_numpy(),events.Electron.passID,events.LptElectron.passID,0)
    events["GenEle","matchPassIDBasic"] = runJitOutput(getGenMatchRecoQuantity,events.GenEle.matchType.to_numpy(),events.GenEle.matchIdxLocal.to_numpy(),events.Electron.passIDBasic,events.LptElectron.passIDBasic,0)

    events["GenPos","matchPassID"] = runJitOutput(getGenMatchRecoQuantity,events.GenPos.matchType.to_numpy(),events.GenPos.matchIdxLocal.to_numpy(),events.Electron.passID,events.LptElectron.passID,0)
    events["GenPos","matchPassIDBasic"] = runJitOutput(getGenMatchRecoQuantity,events.GenPos.matchType.to_numpy(),events.GenPos.matchIdxLocal.to_numpy(),events.Electron.passIDBasic,events.LptElectron.passIDBasic,0)

@nb.njit
def getGenMatchedVtxQuantity(b,vtxIsMatched,vtxQuantity,unMatched_value):
    nEvents = len(vtxIsMatched)
    for n in range(nEvents):
        nvtx = len(vtxIsMatched[n])
        hasMatch = False
        for nv in range(nvtx):
            if vtxIsMatched[n][nv]:
                hasMatch = True
                b.append(vtxQuantity[n][nv])
                break
        if not hasMatch:
            b.append(unMatched_value)


def genMatchExtraVtxVariables(events):
    #events["vtx","bothElePassID"] = events.vtx.e1.passEitherID & events.vtx.e2.passEitherID
    #events["vtx","bothElePassIDBasic"] = events.vtx.e1.passEitherIDBasic & events.vtx.e2.passEitherIDBasic
    #events["matchedVtxPassID"] = runJitOutput(getGenMatchedVtxQuantity,ak.Array(ak.values_astype(events.vtx.isMatched,int).tolist()),events.vtx.bothElePassID,0)
    #events["matchedVtxPassIDBasic"] = runJitOutput(getGenMatchedVtxQuantity,ak.Array(ak.values_astype(events.vtx.isMatched,int).tolist()),events.vtx.bothElePassIDBasic,0)
    events["vtx","bothElePassID"] = events.vtx.e1.passID & events.vtx.e2.passID
    events["vtx","bothElePassIDBasic"] = events.vtx.e1.passIDBasic & events.vtx.e2.passIDBasic
    events["matchedVtxPassID"] = runJitOutput(getGenMatchedVtxQuantity,ak.Array(ak.values_astype(events.vtx.isMatched,int).tolist()),events.vtx.bothElePassID,0)
    events["matchedVtxPassIDBasic"] = runJitOutput(getGenMatchedVtxQuantity,ak.Array(ak.values_astype(events.vtx.isMatched,int).tolist()),events.vtx.bothElePassIDBasic,0)

def matchedVertexElectron(events,i):
    vtx = events.sel_vtx

    e1match = events.sel_vtx.e1_isMatched == True
    e2match = events.sel_vtx.e2_isMatched == True

    matched = ak.where(e1match,-1,0)
    matched = ak.where(e2match,1,matched)

    return matched

@nb.njit()
def sumPtInCone(b,e1_eta,e1_phi,e2_eta,e2_phi,e2_pt):
    nEvents = len(e1_eta)
    for n in range(nEvents):
        b.begin_list() # start list to record pt sums for each electron in e1
        n_e1 = len(e1_eta[n])
        n_e2 = len(e2_eta[n])
        for i in range(n_e1):
            pt_sum_cone = 0
            for j in range(n_e2):
                if e1_eta[n][i] == e2_eta[n][j] and e1_phi[n][i] == e2_phi[n][j]:
                    # don't include in sum if it's the same electron (same pt and phi)
                    continue
                dR = deltaRSingle(e1_eta[n][i],e1_phi[n][i],e2_eta[n][j],e2_phi[n][j])
                if dR < 0.3:
                    pt_sum_cone += e2_pt[n][j]
            b.real(pt_sum_cone)
        b.end_list() # end list

def checkHEMjet(events):
    # If there is a jet in the event that satisfies the following requirements, reject the event
    # if ((jet.pt() > 30) && (jet.eta() > -3.0) && (jet.eta() < -1.3) && (jet.phi() > -1.57) && (jet.phi() < -0.87))
    
    filter_jet_pt = events.PFJet.pt > 30
    filter_jet_etaBug = (events.PFJet.eta > -3.0) & (events.PFJet.eta < -1.4) # with bug in eta boundary -- what is implemented in the ntuplizer
    filter_jet_eta = (events.PFJet.eta > -3.0) & (events.PFJet.eta < -1.3) 
    filter_jet_phi = (events.PFJet.phi > -1.57) & (events.PFJet.phi < -0.87)

    isHEM = filter_jet_pt & filter_jet_eta
    isHEM = isHEM & filter_jet_phi

    hasHEMjet = ak.flatten(ak.sum(isHEM, axis=-1, keepdims=True))

    events['hasHEMjet'] = hasHEMjet

    isHEMbug = filter_jet_pt & filter_jet_etaBug
    isHEMbug = isHEMbug & filter_jet_phi

    hasHEMjetBug = ak.flatten(ak.sum(isHEMbug, axis=-1, keepdims=True))
    
    events['hasHEMjetBug'] = hasHEMjetBug

def checkHEMelectron(events):
    # PF 
    filter_elecPF_pt = events.Electron.pt > 5
    filter_elecPF_eta = (events.Electron.eta > -3.0) & (events.Electron.eta < -1.3)
    filter_elecPF_phi = (events.Electron.phi > -1.57) & (events.Electron.phi < -0.87)

    isHEMelecPF = filter_elecPF_pt & filter_elecPF_eta
    isHEMelecPF = isHEMelecPF & filter_elecPF_phi

    hasHEMelecPF = ak.flatten(ak.sum(isHEMelecPF, axis=-1, keepdims=True))
    
    events['hasHEMelecPF'] = hasHEMelecPF

    # Low pT
    filter_elecLpt_pt = events.LptElectron.pt > 1
    filter_elecLpt_eta = (events.LptElectron.eta > -3.0) & (events.LptElectron.eta < -1.3)
    filter_elecLpt_phi = (events.LptElectron.phi > -1.57) & (events.LptElectron.phi < -0.87)

    isHEMelecLpt = filter_elecLpt_pt & filter_elecLpt_eta
    isHEMelecLpt = isHEMelecLpt & filter_elecLpt_phi

    hasHEMelecLpt = ak.flatten(ak.sum(isHEMelecLpt, axis=-1, keepdims=True))
    
    events['hasHEMelecLpt'] = hasHEMelecLpt


def makeBDTv1Inputs(events): # Legacy BDT; not used anymore 
    '''
    variables = ['lead_jet_pt','lead_jet_eta','minJetMETdPhi','jetMETdPhi',
                 'sel_vtx_sign', 'sel_vtx_chi2','sel_vtx_METdPhi','sel_vtx_m','sel_vtx_dR','sel_vtx_minDxy']
    '''

    lead_jet_pt_arr = events.PFJet.pt[:,0].to_numpy()
    lead_jet_eta_arr = events.PFJet.eta[:,0].to_numpy()
    minJetMETdPhi_arr = ak.min(np.abs(events.PFJet.METdPhi),axis=1).to_numpy()
    jetMETdPhi_arr = np.abs(events.PFJet.METdPhi[:,0]).to_numpy()
    sel_vtx_sign_arr = events.sel_vtx.sign.to_numpy()
    sel_vtx_chi2_arr = events.sel_vtx.reduced_chi2.to_numpy()
    sel_vtx_METdPhi_arr = np.abs(events.sel_vtx.METdPhi).to_numpy()
    sel_vtx_m_arr = events.sel_vtx.m.to_numpy()
    sel_vtx_dR_arr = events.sel_vtx.dR.to_numpy()
    sel_vtx_minDxy_arr = np.minimum(np.abs(events.sel_vtx.e1.dxy),np.abs(events.sel_vtx.e2.dxy)).to_numpy()
    
    input_arrs = (lead_jet_pt_arr, lead_jet_eta_arr, minJetMETdPhi_arr, jetMETdPhi_arr, \
                  sel_vtx_sign_arr, sel_vtx_chi2_arr, sel_vtx_METdPhi_arr, sel_vtx_m_arr, sel_vtx_dR_arr, sel_vtx_minDxy_arr)
    
    input = np.stack(input_arrs, axis=1)

    return input


def makeBDTv2Inputs(events): # Legacy BDT; not used anymore
    '''
    variables = ['sel_vtx_chi2','sel_vtx_METdPhi','sel_vtx_m','sel_vtx_dR','sel_vtx_minDxy','vxy_signif']
    '''

    #sel_vtx_sign_arr = events.sel_vtx.sign.to_numpy()
    sel_vtx_chi2_arr = events.sel_vtx.reduced_chi2.to_numpy()
    sel_vtx_METdPhi_arr = np.abs(events.sel_vtx.METdPhi).to_numpy()
    sel_vtx_m_arr = events.sel_vtx.m.to_numpy()
    sel_vtx_dR_arr = events.sel_vtx.dR.to_numpy()
    sel_vtx_minDxy_arr = np.minimum(np.abs(events.sel_vtx.e1.dxy),np.abs(events.sel_vtx.e2.dxy)).to_numpy()
    vxy_signif_arr = (events.sel_vtx.vxy/events.sel_vtx.sigmavxy).to_numpy()
    
    input_arrs = (sel_vtx_chi2_arr, sel_vtx_METdPhi_arr, sel_vtx_m_arr, sel_vtx_dR_arr, sel_vtx_minDxy_arr, vxy_signif_arr)
    
    input = np.stack(input_arrs, axis=1)

    return input

def _log10_floor(x, floor=1e-4, ceil=1e8):
    # same as skimmerTools._log10_floor: values clamped to [floor, ceil] before the log, so x = 0 or x = inf
    # can't give -inf/+inf (XGBoost rejects them)
    return np.log10(np.clip(x, floor, ceil))

def _clip_ratio(x, hi=10):
    # same as skimmerTools._clip_ratio: inf (x/0) clipped to hi, nan (0/0) kept as XGBoost's missing value
    return np.clip(x, 0, hi)

def _aptrk_METdPhi(events):
    return np.abs(deltaPhi(events.best_aptrk.phi, events.PFMET.phi))

# Definitions of the BDT input variables, keyed by the names used in trainBDT/feature_sets.py.
# These must match the columns written to the training h5 by skimmerTools (Skimmer.process).
# A name always means one definition: if a definition changes, add it under a new name (e.g. vxy -> vxy_corr)
# so that existing trained models keep their meaning.
BDT_VARIABLES = {
    'sel_vtx_chi2':          lambda events: events.sel_vtx.reduced_chi2.to_numpy(),
    'sel_vtx_METdPhi':       lambda events: np.abs(events.sel_vtx.METdPhi).to_numpy(),
    'sel_vtx_refit_m':       lambda events: events.sel_vtx.refit_m.to_numpy(),
    'sel_vtx_refit_dR':      lambda events: events.sel_vtx.refit_dR.to_numpy(),
    'sel_vtx_corrMinDxy':    lambda events: events.sel_vtx.corrMinDxy.to_numpy(),
    'sel_vtx_minDxy_refit':  lambda events: np.minimum(np.abs(events.sel_vtx.e1.refit_dxy), np.abs(events.sel_vtx.e2.refit_dxy)).to_numpy(),
    'vxy':                   lambda events: events.sel_vtx.vxy.to_numpy(),
    'vxy_corr':              lambda events: np.sqrt((events.sel_vtx.vx-events.PV.x)**2+(events.sel_vtx.vy-events.PV.y)**2).to_numpy(),
    'vxy_signif':            lambda events: (events.sel_vtx.vxy/events.sel_vtx.sigmavxy).to_numpy(),
    'sel_vtx_cos_collinear': lambda events: events.sel_vtx.cos_collinear.to_numpy(),
    'sel_vtx_prod_eta':      lambda events: (events.sel_vtx.e1.eta*events.sel_vtx.e2.eta).to_numpy(),
    'met_leadPt_ratio':      lambda events: (events.PFMET.pt/events.PFJet.pt[:,0]).to_numpy(),
    'jetMETdPhi':            lambda events: np.abs(events.PFJet.METdPhi[:,0]).to_numpy(),
    'minJetMETdPhi':         lambda events: ak.min(np.abs(events.PFJet.METdPhi),axis=1).to_numpy(),
    'met_pt':                lambda events: events.PFMET.pt.to_numpy(),
    'HT':                    lambda events: ak.sum(events.PFJet.pt,axis=1).to_numpy(),
    'nJets':                 lambda events: ak.num(events.PFJet.pt,axis=1).to_numpy(),
    # aptrk candidate (events.best_aptrk, see computeAptrkVars), as in skimmerTools.makeAptrkBDTInputs
    'aptrk_pt':               lambda events: events.best_aptrk.pt.to_numpy(),
    'aptrk_eta':              lambda events: events.best_aptrk.eta.to_numpy(),
    'aptrk_log10_dxy':        lambda events: _log10_floor(np.abs(events.best_aptrk.dxy)).to_numpy(),
    'aptrk_log10_dxy_signif': lambda events: _log10_floor(np.abs(events.best_aptrk.dxy)/events.best_aptrk.dxyErr).to_numpy(),
    'aptrk_log10_dz':         lambda events: _log10_floor(np.abs(events.best_aptrk.dz)).to_numpy(),
    'aptrk_log10_dz_signif':  lambda events: _log10_floor(np.abs(events.best_aptrk.dz)/events.best_aptrk.dzErr).to_numpy(),
    'aptrk_logDxyDz':         lambda events: _log10_floor(np.abs(events.best_aptrk.dxy/events.best_aptrk.dz)).to_numpy(),
    'aptrk_METdPhi':          lambda events: _aptrk_METdPhi(events).to_numpy(),
    'aptrk_cosMETdPhi':       lambda events: np.cos(_aptrk_METdPhi(events)).to_numpy(),
    # Lxy estimate |dxy|/sin(dPhi(e, ptmiss))
    'aptrk_log10_lxyEst':     lambda events: _log10_floor(np.abs(events.best_aptrk.dxy)/np.sin(_aptrk_METdPhi(events))).to_numpy(),
    'aptrk_mindRj':           lambda events: events.best_aptrk.mindRj.to_numpy(),
    'aptrk_mindPhiJ':         lambda events: events.best_aptrk.mindPhiJ.to_numpy(),
    'aptrk_dRj0':             lambda events: events.best_aptrk.dRj0.to_numpy(),
    'aptrk_log10_trkChi2':    lambda events: _log10_floor(events.best_aptrk.trkChi2).to_numpy(),
    'aptrk_trkProb':          lambda events: events.best_aptrk.trkProb.to_numpy(),
    'aptrk_numTrackerHits':   lambda events: events.best_aptrk.numTrackerHits.to_numpy(),
    'aptrk_numPixHits':       lambda events: events.best_aptrk.numPixHits.to_numpy(),
    'aptrk_ID':               lambda events: events.best_aptrk.ID.to_numpy(),
    'aptrk_log10_PFRelIso':   lambda events: _log10_floor(events.best_aptrk.PFRelIso).to_numpy(),
    'aptrk_log10_miniRelIso': lambda events: _log10_floor(events.best_aptrk.miniRelIso).to_numpy(),
    'aptrk_log10_trkRelIso':  lambda events: _log10_floor(events.best_aptrk.trkRelIso).to_numpy(),
    'aptrk_HoverE':           lambda events: events.best_aptrk.HoverE.to_numpy(),
    'aptrk_EoverPInv':        lambda events: events.best_aptrk.abs1overEm1overP.to_numpy(),
    'aptrk_dEtaSeed':         lambda events: events.best_aptrk.absdEtaSeed.to_numpy(),
    'aptrk_dPhiIn':           lambda events: events.best_aptrk.absdPhiIn.to_numpy(),
    'aptrk_sigmaIetaIeta':    lambda events: events.best_aptrk.full55sigmaIetaIeta.to_numpy(),
    'aptrk_scEtaWidth':       lambda events: events.best_aptrk.scEtaWidth.to_numpy(),
    'aptrk_scPhiWidth':       lambda events: events.best_aptrk.scPhiWidth.to_numpy(),
    'aptrk_r9':               lambda events: np.minimum(events.best_aptrk.full55r9, 2).to_numpy(),
    'aptrk_sigmaIphiIphi':    lambda events: np.minimum(events.best_aptrk.full55sigmaIphiIphi, 0.1).to_numpy(),
    'aptrk_e1x5Frac':         lambda events: _clip_ratio(events.best_aptrk.full55e1x5/events.best_aptrk.full55e5x5).to_numpy(),
    'aptrk_e2x5Frac':         lambda events: _clip_ratio(events.best_aptrk.full55e2x5Max/events.best_aptrk.full55e5x5).to_numpy(),
    'aptrk_scNClus':          lambda events: events.best_aptrk.scClustersSize.to_numpy(),
    'aptrk_scEoverP':         lambda events: _clip_ratio(events.best_aptrk.scEnergy/(events.best_aptrk.pt*np.cosh(events.best_aptrk.eta))).to_numpy(),
    'aptrk_scRawFrac':        lambda events: _clip_ratio(events.best_aptrk.scRawE/events.best_aptrk.scEnergy).to_numpy(),
    'aptrk_log10_dEtaSCTrk':  lambda events: _log10_floor(np.abs(events.best_aptrk.scEta - events.best_aptrk.eta)).to_numpy(),
    'aptrk_missingInnerHits': lambda events: events.best_aptrk.expMissingInnerHits.to_numpy(),
    'aptrk_conversionVeto':   lambda events: ak.values_astype(events.best_aptrk.conversionVeto,int).to_numpy(),
    'aptrk_svProxyVxy':       lambda events: events.best_aptrk.svProxyVxy.to_numpy(),
}

def makeBDTinputs(events, features="comb11"):
    '''
    Build the BDT input array, columns in the order of the feature set.
    features: a key of FEATURE_SETS in trainBDT/feature_sets.py (e.g. "AN"), or a list of variable names
              (e.g. the "variables" entry of a trained model's models/variables_*.json)
    Default "comb11" is the 12-variable set used by the legacy BDT_BJetMedium*/BDT_NJetL* models.
    '''
    variables = FEATURE_SETS[features] if isinstance(features, str) else list(features)
    missing = [v for v in variables if v not in BDT_VARIABLES]
    if len(missing) > 0:
        raise KeyError(f'BDT variables with no definition in analysisSubroutines.BDT_VARIABLES: {missing}')

    input = np.stack([BDT_VARIABLES[v](events) for v in variables], axis=1)

    return input


def makeBDTinputs_ABCD(events): # Current BDT for SR vtx cut
    '''
    # Comb 4
    variables = ['sel_vtx_chi2',
             'sel_vtx_METdPhi', # refit phi?
             'sel_vtx_m_refit',
             'sel_vtx_dR_refit',
             'sel_vtx_minDxy_refit',
             'vxy_corr',
             'sel_vtx_prod_eta', # refit eta?
             'met_leadPt_ratio',
            ]
    '''
    mindxy = np.minimum(np.abs(events.sel_vtx.e1.refit_dxy), np.abs(events.sel_vtx.e2.refit_dxy))
    sel_vtx_chi2_arr = events.sel_vtx.reduced_chi2.to_numpy()
    sel_vtx_METdPhi_arr = np.abs(events.sel_vtx.METdPhi).to_numpy()
    sel_vtx_m_arr = events.sel_vtx.refit_m.to_numpy()
    sel_vtx_dR_arr = events.sel_vtx.refit_dR.to_numpy()
    sel_vtx_minDxy_arr = mindxy.to_numpy()
    sel_vtx_vxy_arr = events.sel_vtx.vxy.to_numpy()
    vxy_signif_arr = (events.sel_vtx.vxy/events.sel_vtx.sigmavxy).to_numpy()
    cos_collinear_arr = events.sel_vtx.cos_collinear_fromPV_refit.to_numpy()
    sel_vtx_prod_eta_arr = (events.sel_vtx.e1.eta * events.sel_vtx.e2.eta).to_numpy()
    met_leadPt_ratio_arr = (events.PFMET.pt/events.PFJet.pt[:,0]).to_numpy()
    jetMETdPhi_arr = np.abs(events.PFJet.METdPhi[:,0]).to_numpy()
    minJetMETdPhi_arr = ak.min(np.abs(events.PFJet.METdPhi),axis=1).to_numpy()
    logdxydz_arr = np.minimum(np.log10(np.abs(events.sel_vtx.e1.dxy/events.sel_vtx.e1.dz)), np.log10(np.abs(events.sel_vtx.e2.dxy/events.sel_vtx.e2.dz)))

#    input_arrs = (sel_vtx_chi2_arr, sel_vtx_METdPhi_arr, sel_vtx_m_arr, sel_vtx_dR_arr, \
#                  sel_vtx_minDxy_arr, sel_vtx_vxy_arr, sel_vtx_prod_eta_arr, met_leadPt_ratio_arr
#                 )

#    input_arrs = (sel_vtx_chi2_arr, sel_vtx_METdPhi_arr, sel_vtx_m_arr, sel_vtx_dR_arr, \
#                  sel_vtx_minDxy_arr, sel_vtx_vxy_arr, sel_vtx_prod_eta_arr
#                 )

    input_arrs = (sel_vtx_chi2_arr, sel_vtx_METdPhi_arr, sel_vtx_m_arr, sel_vtx_dR_arr, \
                  sel_vtx_minDxy_arr, sel_vtx_vxy_arr, sel_vtx_prod_eta_arr, logdxydz_arr
                   )

    input = np.stack(input_arrs, axis=1)
    return input

def getBDTscore(arr, model):
    # load the pre-trained model
    trained_model = xgb.XGBRegressor()
    trained_model.load_model(model)

    # get BDT score
    score = trained_model.predict(arr)

    return score

def getBDTscore_kfold(events, vars_json):
    '''
    BDT score from a k-fold cross-trained model (trainBDT/BDTutils_kfold.train_bdt).
    vars_json: the model's models/variables_<name>.json, giving the variables, k and the fold model paths
               (relative paths are taken relative to the trainBDT directory, i.e. the parent of models/)
    Each event is scored by models[eventNum % k], the fold model that did not train on it. The same rule is
    applied to data and MC.
    '''
    with open(vars_json) as fin:
        vars_dict = json.load(fin)
    if vars_dict.get('fold_rule') != 'eventNum % k':
        raise ValueError(f"{vars_json}: unsupported fold_rule {vars_dict.get('fold_rule')}")
    k = vars_dict['k']
    if len(vars_dict['models']) != k:
        raise ValueError(f"{vars_json}: k = {k} but {len(vars_dict['models'])} fold models are listed")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(vars_json)))
    model_paths = [m if os.path.isabs(m) else os.path.join(base_dir, m) for m in vars_dict['models']]

    arr = makeBDTinputs(events, vars_dict['variables'])
    folds = (events.eventNum.to_numpy().astype(np.uint64) % np.uint64(k)).astype(int)

    score = np.full(len(arr), -1.0)
    for i, path in enumerate(model_paths):
        in_fold = folds == i
        if np.sum(in_fold) == 0:
            continue
        trained_model = xgb.XGBClassifier()
        trained_model.load_model(path)
        score[in_fold] = trained_model.predict_proba(arr[in_fold])[:,1]

    return score

def prepareBDT(events, model):
    if (len(events) != 0) and (model != None):
        input = makeBDTinputs_ABCD(events)
        score_BDT = getBDTscore(input, model)
        
        events['BDTScore'] = score_BDT

def getEventsSelVtxIsTruthMatched(events):
# for signal MC, return the events where selected vertex (lowest chi2) passes the truth-matching (gen-matching)
    e1_match = matchedVertexElectron(events,1)
    e2_match = matchedVertexElectron(events,2)
    events["sel_vtx","match"] = ak.sum(np.stack((e1_match, e2_match)), axis=0)   
    #events["sel_vtx","match"] = ak.values_astype(ak.where(e1_match*e2_match == -1,2,ak.where(np.abs(e1_match)+np.abs(e2_match) > 0,1,0)),np.int32)
 
    return events[events.sel_vtx.match == 2]

def getTrueVertex(events, evt_vtx):
    e1match = evt_vtx.e1_isMatched == True
    e2match = evt_vtx.e2_isMatched == True

    has_matched_vtx = (ak.sum(e1match & e2match, axis=-1, keepdims=True) != 0)
    idx_vtxMatch = ak.argmin(ak.where(e1match & e2match == True, 0, 1),axis=1,keepdims=True)

    return idx_vtxMatch, has_matched_vtx

def selectTrueVertex(events, evt_vtx): 
    '''
    Select vertex formed with the reco e+,e- that are closest to gen e+,e- (true vertex); instead of the vertex with the lowest chi2.
    dR(gen, reco) < 0.1 gen matching cut is not applied when doGenMatch is set to False.

    - To call this function, in analysisTools; replace the line of `routines.selectBestVertex(events)` like the following

    if info['type'] == "signal":
        events = routines.selectTrueVertex(events, events.good_vtx)           # select the true vertex

    - To run it without electron cuts applied to vertex electrons, add the following lines before `events = events[events.nGoodVtx > 0]` cut
    
    if info['type'] == "signal":
        events = routines.selectTrueVertex(events, events.vtx)           # select the true vertex

    '''
    # Sam edits 5/31/24: changing this to use the vtx_isMatched field that I added to the ntuples - simplifies this function
    # first slim down to events with a matched vertex
    cut_hasVtx = ak.any(evt_vtx.isMatched,axis=1)
    events = events[cut_hasVtx]
    evt_vtx = evt_vtx[cut_hasVtx]

    # next, select the matched vertex
    sel_vtx = ak.flatten(evt_vtx[evt_vtx.isMatched])
    events.__setitem__("sel_vtx",sel_vtx)

    return events

def selectTrueAndMinChi2Vtx(events, evt_vtx, doGenMatch=False): 
    '''
    Select vertex formed with the reco e+,e- that are closest to gen e+,e- (true vertex) that is also the lowest chi2 vertex.
    dR(gen, reco) < 0.1 gen matching cut is not applied when doGenMatch is set to False.

    - To call this function, in analysisTools; replace the line of `routines.selectBestVertex(events)` like the following

    if info['type'] == "signal":
        events = routines.selectTrueAndMinChi2Vertex(events, events.good_vtx, doGenMatch=False)      # select the true & min chi2 vertex

    - To run it without electron cuts applied to vertex electrons, add the following lines before `events = events[events.nGoodVtx > 0]` cut
    
    if info['type'] == "signal":
        events = routines.selectTrueAndMinChi2Vertex(events, events.vtx, doGenMatch=False)           # select the true vertex

    '''
    
    # Index of true vertex in each event; for events that have the true vertex
    idx_vtxMatch, has_matched_vtx = getTrueVertex(events, evt_vtx, doGenMatch=doGenMatch)
    idx_vtxMatch = idx_vtxMatch[has_matched_vtx]
    
    # Index of vertex with the lowest chi2 in each event; for events that have the true vertex
    idx_minChi2 = ak.argmin(evt_vtx.reduced_chi2,axis=1,keepdims=True)[has_matched_vtx]

    events = events[ak.flatten(idx_vtxMatch == idx_minChi2)] # reject the events where the true vtx is not the same as the min chi2 vtx

    return events


#############################################
########## Specialized routines #############
#############################################

# Must specify which ones you want to run in the histogram config (will need to run the ones that make the vars for your histograms)

def eleVtxGenMatching(events):
    # Electron collections
    ele = events.Electron
    lpt_ele = events.LptElectron
    cand_ele = events.EleCand
    gen_ele = events.GenEle
    gen_pos = events.GenPos

    # Electron gen-matches
    ele_matches = events.GenEleMatches
    pos_matches = events.GenPosMatches
    ele_match = events.GenEleMatch
    pos_match = events.GenPosMatch
    ele_matchC = events.GenEleMatchC
    pos_matchC = events.GenPosMatchC

    # Find unique matches with different collections / uniqueness schemes
    ematch, pmatch = findUniqueMatches(ele_matches,ele_match,pos_matches,pos_match)
    ematch11, pmatch11 = findUniqueMatches(ele_matches,ele_match,pos_matches,pos_match,allow11=True)
    ematchC, pmatchC = findUniqueMatches(ele_matches,ele_matchC,pos_matches,pos_matchC,useCands=True)
    ematchC11, pmatchC11 = findUniqueMatches(ele_matches,ele_matchC,pos_matches,pos_matchC,allow11=True,useCands=True)

    events.__setitem__("ematch",ematch)
    events.__setitem__("pmatch",pmatch)
    events.__setitem__("ematch11",ematch11)
    events.__setitem__("pmatch11",pmatch11)
    events.__setitem__("ematchC",ematchC)
    events.__setitem__("pmatchC",pmatchC)
    events.__setitem__("ematchC11",ematchC11)
    events.__setitem__("pmatchC11",pmatchC11)

    #####################################
    ####### VERTEX MATCHING STUFF #######
    #####################################

    # masks for different vertex match types, low/reg only
    noMatch_RL = (ematch.typ == 0) & (pmatch.typ == 0)
    matchRR_RL = (ematch.typ == 1) & (pmatch.typ == 1)
    matchLR_RL = ((ematch.typ == 1) & (pmatch.typ == 2)) | ((ematch.typ == 2) & (pmatch.typ == 1))
    matchLL_RL = (ematch.typ == 2) & (pmatch.typ == 2)
    ones = ak.ones_like(ematch.typ)
    zeros = ak.zeros_like(ematch.typ)
    matchType_RL = ak.where(noMatch_RL,zeros,-1*ones)
    matchType_RL = ak.where(matchRR_RL,ones,matchType_RL)
    matchType_RL = ak.where(matchLR_RL,2*ones,matchType_RL)
    matchType_RL = ak.where(matchLL_RL,3*ones,matchType_RL)

    events.__setitem__("eeMatchRR_RL",matchRR_RL)
    events.__setitem__("eeMatchLR_RL",matchLR_RL)
    events.__setitem__("eeMatchLL_RL",matchLL_RL)
    events.__setitem__("eeMatchType_RL",matchType_RL)

    # masks for different vertex match types, low/reg/cand
    noMatch_RLC = (ematchC.typ == 0) & (pmatchC.typ == 0)
    matchRR_RLC = (ematchC.typ == 1) & (pmatchC.typ == 1)
    matchRC_RLC = ((ematchC.typ == 1) & (pmatchC.typ == 3)) | ((ematchC.typ == 3) & (pmatchC.typ == 1))
    matchLR_RLC = ((ematchC.typ == 1) & (pmatchC.typ == 2)) | ((ematchC.typ == 2) & (pmatchC.typ == 1))
    matchLC_RLC = ((ematchC.typ == 2) & (pmatchC.typ == 3)) | ((ematchC.typ == 3) & (pmatchC.typ == 2))
    matchLL_RLC = (ematchC.typ == 2) & (pmatchC.typ == 2)
    matchCC_RLC = (ematchC.typ == 3) & (pmatchC.typ == 3)
    ones = ak.ones_like(ematchC.typ)
    zeros = ak.zeros_like(ematchC.typ)
    matchType_RLC = ak.where(noMatch_RLC,zeros,-1*ones)
    matchType_RLC = ak.where(matchRR_RLC,ones,matchType_RLC)
    matchType_RLC = ak.where(matchLR_RLC,2*ones,matchType_RLC)
    matchType_RLC = ak.where(matchLL_RLC,3*ones,matchType_RLC)
    matchType_RLC = ak.where(matchRC_RLC,4*ones,matchType_RLC)
    matchType_RLC = ak.where(matchLC_RLC,5*ones,matchType_RLC)
    matchType_RLC = ak.where(matchCC_RLC,6*ones,matchType_RLC)

    events.__setitem__("eeMatchRR_RLC",matchRR_RLC)
    events.__setitem__("eeMatchRC_RLC",matchRC_RLC)
    events.__setitem__("eeMatchLR_RLC",matchLR_RLC)
    events.__setitem__("eeMatchLC_RLC",matchLC_RLC)
    events.__setitem__("eeMatchLL_RLC",matchLL_RLC)
    events.__setitem__("eeMatchCC_RLC",matchCC_RLC)
    events.__setitem__("eeMatchType_RLC",matchType_RLC)

    #######################################
    ####### ELECTRON MATCHING STUFF #######
    #######################################
    # calculating other useful quantities
    nEmatch = ak.count(ele_matches[ele_matches.typ != 3].dr,axis=1)
    nPmatch = ak.count(pos_matches[pos_matches.typ != 3].dr,axis=1)
    nEmatchC = ak.count(ele_matches.dr,axis=1)
    nPmatchC = ak.count(pos_matches.dr,axis=1)

    events.__setitem__("nEmatch",nEmatch)
    events.__setitem__("nPmatch",nPmatch)
    events.__setitem__("nEmatchC",nEmatchC)
    events.__setitem__("nPmatchC",nPmatchC)

    # determining e+e- "match classes" for each event
    zeros = ak.zeros_like(ematch.typ) # generic vector of zeros for each event
    ones = ak.ones_like(ematch.typ) # generic vector fo ones for each event
    
    noMatch = (ematch11.typ == 0) & (pmatch11.typ == 0)
    oneMatch = ((ematch11.typ != 0) & (pmatch11.typ == 0)) | ((ematch11.typ == 0) & (pmatch11.typ != 0))
    degenMatch = (ematch11.typ != 0) & (pmatch11.typ != 0) & ((ematch11.typ == pmatch11.typ) & (ematch11.ind == pmatch11.ind))
    uniqMatch = (ematch11.typ != 0) & (pmatch11.typ != 0) & ((ematch11.typ != pmatch11.typ) | (ematch11.ind != pmatch11.ind))
    matchClass = ak.where(noMatch,zeros,-1*ones)
    matchClass = ak.where(oneMatch,ones,matchClass)
    matchClass = ak.where(degenMatch,2*ones,matchClass)
    matchClass = ak.where(uniqMatch,3*ones,matchClass)

    events.__setitem__("eleMatchClass",matchClass)

    noMatchC = (ematchC11.typ == 0) & (pmatchC11.typ == 0)
    oneMatchC = ((ematchC11.typ != 0) & (pmatchC11.typ == 0)) | ((ematchC11.typ == 0) & (pmatchC11.typ != 0))
    degenMatchC = (ematchC11.typ != 0) & (pmatchC11.typ != 0) & ((ematchC11.typ == pmatchC11.typ) & (ematchC11.ind == pmatchC11.ind))
    uniqMatchC = (ematchC11.typ != 0) & (pmatchC11.typ != 0) & ((ematchC11.typ != pmatchC11.typ) | (ematchC11.ind != pmatchC11.ind))
    matchClassC = ak.where(noMatchC,zeros,-1*ones)
    matchClassC = ak.where(oneMatchC,ones,matchClassC)
    matchClassC = ak.where(degenMatchC,2*ones,matchClassC)
    matchClassC = ak.where(uniqMatchC,3*ones,matchClassC)

    events.__setitem__("eleMatchClassC",matchClassC)
    
def genParticles(events):
    gen_eles = ak.concatenate([events.GenEle,events.GenPos])
    gen_ele = events.GenEle
    gen_pos = events.GenPos
    ee = events.genEE

    """histos['ele_kinematics'].fill(sample=samp,cut=cut,ele_type="Generator",
                        pt=gen_eles.pt,eta=gen_eles.eta,phi=gen_eles.phi)
    histos['gen_displacement'].fill(sample=samp,cut=cut,
                        vxy=gen_eles.vxy,
                        vz=gen_eles.vz)
    histos["gen_ee_kinematics"].fill(sample=samp,cut=cut,
                mass=ee.mass,
                dR=ee.dr)"""

def conversions(events,histos,samp,cut):
    eles = events.Electron
    lpt_eles = events.LptElectron
    convs = events.Conversion
    gen_eles = events.GenPart[np.abs(events.GenPart.ID) == 11]
    gen_ele = ak.flatten(events.GenPart[events.GenPart.ID == 11])
    gen_pos = ak.flatten(events.GenPart[events.GenPart.ID == -11])

    eles_dir = ak.zip(
        {
            "x":eles.eta,
            "y":eles.phi
        },
        with_name="TwoVector"
    )
    lpt_eles_dir = ak.zip(
        {
            "x":lpt_eles.eta,
            "y":lpt_eles.phi
        },
        with_name="TwoVector"
    )
    conv1_dir = ak.zip(
        {
            "x":convs.trk1_innerEta,
            "y":convs.trk1_innerPhi,
        },
        with_name="TwoVector"
    )
    conv2_dir = ak.zip(
        {
            "x":convs.trk2_innerEta,
            "y":convs.trk2_innerPhi,
        },
        with_name="TwoVector"
    )
    gen_ele_dir = ak.zip(
        {
            "x":gen_ele.eta,
            "y":gen_ele.phi,
        },
        with_name="TwoVector"
    )
    gen_pos_dir = ak.zip(
        {
            "x":gen_pos.eta,
            "y":gen_pos.phi,
        },
        with_name="TwoVector"
    )

    all_eles_dir = ak.concatenate([eles_dir,lpt_eles_dir,conv1_dir,conv2_dir],axis=1)
    all_eles_labels = ak.concatenate([ak.ones_like(eles.eta),2*ak.ones_like(lpt_eles.eta),
                                        3*ak.ones_like(convs.trk1_innerEta),3*ak.ones_like(convs.trk2_innerEta)],axis=1)

    dR_e = (all_eles_dir - gen_ele_dir).r
    dR_p = (all_eles_dir - gen_pos_dir).r
    nearest_e = ak.argmin(dR_e,axis=1,keepdims=True)
    nearest_p = ak.argmin(dR_p,axis=1,keepdims=True)
    mindR_e = ak.fill_none(ak.flatten(dR_e[nearest_e]),999)
    mindR_p = ak.fill_none(ak.flatten(dR_p[nearest_p]),999)
    type_e_nearest = ak.fill_none(ak.flatten(all_eles_labels[nearest_e]),0)
    type_p_nearest = ak.fill_none(ak.flatten(all_eles_labels[nearest_p]),0)
    
    match_e = mindR_e < 0.1
    match_p = mindR_p < 0.1
    type_e_nearest = type_e_nearest*ak.values_astype(match_e,int) # sets match type to 0 (no match) where dR < 0.1 criterion not satisfied
    type_p_nearest = type_p_nearest*ak.values_astype(match_p,int)
    histos['match_matrix'].fill(sample=samp,
                    e_matchType=type_e_nearest,
                    p_matchType=type_p_nearest)

    ## Conversion-specific studies
    d1e = (conv1_dir - gen_ele_dir).r
    d1p = (conv1_dir - gen_pos_dir).r
    d2e = (conv2_dir - gen_ele_dir).r
    d2p = (conv2_dir - gen_pos_dir).r
    ## Matching to most nearby gen object (possible for both conv eles matched to same object)
    d1e_min = ak.fill_none(ak.flatten(d1e[ak.argmin(d1e,axis=1,keepdims=True)]),999)
    d1p_min = ak.fill_none(ak.flatten(d1p[ak.argmin(d1p,axis=1,keepdims=True)]),999)
    d2e_min = ak.fill_none(ak.flatten(d2e[ak.argmin(d2e,axis=1,keepdims=True)]),999)
    d2p_min = ak.fill_none(ak.flatten(d2p[ak.argmin(d2p,axis=1,keepdims=True)]),999)
    matchType_conv1 = ak.values_astype(d1e_min<0.1,int) + 2*ak.values_astype(d1p_min<0.1,int) #0 if no match, 1 if match to e, 2 if match to p, 3 if match to both
    matchType_conv2 = ak.values_astype(d2e_min<0.1,int) + 2*ak.values_astype(d2p_min<0.1,int)
    fullUniqMatch = ((matchType_conv1 == 1) & (matchType_conv2 == 2)) | ((matchType_conv1 == 2) & (matchType_conv2 == 1))
    fullMatch = (matchType_conv1 > 0) & (matchType_conv2 > 0)
    anyMatch = (matchType_conv1 > 0) | (matchType_conv2 > 0)
    histos['conv_match_matrix'].fill(sample=samp,cut=cut,
                        match="all",
                        c1_matchType=matchType_conv1,
                        c2_matchType=matchType_conv2)
    histos['conv_match_matrix'].fill(sample=samp,cut=cut,
                        match="fullUnique",
                        c1_matchType=matchType_conv1[fullUniqMatch],
                        c2_matchType=matchType_conv2[fullUniqMatch])
    histos['conv_match_matrix'].fill(sample=samp,cut=cut,
                        match="full",
                        c1_matchType=matchType_conv1[fullMatch],
                        c2_matchType=matchType_conv2[fullMatch])
    histos['conv_match_matrix'].fill(sample=samp,cut=cut,
                        match="any",
                        c1_matchType=matchType_conv1[anyMatch],
                        c2_matchType=matchType_conv2[anyMatch])
    ## Attempting un-ambiguous matches - i.e. "best" matches
    ## If e.g. both conv electrons are best matched to the same object, but one is *better* matched and the 
    ## other could also be matched to the other gen object, just not as well
    both_c1 = (matchType_conv1 == 3)
    both_c2 = (matchType_conv2 == 3)
    # zeroing out the "both" matches
    uniqMatch_conv1 = matchType_conv1*ak.values_astype(~both_c1,int)
    uniqMatch_conv2 = matchType_conv2*ak.values_astype(~both_c2,int)
    # setting to 1 or 2 based on smaller dR, only where there was a "both" match
    uniqMatch_conv1 = uniqMatch_conv1 + ak.values_astype(both_c1,int)*(ak.values_astype(d1e_min < d1p_min,int) + 2*ak.values_astype(d1e_min > d1p_min,int))
    uniqMatch_conv2  = uniqMatch_conv2 + ak.values_astype(both_c2,int)*(ak.values_astype(d2e_min < d2p_min,int) + 2*ak.values_astype(d2e_min > d2p_min,int))
    # Disambiguate some "double" matches -- e.g. conv1 and conv2 both matched to same gen object
    c1c2_e = (uniqMatch_conv1 == uniqMatch_conv2) & (uniqMatch_conv1 == 1)
    c1c2_p = (uniqMatch_conv1 == uniqMatch_conv2) & (uniqMatch_conv1 == 2)
    # zeroing out the "double" matches
    oldMatch_conv1 = 1*uniqMatch_conv1
    oldMatch_conv2 = 1*uniqMatch_conv2
    uniqMatch_conv1 = uniqMatch_conv1*ak.values_astype(~c1c2_e,int)*ak.values_astype(~c1c2_p,int)
    uniqMatch_conv2 = uniqMatch_conv2*ak.values_astype(~c1c2_e,int)*ak.values_astype(~c1c2_p,int)
    # When c1 and c2 are matched to the same object, see if there's a distinct matching possible instead
    switch1_e2p = (c1c2_e) & (d1p_min < 0.1) & ( (d1e_min >= d2e_min) | (d2p_min > 0.1) )
    switch1_p2e = (c1c2_p) & (d1e_min < 0.1) & ( (d1p_min >= d2p_min) | (d2e_min > 0.1) )
    switch2_e2p = (c1c2_e) & (d2p_min < 0.1) & ( (d2e_min > d1e_min) | (d1p_min > 0.1) )
    switch2_p2e = (c1c2_p) & (d2e_min < 0.1) & ( (d2p_min > d1p_min) | (d1e_min > 0.1) )
    no_switch1 = (c1c2_e & (~switch1_e2p)) | (c1c2_p & (~switch1_p2e))
    no_switch2 = (c1c2_e & (~switch2_e2p)) | (c1c2_p & (~switch2_p2e))
    uniqMatch_conv1 = uniqMatch_conv1 + ak.values_astype(switch1_p2e,int) + 2*ak.values_astype(switch1_e2p,int) + oldMatch_conv1*ak.values_astype(no_switch1,int)
    uniqMatch_conv2 = uniqMatch_conv2 + ak.values_astype(switch2_p2e,int) + 2*ak.values_astype(switch2_e2p,int) + oldMatch_conv2*ak.values_astype(no_switch2,int)

    histos['conv_match_matrix_uniq'].fill(sample=samp,cut=cut,
                                match="all",
                                c1_matchType=uniqMatch_conv1,
                                c2_matchType=uniqMatch_conv2)
    histos['conv_match_matrix_uniq'].fill(sample=samp,cut=cut,
                                match="full",
                                c1_matchType=uniqMatch_conv1[fullMatch],
                                c2_matchType=uniqMatch_conv2[fullMatch])
    histos['conv_match_matrix_uniq'].fill(sample=samp,cut=cut,
                                match="any",
                                c1_matchType=uniqMatch_conv1[anyMatch],
                                c2_matchType=uniqMatch_conv2[anyMatch])

##### Helper functions for other routines #####

def findNearestReco(gen,reco,types,thresh=0.1):
    # construct eta-phi vectors
    gen_r = ak.zip({"x":gen.eta,"y":gen.phi},with_name="TwoVector")
    reco_r = ak.zip({"x":reco.eta,"y":reco.phi},with_name="TwoVector")
    # compute dRs
    dr = (reco_r - gen_r).r  
    # sort by ascending dR
    isort = ak.argsort(dr,axis=1)
    dr = dr[isort]
    types = types[isort]
    # keep only matches with dR < threshold
    match = dr < thresh
    dr = dr[match]
    types = types[match]
    imatch = isort[match] 

    return imatch, types, dr

def findMatches(gen1,gen2,reco,recoType):
    i1, t1, dr1 = findNearestReco(gen1,reco,recoType)
    i2, t2, dr2 = findNearestReco(gen2,reco,recoType)
    return i1, t1, dr1, i2, t2, dr2

def findUniqueMatches(ele_matches,best_ele_match,pos_matches,best_pos_match,useCands=False,allow11=False):
    if not useCands:
        ele_matches = ele_matches[ele_matches.typ != 3]
        pos_matches = pos_matches[pos_matches.typ != 3]
    numE = ak.count(ele_matches.typ,axis=1)
    numP = ak.count(pos_matches.typ,axis=1)
    idx = ak.Array(np.arange(len(best_ele_match)))

    partitions = []
    ele = []
    pos = []

    for i in range(1):
        # removing events where one or more objects has no match
        cutA = (numE > 0) & (numP > 0)
        ele.append(best_ele_match[~cutA])
        pos.append(best_pos_match[~cutA])
        partitions.append(idx[~cutA])
        ele_matches = ele_matches[cutA]
        best_ele_match = best_ele_match[cutA]
        pos_matches = pos_matches[cutA]
        best_pos_match = best_pos_match[cutA]
        idx = idx[cutA]
        numE = numE[cutA]
        numP = numP[cutA]

        if len(numE) == 0:
            break

        # remove events with distinct match
        cutB = (best_ele_match.typ == best_pos_match.typ) & (best_ele_match.ind == best_pos_match.ind)
        ele.append(best_ele_match[~cutB])
        pos.append(best_pos_match[~cutB])
        partitions.append(idx[~cutB])
        ele_matches = ele_matches[cutB]
        best_ele_match = best_ele_match[cutB]
        pos_matches = pos_matches[cutB]
        best_pos_match = best_pos_match[cutB]
        idx = idx[cutB]
        numE = numE[cutB]
        numP = numP[cutB]

        if len(numP) == 0:
            break

        # sorting remaining matches by dR
        sort_ele = ak.argsort(ele_matches.dr,axis=1)
        sort_pos = ak.argsort(pos_matches.dr,axis=1)
        ele_matches = ele_matches[sort_ele]
        pos_matches = pos_matches[sort_pos]
        
        cutC = (numE == 1) & (numP == 1)
        cutD = (numE >= 2) & (numP == 1)
        cutE = (numE == 1) & (numP >= 2)
        cutF = (numE >= 2) & (numP >= 2)

        if ak.count_nonzero(cutC) > 0:
            ele_best = best_ele_match[cutC]
            pos_best = best_pos_match[cutC]
            if not allow11:
                ele_best = ak.where(ele_best.dr < pos_best.dr,ele_best,ak.full_like(ele_best,0))
                pos_best = ak.where(pos_best.dr < ele_best.dr,pos_best,ak.full_like(pos_best,0))
            ele.append(ele_best)
            pos.append(pos_best)
            partitions.append(idx[cutC])
        if ak.count_nonzero(cutD) > 0:
            ele_best = ele_matches[cutD][:,1]
            pos_best = best_pos_match[cutD]
            ele.append(ele_best)
            pos.append(pos_best)
            partitions.append(idx[cutD])
        if ak.count_nonzero(cutE) > 0:
            ele_best = best_ele_match[cutE]
            pos_best = pos_matches[cutE][:,1]
            ele.append(ele_best)
            pos.append(pos_best)
            partitions.append(idx[cutE])
        if ak.count_nonzero(cutF) > 0:
            ele_best = ak.where(best_ele_match[cutF].dr < best_pos_match[cutF].dr,ele_matches[cutF][:,0],ele_matches[cutF][:,1])
            pos_best = ak.where(best_pos_match[cutF].dr < best_ele_match[cutF].dr,pos_matches[cutF][:,0],pos_matches[cutF][:,1])
            ele.append(ele_best)
            pos.append(pos_best)
            partitions.append(idx[cutF])
    
    all_partitions = ak.concatenate(partitions)
    reorder = ak.argsort(all_partitions)
    ele_out = ak.concatenate(ele)[reorder]
    pos_out = ak.concatenate(pos)[reorder]

    return ele_out, pos_out
