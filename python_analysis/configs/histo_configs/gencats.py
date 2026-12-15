try:
    from histobins import *
except ModuleNotFoundError:
    from configs.hists.histobins import *
try:
    from analysisTools.analysisSubroutines import TRUTH_CATS, deltaPhi, truthMatch
except ModuleNotFoundError:  # analysisTools/ itself on sys.path
    from analysisSubroutines import TRUTH_CATS, deltaPhi, truthMatch
from hist import Hist
from hist.axis import StrCategory, IntCategory
import hist
import numpy as np
import awkward as ak

# Gen ee kinematics split (in separate hists) by
#   - the event truth category (setEventTruthCats -> events.truth_category)
#   - the number of distinct reco objects gen-matched to GenEle/GenPos (setEventTruthNMatches):
#     AllLptElectrons + Photons combined, AllLptElectrons only, Photons only.
# All are set in computeExtraVariables for signal.

# --- local axes ---
# split key -> (events field, category axis)
_SPLITS = {
    "truthcat":  ("truth_category",  StrCategory(TRUTH_CATS, name="truthcat", label="Truth category")),
    "nmatch":    ("nRecoMatches",    IntCategory([0, 1, 2],  name="nmatch",   label="N matched reco objects")),
    "nmatchele": ("nRecoEleMatches", IntCategory([0, 1, 2],  name="nmatch",   label="N matched AllLptElectrons")),
    "nmatchpho": ("nRecoPhoMatches", IntCategory([0, 1, 2],  name="nmatch",   label="N matched Photons")),
}

ee_pt       = Regular(50, 0, 50,      name="pt",       label="$p_{T}^{ee}$ (GeV)")
ee_eta      = Regular(60, -3, 3,      name="eta",      label=r"$\eta^{ee}$")
ee_dr       = Regular(50, 0, 1,       name="dr",       label=r"$\Delta R_{ee}$")
ee_dr_log   = Regular(50, 1e-5, 1,    name="dr",       label=r"$\Delta R_{ee}$", transform=transform.log)
ee_lxy      = Regular(50, 0, 50,      name="lxy",      label="$L_{xy}$ (cm)")
ee_lxy_log  = Regular(60, 1e-4, 100,  name="lxy",      label="$L_{xy}$ (cm)", transform=transform.log)
ee_pt_asym  = Regular(50, 0, 1,       name="asym",     label=r"$|p_T^{e^-} - p_T^{e^+}|/(p_T^{e^-} + p_T^{e^+})$")
ee_met_dphi     = Regular(64, 0, np.pi,     name="dphi", label=r"$|\Delta\phi(ee, p_T^{miss,gen})|$")
ee_met_dphi_log = Regular(60, 1e-4, np.pi,  name="dphi", label=r"$|\Delta\phi(ee, p_T^{miss,gen})|$", transform=transform.log)

# coarse axes (log where a log version exists), for the 2D hists only
ee_pt_coarse           = Regular(5, 0, 50,         name="pt",     label="$p_{T}^{ee}$ (GeV)")
ee_abseta_coarse       = Regular(6, 0, 3,          name="abseta", label=r"$|\eta^{ee}|$")
ee_dr_log_coarse       = Regular(5, 1e-5, 1,       name="dr",     label=r"$\Delta R_{ee}$", transform=transform.log)
ee_lxy_log_coarse      = Regular(6, 1e-4, 100,     name="lxy",    label="$L_{xy}$ (cm)", transform=transform.log)
ee_met_dphi_log_coarse = Regular(5, 1e-4, np.pi,   name="dphi",   label=r"$|\Delta\phi(ee, p_T^{miss,gen})|$", transform=transform.log)

# axis key -> (quantity filled, axis)
_COARSE = {
    "pt_coarse":           ("pt",       ee_pt_coarse),
    "abseta_coarse":       ("abseta",   ee_abseta_coarse),
    "dr_log_coarse":       ("dr",       ee_dr_log_coarse),
    "lxy_log_coarse":      ("lxy",      ee_lxy_log_coarse),
    "met_dphi_log_coarse": ("met_dphi", ee_met_dphi_log_coarse),
}

# 1D hist key -> (quantity filled, axis)
_VARS = {
    "pt":           ("pt",       ee_pt),
    "eta":          ("eta",      ee_eta),
    "dr":           ("dr",       ee_dr),
    "dr_log":       ("dr",       ee_dr_log),
    "lxy":          ("lxy",      ee_lxy),
    "lxy_log":      ("lxy",      ee_lxy_log),
    "pt_asym":      ("pt_asym",  ee_pt_asym),
    "met_dphi":     ("met_dphi", ee_met_dphi),
    "met_dphi_log": ("met_dphi", ee_met_dphi_log),
}

# 2D hists (x, y): normal pt asym vs coarse axes -> gen_diele_<x>_vs_<y>_<split>
_AXES_2D = {**_VARS, **_COARSE}
_VARS_2D = [
    ("pt_asym", "dr_log_coarse"),
    ("pt_asym", "pt_coarse"),
    ("pt_asym", "lxy_log_coarse"),
    ("pt_asym", "met_dphi_log_coarse"),
]

# --- per-leg hists (single-e study) ---
# A leg (GenEle or GenPos) "passes" if it has a good AllLptElectron match, as in setEventTruthCats:
# truthMatch, reco pT within 100% of the gen pT, same charge. The charge cut means one electron can't
# pass for both legs. All three hists are filled UNWEIGHTED (raw MC counts), so efficiencies get
# Clopper-Pearson errors from the counts.
#
# gen_leg_eff:      every leg; pass (0/1) x gen pT x gen |eta| x ee Lxy  -> per-leg efficiency
# gen_leg_role:     legs of 'single' events (lost = the leg without a good electron, kept = the other) and
#                   legs of events with both legs passing; role x gen pT x gen |eta|  -> spectra
# gen_ee_legcells:  every event; outcome (soft leg passes: +1, hard leg passes: +2) x coarse
#                   (soft-leg pT, hard-leg pT, soft-leg |eta|, hard-leg |eta|, ee Lxy)  -> closure test
#                   (soft/hard = lower/higher gen pT)
LEG_ROLES = ['single_lost', 'single_kept', 'two_matched']

# roughly log-spaced, for log-x plots; under/overflow (< 0.1, > 50 GeV) kept in the flow bins
leg_pt      = Variable([0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50],
                       name="pt", label="Gen $e$ $p_T$ (GeV)")
leg_abseta  = Regular(6, 0, 3, name="abseta", label=r"Gen $e$ $|\eta|$")
leg_pass    = IntCategory([0, 1], name="passed", label="Good AllLptElectron match")
leg_role    = StrCategory(LEG_ROLES, name="role", label="Leg role")

# coarse cells for the closure test: no underflow, overflow kept (pT > 50 GeV, |eta| > 2.5)
cell_pt_edges  = [0, 1, 2, 3, 5, 10, 50]
cell_eta_edges = [0, 1.5, 2.5]
cell_outcome   = IntCategory([0, 1, 2, 3], name="outcome", label="Passing legs (soft: 1, hard: 2)")
cell_pt_soft   = Variable(cell_pt_edges,  name="pt_soft",  label="Softer gen $e$ $p_T$ (GeV)", underflow=False)
cell_pt_hard   = Variable(cell_pt_edges,  name="pt_hard",  label="Harder gen $e$ $p_T$ (GeV)", underflow=False)
cell_eta_soft  = Variable(cell_eta_edges, name="eta_soft", label=r"Softer gen $e$ $|\eta|$", underflow=False)
cell_eta_hard  = Variable(cell_eta_edges, name="eta_hard", label=r"Harder gen $e$ $|\eta|$", underflow=False)
# finer than ee_lxy_log_coarse below 10 cm, where both legs share a steeply falling efficiency
# (coarse Lxy cells make that shared dependence look like a leg-leg correlation in the closure)
cell_lxy       = Variable([0, 0.01, 0.03, 0.1, 0.3, 1, 2, 3, 5, 7, 10, 20, 50, 100],
                          name="lxy", label="$L_{xy}$ (cm)", underflow=False)

def make_histograms():
    W = hist.storage.Weight
    h = {f"gen_diele_{v}_{s}": Hist(samp, cut, sax, ax, storage=W())
         for v, (_, ax) in _VARS.items() for s, (_, sax) in _SPLITS.items()}
    h.update({f"gen_diele_{vx}_vs_{vy}_{s}": Hist(samp, cut, sax, _AXES_2D[vx][1], _AXES_2D[vy][1], storage=W())
              for vx, vy in _VARS_2D for s, (_, sax) in _SPLITS.items()})
    h["gen_leg_eff"] = Hist(samp, cut, leg_pass, leg_pt, leg_abseta, ee_lxy_log_coarse, storage=W())
    h["gen_leg_role"] = Hist(samp, cut, leg_role, leg_pt, leg_abseta, storage=W())
    h["gen_ee_legcells"] = Hist(samp, cut, cell_outcome, cell_pt_soft, cell_pt_hard, cell_eta_soft,
                                cell_eta_hard, cell_lxy, storage=hist.storage.Double())
    return h


def _good_ele_match(eles, gen, charge):
    """Per event: True if gen has a good AllLptElectron match (setEventTruthCats definition)."""
    m, _ = truthMatch(eles, gen)
    good = m & (np.abs(eles.pt - gen.pt) / gen.pt < 1.0) & (eles.charge == charge)
    return ak.to_numpy(ak.fill_none(ak.any(good, axis=1), False)).astype(bool)


def _fill_leg_hists(events, hists, samp, cut, lxy):
    ge, gp = events.GenEle, events.GenPos
    eles = events.AllLptElectron
    pass_ge = _good_ele_match(eles, ge, -1)
    pass_gp = _good_ele_match(eles, gp, +1)
    f = lambda x: ak.to_numpy(ak.fill_none(x, np.nan)).astype(float)
    pt_ge, pt_gp = f(ge.pt), f(gp.pt)
    eta_ge, eta_gp = np.abs(f(ge.eta)), np.abs(f(gp.eta))
    ok = ~(np.isnan(pt_ge) | np.isnan(pt_gp) | np.isnan(eta_ge) | np.isnan(eta_gp) | np.isnan(lxy))
    pass_ge, pass_gp = pass_ge[ok], pass_gp[ok]
    pt_ge, pt_gp, eta_ge, eta_gp, lxy = pt_ge[ok], pt_gp[ok], eta_ge[ok], eta_gp[ok], lxy[ok]
    cat = np.asarray(ak.to_list(events.truth_category), dtype=str)[ok]

    # efficiency: both legs
    hists["gen_leg_eff"].fill(samp=samp, cut=cut,
                              passed=np.concatenate([pass_ge, pass_gp]).astype(int),
                              pt=np.concatenate([pt_ge, pt_gp]),
                              abseta=np.concatenate([eta_ge, eta_gp]),
                              lxy=np.concatenate([lxy, lxy]))

    # spectra by role. In 'single' events exactly one leg passes (both passing would be resolved,
    # which has priority), so the failing leg is the lost one.
    single = cat == 'single'
    both = pass_ge & pass_gp
    roles, pts, etas = [], [], []
    for p_this, pt_this, eta_this in ((pass_ge, pt_ge, eta_ge), (pass_gp, pt_gp, eta_gp)):
        for role, sel in (('single_lost', single & ~p_this), ('single_kept', single & p_this),
                          ('two_matched', both)):
            roles.append(np.full(sel.sum(), role))
            pts.append(pt_this[sel])
            etas.append(eta_this[sel])
    hists["gen_leg_role"].fill(samp=samp, cut=cut, role=np.concatenate(roles),
                               pt=np.concatenate(pts), abseta=np.concatenate(etas))

    # closure cells: soft/hard by gen pT
    ge_soft = pt_ge <= pt_gp
    pass_soft = np.where(ge_soft, pass_ge, pass_gp)
    pass_hard = np.where(ge_soft, pass_gp, pass_ge)
    hists["gen_ee_legcells"].fill(samp=samp, cut=cut,
                                  outcome=pass_soft.astype(int) + 2 * pass_hard.astype(int),
                                  pt_soft=np.where(ge_soft, pt_ge, pt_gp),
                                  pt_hard=np.where(ge_soft, pt_gp, pt_ge),
                                  eta_soft=np.where(ge_soft, eta_ge, eta_gp),
                                  eta_hard=np.where(ge_soft, eta_gp, eta_ge),
                                  lxy=lxy)

subroutines = []

def fillHistos(events, hists, samp, cut, info, sum_wgt=1):
    if info['type'] != "signal":
        return
    missing = [f for f, _ in _SPLITS.values() if f not in events.fields]
    if missing:
        print(f"gencats: {missing} not set for {samp} (no AllLptElectron/Photon?), skipping")
        return

    wgt = ak.to_numpy(events.eventWgt/sum_wgt)
    ge, gp, ee = events.GenEle, events.GenPos, events.genEE

    # ee Lxy from the chi2 production vertex (as in genstudy)
    chi2 = ak.firsts(events.GenPart[np.abs(events.GenPart.ID) == 1000023])
    lxy = np.sqrt((ee.vx - chi2.vx)**2 + (ee.vy - chi2.vy)**2)

    # |dphi| between the gen ee system and gen ptmiss
    met_dphi = np.abs(deltaPhi(ee.phi, events.GenMET.phi))

    vals = {
        "pt":       ee.pt,
        "eta":      ee.eta,
        "abseta":   np.abs(ee.eta),
        "dr":       ee.dr,
        "lxy":      lxy,
        "pt_asym":  np.abs(ge.pt - gp.pt) / (ge.pt + gp.pt),
        "met_dphi": met_dphi,
    }
    vals = {q: ak.to_numpy(ak.fill_none(x, np.nan)).astype(float) for q, x in vals.items()}

    splits = {
        "truthcat":  np.asarray(ak.to_list(events.truth_category), dtype=str),
        "nmatch":    ak.to_numpy(events.nRecoMatches).astype(int),
        "nmatchele": ak.to_numpy(events.nRecoEleMatches).astype(int),
        "nmatchpho": ak.to_numpy(events.nRecoPhoMatches).astype(int),
    }

    for v, (q, ax) in _VARS.items():
        x = vals[q]
        ok = ~np.isnan(x)
        for s, (_, sax) in _SPLITS.items():
            hists[f"gen_diele_{v}_{s}"].fill(samp=samp, cut=cut, **{sax.name: splits[s][ok], ax.name: x[ok]},
                                             weight=wgt[ok])

    for vx, vy in _VARS_2D:
        (qx, axx), (qy, axy) = _AXES_2D[vx], _AXES_2D[vy]
        x, y = vals[qx], vals[qy]
        ok = ~np.isnan(x) & ~np.isnan(y)
        for s, (_, sax) in _SPLITS.items():
            hists[f"gen_diele_{vx}_vs_{vy}_{s}"].fill(samp=samp, cut=cut,
                                                     **{sax.name: splits[s][ok], axx.name: x[ok], axy.name: y[ok]},
                                                     weight=wgt[ok])

    _fill_leg_hists(events, hists, samp, cut, vals["lxy"])
