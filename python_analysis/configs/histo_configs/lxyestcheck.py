try:
    from histobins import *
except ModuleNotFoundError:
    from configs.histo_configs.histobins import *
try:
    from gencats import ee_dr_log_coarse
except ModuleNotFoundError:
    from configs.histo_configs.gencats import ee_dr_log_coarse
try:
    from analysisTools.analysisSubroutines import deltaPhi, truthMatch
except ModuleNotFoundError:  # analysisTools/ itself on sys.path
    from analysisSubroutines import deltaPhi, truthMatch
from hist import Hist
from hist.axis import StrCategory
import hist
import numpy as np
import awkward as ak

# Check of the reco transverse-decay-length estimate
#     lxyest = |dxy| / sin(|dphi(e, PFMET)|)
# for the one reco electron of the gencats.py 'single' and 'merged' truth categories
# (events.truth_category, set by setEventTruthCats in computeExtraVariables).
#
# The reco electron is rebuilt with the setEventTruthCats definitions:
#   single -- the AllLptElectron that is a good match (truthMatch, pT within 100%, same
#             charge) to one gen, while the other gen is matched to no other
#             AllLptElectron and no Photon. If several qualify, the lowest dR wins.
#   merged -- the AllLptElectron matched to both gens, the best (or tied-best) match
#             for each over all AllLptElectrons and Photons, with pT within 100% of the
#             leading gen pT or of the gen pT sum. If several qualify (ties), the lowest
#             dR(GenEle) + dR(GenPos) wins.
# Only truth_category == 'merged' counts (not 'merged_photon').
#
# Hists (all reco level, weighted, by category, sliced by the gencats coarse gen ee dR axis):
#   reco_ele_dxy[_log]       |dxy| of the electron
#   reco_ele_metdphi[_log]   |dphi(electron, PFMET)|
#   reco_ele_lxyest[_log]    |dxy| / sin(|dphi(electron, PFMET)|)
# plus, by category only (no dR slicing):
#   gen_lxy_vs_reco_lxyest   gen ee Lxy (from the chi2 production vertex, as in gencats.py)
#                            vs reco lxyest

CATS = ['single', 'merged']

_LOG = hist.axis.transform.log

truthcat = StrCategory(CATS, name="truthcat", label="Truth category")

dxy_lin     = Regular(50, 0, 20,         name="dxy",    label="Electron $|d_{xy}|$ (cm)")
dxy_log     = Regular(70, 1e-5, 100,     name="dxy",    label="Electron $|d_{xy}|$ (cm)", transform=_LOG)
dphi_lin    = Regular(64, 0, np.pi,      name="dphi",   label=r"$|\Delta\phi(e, p_T^{miss})|$")
dphi_log    = Regular(60, 1e-4, np.pi,   name="dphi",   label=r"$|\Delta\phi(e, p_T^{miss})|$", transform=_LOG)
lxyest_lin  = Regular(50, 0, 50,         name="lxyest", label=r"$L_{xy}^{est} = |d_{xy}|/\sin|\Delta\phi(e, p_T^{miss})|$ (cm)")
lxyest_log  = Regular(70, 1e-4, 1e3,     name="lxyest", label=r"$L_{xy}^{est} = |d_{xy}|/\sin|\Delta\phi(e, p_T^{miss})|$ (cm)", transform=_LOG)
# 2D axes (gen_lxy_log x lxyest_log) match mergedeles.py's mele_gen_lxy_vs_lxyEst binning
gen_lxy_log = Regular(60, 1e-4, 1e2,     name="genlxy", label="Gen $L_{xy}$ (cm)", transform=_LOG)

# 1D hist key -> (quantity filled, axis)
_VARS = {
    "reco_ele_dxy":         ("dxy",    dxy_lin),
    "reco_ele_dxy_log":     ("dxy",    dxy_log),
    "reco_ele_metdphi":     ("dphi",   dphi_lin),
    "reco_ele_metdphi_log": ("dphi",   dphi_log),
    "reco_ele_lxyest":      ("lxyest", lxyest_lin),
    "reco_ele_lxyest_log":  ("lxyest", lxyest_log),
}

def make_histograms():
    W = hist.storage.Weight
    h = {k: Hist(samp, cut, truthcat, ee_dr_log_coarse, ax, storage=W()) for k, (_, ax) in _VARS.items()}
    h["gen_lxy_vs_reco_lxyest"] = Hist(samp, cut, truthcat, gen_lxy_log, lxyest_log, storage=W())
    return h


def _pt_ok(obj_pt, gen_pt):
    return np.abs(obj_pt - gen_pt) / gen_pt < 1.0


def _best(mask, score):
    # per-event lowest score among matched objects (inf if none)
    return ak.fill_none(ak.min(ak.where(mask, score, np.inf), axis=1), np.inf)


def _pick(objs, cand, score):
    """Per event: the candidate with the lowest score (None if no candidate)."""
    s = ak.where(cand, score, np.inf)
    idx = ak.argmin(s, axis=1, keepdims=True)
    has = ak.fill_none(ak.any(cand, axis=1), False)
    return ak.mask(ak.firsts(objs[idx]), has)


def _cat_electrons(events):
    """(single electron, merged electron) per event, per the setEventTruthCats definitions."""
    ge, gp = events.GenEle, events.GenPos
    eles, phos = events.AllLptElectron, events.Photon

    mE_ge, sE_ge = truthMatch(eles, ge)
    mE_gp, sE_gp = truthMatch(eles, gp)
    mP_ge, sP_ge = truthMatch(phos, ge)
    mP_gp, sP_gp = truthMatch(phos, gp)
    n = lambda m: ak.sum(m, axis=1)

    # single
    ele_ge = mE_ge & _pt_ok(eles.pt, ge.pt) & (eles.charge == -1)
    ele_gp = mE_gp & _pt_ok(eles.pt, gp.pt) & (eles.charge == +1)
    single_ge = ele_ge & (n(mE_gp) - mE_gp == 0) & (n(mP_gp) == 0)
    single_gp = ele_gp & (n(mE_ge) - mE_ge == 0) & (n(mP_ge) == 0)
    single_score = ak.where(single_ge, sE_ge, sE_gp)
    single_ele = _pick(eles, single_ge | single_gp, single_score)

    # merged
    best_ge = np.minimum(_best(mE_ge, sE_ge), _best(mP_ge, sP_ge))
    best_gp = np.minimum(_best(mE_gp, sE_gp), _best(mP_gp, sP_gp))
    gen_sum_pt  = ge.pt + gp.pt
    gen_lead_pt = np.maximum(ge.pt, gp.pt)
    merged_cand = (mE_ge & mE_gp
                   & (sE_ge <= best_ge) & (sE_gp <= best_gp)
                   & (_pt_ok(eles.pt, gen_lead_pt) | _pt_ok(eles.pt, gen_sum_pt)))
    merged_ele = _pick(eles, merged_cand, sE_ge + sE_gp)

    return single_ele, merged_ele

subroutines = []

def fillHistos(events, hists, samp, cut, info, sum_wgt=1):
    if info['type'] != "signal":
        return
    if 'truth_category' not in events.fields:
        print(f"lxyestcheck: truth_category not set for {samp} (no AllLptElectron/Photon?), skipping")
        return

    f = lambda x: ak.to_numpy(ak.fill_none(x, np.nan)).astype(float)
    wgt = ak.to_numpy(events.eventWgt/sum_wgt)
    truthcats = np.asarray(ak.to_list(events.truth_category), dtype=str)
    ee = events.genEE

    # gen ee dR (slicing) and Lxy from the chi2 production vertex, as in gencats.py
    gen_dr = f(ee.dr)
    chi2 = ak.firsts(events.GenPart[np.abs(events.GenPart.ID) == 1000023])
    gen_lxy = f(np.sqrt((ee.vx - chi2.vx)**2 + (ee.vy - chi2.vy)**2))

    single_ele, merged_ele = _cat_electrons(events)
    met_phi = events.PFMET.phi

    for c, ele in (('single', single_ele), ('merged', merged_ele)):
        dxy  = f(np.abs(ele.dxy))
        dphi = f(np.abs(deltaPhi(ele.phi, met_phi)))
        with np.errstate(divide='ignore', invalid='ignore'):
            lxyest = dxy / np.sin(dphi)   # sin(dphi) = 0 -> inf -> overflow bin
        vals = {"dxy": dxy, "dphi": dphi, "lxyest": lxyest}

        sel = (truthcats == c) & ~np.isnan(dxy) & ~np.isnan(dphi)
        ok = sel & ~np.isnan(gen_dr)
        for k, (q, ax) in _VARS.items():
            hists[k].fill(samp=samp, cut=cut, truthcat=c, dr=gen_dr[ok],
                          **{ax.name: vals[q][ok]}, weight=wgt[ok])

        ok = sel & ~np.isnan(gen_lxy)
        hists["gen_lxy_vs_reco_lxyest"].fill(samp=samp, cut=cut, truthcat=c, genlxy=gen_lxy[ok],
                                             lxyest=lxyest[ok], weight=wgt[ok])
