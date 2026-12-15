try:
    from histobins import *
except ModuleNotFoundError:
    from configs.histo_configs.histobins import *
try:
    from analysisTools.analysisSubroutines import TRUTH_CATS
except ModuleNotFoundError:  # analysisTools/ itself on sys.path
    from analysisSubroutines import TRUTH_CATS
from hist import Hist
from hist.axis import StrCategory
import hist
import numpy as np
import awkward as ak

# Appearing-track motivation: the fraction of signal events in each gen-truth category
# (events.truth_category from setEventTruthCats, set in computeExtraVariables for signal),
# vs gen ee dR and per signal point (the samp axis).
#
# The plotted categories are vertexed, resolved, aptrk and merged_photon. Every TRUTH_CATS
# value is filled, and the categories are exclusive (first match wins). So the sum over the
# truthcat axis is all events at that cut, and that sum is the efficiency denominator. Use the
# first cut stage for "all events".
#
# Each hist comes in two versions:
#   aptrkmotiv_<x>      unweighted (raw MC counts, Double storage), for Clopper-Pearson k/n
#   aptrkmotiv_<x>_wgt  weighted by eventWgt/sum_wgt (Weight storage)
#
# Every event is filled, flow bins included: dR = 0 lands in the log axis underflow, and
# dR > 1 lands in the overflow of both axes. So the flow-inclusive sum over dR is the same
# denominator as the per-sample count hist.

truthcat = StrCategory(TRUTH_CATS, name="truthcat", label="Truth category")
dr_lin   = Regular(50, 0, 1,    name="dr", label=r"Gen $\Delta R_{ee}$")
dr_log   = Regular(50, 1e-5, 1, name="dr", label=r"Gen $\Delta R_{ee}$", transform=transform.log)

# hist key -> extra (non-category) axes
_HISTS = {
    "aptrkmotiv_dr":     [dr_lin],
    "aptrkmotiv_dr_log": [dr_log],
    "aptrkmotiv_count":  [],       # per signal point (samp axis)
}

def make_histograms():
    h = {}
    for name, axes in _HISTS.items():
        h[name]          = Hist(samp, cut, truthcat, *axes, storage=hist.storage.Double())
        h[f"{name}_wgt"] = Hist(samp, cut, truthcat, *axes, storage=hist.storage.Weight())
    return h

subroutines = []

def fillHistos(events, hists, samp, cut, info, sum_wgt=1):
    if info['type'] != "signal":
        return
    if "truth_category" not in events.fields:
        print(f"aptrkmotiv: truth_category not set for {samp} (no AllLptElectron/Photon?), skipping")
        return
    if len(events) == 0:
        return

    cats = np.asarray(ak.to_list(events.truth_category), dtype=str)
    dr   = ak.to_numpy(ak.fill_none(events.genEE.dr, np.nan)).astype(float)
    wgt  = ak.to_numpy(events.eventWgt / sum_wgt).astype(float)

    nan_dr = np.isnan(dr).sum()
    if nan_dr > 0:
        # NaN goes to overflow, so these events stay in the denominator, but say so
        print(f"aptrkmotiv: {nan_dr} events in {samp} ({cut}) have no gen ee dR (filled as NaN -> overflow)")

    for name, axes in _HISTS.items():
        vals = {ax.name: dr for ax in axes}
        hists[name].fill(samp=samp, cut=cut, truthcat=cats, **vals)
        hists[f"{name}_wgt"].fill(samp=samp, cut=cut, truthcat=cats, **vals, weight=wgt)
