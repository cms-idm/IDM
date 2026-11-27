import numpy as np
import awkward as ak
from hist import Hist
from hist.axis import StrCategory, Regular
import hist


def make_histograms():
    # Histogram name: (axis name, number of bins, minimum, maximum, label)
    quantities = {
        "lptvtxpt": (
            "pt", 100, 0, 100, "lptvtx pT [GeV]"
        ),
        "lptvtx_chi2": (
            "chi2", 100, 0, 20, "lptvtx reduced chi2"
        ),
        "lptvtx_e1_refit_dxy": (
            "dxy", 100, 0, 1, "Electron 1 |refit dxy| [cm]"
        ),
        "lptvtx_e2_refit_dxy": (
            "dxy", 100, 0, 1, "Electron 2 |refit dxy| [cm]"
        ),
        "lptvtx_mindxy_refit": (
            "mindxy", 100, 0, 0.1, "Minimum electron |refit dxy| [cm]"
        ),
        "lptvtx_refit_mass": (
            "mass", 100, 0, 1, "Refitted vertex mass [GeV]"
        ),
        "lptvtx_e1_conversionVeto": (
            "conversionVeto", 2, -0.5, 1.5, "Electron 1 conversion veto"
        ),
        "lptvtx_e2_conversionVeto": (
            "conversionVeto", 2, -0.5, 1.5, "Electron 2 conversion veto"
        ),
        "lptvtx_e1_miniRelIsoEleCorr": (
            "miniIso", 100, 0, 10, "Electron 1 corrected mini relative isolation"
        ),
        "lptvtx_e2_miniRelIsoEleCorr": (
            "miniIso", 100, 0, 10, "Electron 2 corrected mini relative isolation"
        ),
    }

    histograms = {}
    for name, (axis_name, bins, low, high, label) in quantities.items():
        histograms[name] = Hist(
            StrCategory([], name="samp", growth=True),
            StrCategory([], name="cut", growth=True),
            Regular(bins, low, high, name=axis_name, label=label),
            storage=hist.storage.Weight(),
        )

    return histograms


subroutines = []


def fillHistos(events, h, samp, cut, info, sum_wgt=1):
    if cut != "cut8":
        return

    vtx = events.lptvtx
    lptpt = vtx.pt

    print(f"Sample: {samp}, after {cut}")
    print("Number of events:", ak.num(lptpt, axis=0))
    print("Available lptvtx fields:", vtx.fields)

    mindxy_refit = np.minimum(
        np.abs(vtx.e1.refit_dxy),
        np.abs(vtx.e2.refit_dxy),
    )
    mass_lo_refit = vtx.refit_m

    h["lptvtx_mindxy_refit"].fill(
        samp=samp, cut=cut,
        mindxy=ak.flatten(mindxy_refit, axis=1),
    )
    h["lptvtx_refit_mass"].fill(
        samp=samp, cut=cut,
        mass=ak.flatten(mass_lo_refit, axis=1),
    )
    h["lptvtxpt"].fill(
        samp=samp, cut=cut,
        pt=ak.flatten(lptpt, axis=1),
    )
    h["lptvtx_chi2"].fill(
        samp=samp, cut=cut,
        chi2=ak.flatten(vtx.reduced_chi2, axis=1),
    )
    h["lptvtx_e1_refit_dxy"].fill(
        samp=samp, cut=cut,
        dxy=ak.flatten(np.abs(vtx.e1.refit_dxy), axis=1),
    )
    h["lptvtx_e2_refit_dxy"].fill(
        samp=samp, cut=cut,
        dxy=ak.flatten(np.abs(vtx.e2.refit_dxy), axis=1),
    )
    h["lptvtx_e1_conversionVeto"].fill(
        samp=samp, cut=cut,
        conversionVeto=ak.flatten(vtx.e1.conversionVeto, axis=1),
    )
    h["lptvtx_e2_conversionVeto"].fill(
        samp=samp, cut=cut,
        conversionVeto=ak.flatten(vtx.e2.conversionVeto, axis=1),
    )
    h["lptvtx_e1_miniRelIsoEleCorr"].fill(
        samp=samp, cut=cut,
        miniIso=ak.flatten(vtx.e1.miniRelIsoEleCorr, axis=1),
    )
    h["lptvtx_e2_miniRelIsoEleCorr"].fill(
        samp=samp, cut=cut,
        miniIso=ak.flatten(vtx.e2.miniRelIsoEleCorr, axis=1),
    )