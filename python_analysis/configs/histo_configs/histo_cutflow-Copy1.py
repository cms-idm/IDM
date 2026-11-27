import awkward as ak
from hist import Hist
from hist.axis import StrCategory, Regular
import hist


def make_histograms():
    histograms = {
        "lptvtxpt": Hist(
            StrCategory([], name="samp", growth=True),
            StrCategory([], name="cut", growth=True),
            Regular(100, 0, 100, name="pt", label="lptvtx pT [GeV]"),
            storage=hist.storage.Weight(),
        )
    }

    return histograms


subroutines = []


def fillHistos(events, h, samp, cut, info, sum_wgt=1):
    if info["type"] == "signal" and cut == "cut8":
        # One list of pT values per event.
        lptvtxpt = events.lptvtx.pt

        print("Sample:", samp, "Cut:", cut)
        print("First five events:", ak.to_list(lptvtxpt[:5]))

        # Turn the lists into one list of vertex candidates.
        flat_pt = ak.flatten(lptvtxpt, axis=1)

        h["lptvtxpt"].fill(
            samp=samp,
            cut=cut,
            pt=flat_pt,
        )