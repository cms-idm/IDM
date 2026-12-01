"""
Save LPt vertex values after cut8 for tuning in a notebook.

output["lpt_tuning"][sample] holds Coffea column_accumulators.
Access arrays with .value and reconstruct each vertex field with
ak.unflatten(field.value, n_vertices.value).

Validate column merging on LPC with the chosen executor before a full run.
"""
import awkward as ak
import numpy as np
from coffea import processor

subroutines = []


def make_histograms():
    return {}


def fillHistos(events, h, samp, cut, info, sum_wgt=1):
    if cut != "cut8":
        return

    vtx = events.lptvtx
    counts = np.asarray(ak.to_numpy(ak.num(vtx, axis=1)), dtype=np.int64)
    vertex_fields = {
        "e1_passID": vtx.e1.passID,
        "e2_passID": vtx.e2.passID,
        "e1_miniRelIsoEleCorr": vtx.e1.miniRelIsoEleCorr,
        "e2_miniRelIsoEleCorr": vtx.e2.miniRelIsoEleCorr,
        "reduced_chi2": vtx.reduced_chi2,
        "e1_refit_dxy": vtx.e1.refit_dxy,
        "e2_refit_dxy": vtx.e2.refit_dxy,
        "e1_conversionVeto": vtx.e1.conversionVeto,
        "e2_conversionVeto": vtx.e2.conversionVeto,
        "refit_m": vtx.refit_m,
        "e1_dxy": vtx.e1.dxy,
        "e1_dz": vtx.e1.dz,
        "e2_dxy": vtx.e2.dxy,
        "e2_dz": vtx.e2.dz,
        "vxy": vtx.vxy,
    }
    columns = {"n_vertices": processor.column_accumulator(counts)}

    if info["type"] in ("signal", "bkg"):
        # The processor's cutflow is based on genWgt.
        columns["genWgt"] = processor.column_accumulator(
            np.asarray(ak.to_numpy(events.genWgt))
        )
        # May include scale factors; not necessarily equal to cutflow_cts.
        columns["event_weight"] = processor.column_accumulator(
            np.asarray(ak.to_numpy(events.eventWgt / sum_wgt))
        )

    for name, values in vertex_fields.items():
        flat = ak.flatten(values, axis=1)
        array = ak.to_numpy(flat, allow_missing=False)
        if len(array) != int(counts.sum()):
            raise ValueError(f"{samp}: {name} has an unexpected length")
        columns[name] = processor.column_accumulator(np.asarray(array))

    h.setdefault("lpt_tuning", {})[samp] = columns
