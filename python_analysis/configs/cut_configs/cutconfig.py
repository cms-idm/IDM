import numpy as np
import awkward as ak
import json
import os
try:
    from analysisTools.analysisSubroutines import getBtagWPs, hasGoodVertex, getBDTscore_kfold, hasGoodLptVertex
except ModuleNotFoundError:  # run with ../analysisTools/ on sys.path (e.g. trainBDT/skimmerTools)
    from analysisSubroutines import getBtagWPs, hasGoodVertex, getBDTscore_kfold, hasGoodLptVertex


def cut1(events,info):
    name = "cut1"
    desc = "Pass MET Filters"
    plots = False
    cut = events.METFiltersFailBits == 0
    return events[cut], name, desc, plots

def cut2(events,info):
    name = "cut2"
    desc = r"$\vec{p}_T^{miss}$ Trigger (120 GeV)"
    plots = True

    if info["year"] == 2016:
        cut = (events.trigFired16 & (1<<9)) == (1<<9)
    if info["year"] == 2017:
        cut = (events.trigFired17 & (1<<9)) == (1<<9)
    if info["year"] in (2018, 2022):
        if "trigFired18" in events.fields:
            cut = (events.trigFired18 & (1<<13)) == (1<<13)
        else:
            # newer ntuples (NtupleContainerV2) don't fill trigFired18,
            # so fall back to the named HLT branch (bit 13 of trigFired18
            # corresponds to HLT_PFMET120_PFMHT120_IDTight)
            cut = events.trig.HLT_PFMET120_PFMHT120_IDTight
    if info["year"] == 2024:
        #for f in events.trig.fields:
        #    if 'HLT' in f and 'PFMET' in f:
        #        print(f)
        #cut = (events.trig.HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60)
        if 'HLT_PFMETNoMu120_PFMHTNoMu120_IDTight' not in events.trig.fields:
            for f in events.trig.fields:
                if 'HLT_PFMET' in f:
                    print(f)
            
        if 'HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60' in events.trig.fields and 'HLT_PFMETNoMu120_PFMHTNoMu120_IDTight' in events.trig.fields:
            cut = (events.trig.HLT_PFMETNoMu120_PFMHTNoMu120_IDTight |
                   events.trig.HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60)
        elif 'HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60' in events.trig.fields:
            cut = events.trig.HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60
        elif 'HLT_PFMETNoMu120_PFMHTNoMu120_IDTight' in events.trig.fields:
            cut = events.trig.HLT_PFMETNoMu120_PFMHTNoMu120_IDTight
        
    return events[cut], name, desc, plots

def cut3(events,info):
    name = "cut3"
    desc = r"$\vec{p}_T^{miss}$ > 200 GeV"
    plots = True
    cut = events.PFMET.pt > 200
    return events[cut], name, desc, plots

def cut4(events,info):
    name = "cut4"
    desc = "nJets > 0 (pT > 30 GeV)"
    plots = True
    nJets = ak.count(events.PFJet.pt,axis=1)
    cut = (nJets > 0) 
    return events[cut], name, desc, plots

def cut5(events,info):
    # UL b-tag threshold recommendations from here: https://twiki.cern.ch/twiki/bin/viewauth/CMS/BtagRecommendation
    # using the medium WP, as in Andre's version of iDM
    name = "cut5"
    desc = "No b-tagged jets"
    plots = True
    bTag = events.PFJet.bTag

    # DeepFlavour working points for UL samples
    loose,med,tight = getBtagWPs(info["year"]) 
    wp = med # MEDIUM BTAG WP
    
    pass_bTag = bTag > wp
    n_bTag_Jets = ak.count(events.PFJet[pass_bTag].pt,axis=1)
    cut = n_bTag_Jets == 0
    return events[cut], name, desc, plots

def cut6(events, info):
    name = 'cut6'
    desc = r'J1 $p_T > 80$ GeV, $|\eta| < 2.4$'
    plots = True
    jets = events.PFJet
    sortJetsByPt = ak.argsort(jets.pt, ascending=False)
    j1 = jets[sortJetsByPt][:, 0]
    cut = (j1.pt > 80.) & (np.abs(j1.eta) < 2.4)
    return events[cut], name, desc, plots

def cut7(events, info):
    name = 'cut7'
    desc = r'$|\Delta \phi(\vec{p}_T^{miss},$ J1$)| > 1.5$'
    plots = True
    jets = events.PFJet
    sortJetsByPt = ak.argsort(jets.pt, ascending=False)
    j1 = jets[sortJetsByPt][:, 0]
    cut = np.abs(j1.METdPhi) > 1.5
    return events[cut], name, desc, plots

def cut8(events, info):
    name = 'cut8'
    desc = r'min$_{j \in \mathrm{jets}} |\Delta \phi(\vec{p}_T^{miss}, j)| > 0.75$'
    plots = True
    jets = events.PFJet
    cut = ak.min(abs(jets.METdPhi), axis=1) > 0.75
    return events[cut], name, desc, plots

def _lpt_vertex_stage(events, stage, name, desc):
    """
    Require at least one LPt vertex that passes all requirements
    up to and including the requested stage.
    """
    vtx = events.lptvtx

    requirements = [
        # Stage 1: electron ID
        vtx.e1.passID & vtx.e2.passID,

        # Stage 2: electron isolation
        np.maximum(
            vtx.e1.miniRelIsoEleCorr,
            vtx.e2.miniRelIsoEleCorr,
        ) < 0.9,

        # Stage 3: vertex quality
        vtx.reduced_chi2 < 30,

        # Stage 4: refitted transverse impact parameter
        np.minimum(
            np.abs(vtx.e1.refit_dxy),
            np.abs(vtx.e2.refit_dxy),
        ) > 0.001,

        # Stage 5: conversion veto
        vtx.e1.conversionVeto & vtx.e2.conversionVeto,

        # Stage 6: refitted vertex mass
        vtx.refit_m > 0.1,

        # Stage 7: dxy / dz
        np.minimum(
            np.log10(np.abs(vtx.e1.dxy / vtx.e1.dz)),
            np.log10(np.abs(vtx.e2.dxy / vtx.e2.dz)),
        ) > -2,
    ]

    # Combine the requirements for each individual vertex.
    is_good = requirements[0]
    for requirement in requirements[1:stage]:
        is_good = is_good & requirement

    events["lptvtx", "isGood"] = is_good
    events["good_lptvtx"] = events.lptvtx[is_good]
    events["nGoodLptVtx"] = ak.count(events.good_lptvtx.vxy, axis=1)

    # Keep events with at least one vertex passing this stage.
    events = events[events.nGoodLptVtx > 0]

    # Match the existing selection: choose the good vertex with
    # the lowest reduced chi-squared.
    best_index = ak.argmin(
        events.good_lptvtx.reduced_chi2,
        axis=1,
        keepdims=True,
    )
    events["sel_lptvtx"] = ak.flatten(events.good_lptvtx[best_index])

    return events, name, desc, True


def cut9(events, info):
    return _lpt_vertex_stage(
        events, 1, "cut9", "LPt vertex: electron ID"
    )


def cut10(events, info):
    return _lpt_vertex_stage(
        events, 2, "cut10", "LPt vertex: + isolation"
    )


def cut11(events, info):
    return _lpt_vertex_stage(
        events, 3, "cut11", "LPt vertex: + reduced chi2 < 15"
    )


def cut12(events, info):
    return _lpt_vertex_stage(
        events, 4, "cut12", "LPt vertex: + refitted |dxy| > 0.001"
    )


def cut13(events, info):
    return _lpt_vertex_stage(
        events, 5, "cut13", "LPt vertex: + conversion veto"
    )


def cut14(events, info):
    return _lpt_vertex_stage(
        events, 6, "cut14", "LPt vertex: + refitted mass > 0.1"
    )


def cut15(events, info):
    return _lpt_vertex_stage(
        events, 7, "cut15", "LPt vertex: + log10|dxy/dz| > -2"
    )