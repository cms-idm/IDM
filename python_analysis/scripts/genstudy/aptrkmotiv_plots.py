# Appearing-track motivation: how signal events split into gen-truth categories (events.truth_category,
# setEventTruthCats), from the aptrkmotiv hists (configs/histo_configs/aptrkmotiv.py).
#
# Efficiency of a category = N(events in category) / N(all events), both at the same cut stage.
# Every plot is made once per stage in CUTS. The hists are filled after each cut, so the earliest
# stage (cut1, MET filters) is the closest to "all events". Every truth category is filled, so the
# denominator is the sum over the truthcat axis. All efficiencies use the unweighted hists (raw MC
# counts) and Clopper-Pearson 68.3% errors. The y axis starts at 0 and its top floats.
#
# 1. Efficiency vs gen ee dR, one series per category (CATS), linear and log dR. Raw counts summed
#    over the signal points of a group: all signal, and each c-tau separately. Points with more MC
#    events weigh more in the sum.
# 2. Efficiency per signal point vs m1, one series per delta, one plot per category and c-tau.
#    Points of a series are joined by lines (deviates from PLOTTING.md 4c, on request), and series
#    are offset slightly in x (DELTA_XOFFSET) so the error bars don't overlap.
# Combined versions (file names contain 'combined'), with categories summed per COMBINED:
# 1c. Efficiency vs gen ee dR for resolved + vertexed and for aptrk, groups as in 1.
# 2c. Efficiency per signal point vs m1, one plot per c-tau: colour = delta, linestyle = combined
#     category (resolved + vertexed solid, aptrk dashed).
import numpy as np
from scipy.stats import beta
import matplotlib.pyplot as plt
import hist

import sys
import os

# Make the script runnable from any cwd by anchoring paths to the repo root.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import coffea.util as util
import analysisTools.utils as utils
import analysisTools.plotTools as ptools

ptools.set_plot_style()

# ---- CONFIG ----
outdir    = os.path.join(REPO_ROOT, 'workarea')
vers      = 'Nov2026'
selection = 'anabrv'
hists_tag = 'aptrkmotiv'
# cut stages to plot (numerator and denominator at the same stage) -> title text
CUTS = {
    'cut1': r'All Events',   # earliest filled stage: closest to all events
    'cut2': r'Passing $p_T^{\mathrm{miss}} > 200$ GeV',
}
year      = 2024
plotdir   = os.path.join(REPO_ROOT, 'plots', 'aptrkmotiv')
saved_signal_hists = f"{outdir}/hists_sig{vers}_{selection}-sel_{hists_tag}.coffea"

# categories plotted (the denominator still includes every truth category)
CATS = ['vertexed', 'resolved', 'aptrk', 'merged_photon']

_CAT_LABELS = {
    'vertexed':      'Vertexed',
    'resolved':      'Resolved',
    'aptrk':         'Appearing track',
    'merged_photon': r'Merged ($\gamma$)',
}

# combined categories: (truth categories summed, legend label, linestyle in the vs-m1 plots)
COMBINED = [
    (['resolved', 'vertexed'], 'Resolved + vertexed', '-'),
    (['aptrk'],                'Appearing track',     '--'),
]

# dR hists: hist key suffix -> file tag
DR_VARS = {'dr': 'dr', 'dr_log': 'dr-log'}

# multiplicative x offsets per delta series in the vs-m1 plots (log x), in series order
DELTA_XOFFSET = [0.96, 1.0, 1.04]


def _clopper_pearson(k, n, cl=0.683):
    """Central Clopper-Pearson interval (lo, hi) for k passing out of n. NaN where n = 0.
    (Local, as in gencats_plots.py: plotTools has no clopper_pearson yet.)"""
    k, n = np.asarray(k, float), np.asarray(n, float)
    a = (1 - cl) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.)
        hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.)
    bad = n <= 0
    return np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def _eff_points(ax, x, k, n, color, label, xerr=None, fmt='o', **kw):
    """Efficiency points with Clopper-Pearson errors; bins with n = 0 are not drawn.
    fmt='o-' joins the points with lines; extra kwargs (e.g. linestyle) go to errorbar.
    Returns False if nothing was drawn."""
    k, n, x = np.asarray(k, float), np.asarray(n, float), np.asarray(x, float)
    ok = n > 0
    if not ok.any():
        return False
    eff = np.divide(k, n, out=np.zeros_like(k), where=ok)
    lo, hi = _clopper_pearson(k, n)
    xe = None if xerr is None else (np.asarray(xerr[0])[ok], np.asarray(xerr[1])[ok])
    ax.errorbar(x[ok], eff[ok], yerr=(eff[ok] - lo[ok], hi[ok] - eff[ok]), xerr=xe,
                fmt=fmt, markersize=6, capsize=0, lw=2, color=color, label=label, **kw)
    return True


def _finish(fig, ax, xlabel, ylabel, title, outpath, logx=False, legend_kw=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logx:
        ax.set_xscale('log')
    ax.set_ylim(bottom=0)   # top floats; place_legend raises it only if the legend covers data
    plt.tight_layout()
    ptools.place_legend(ax, **(legend_kw or {}))
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    print(f"Saved: {outpath}")
    plt.close(fig)


def _groups():
    """[(tag, title text, sample names)]: all signal, then one group per c-tau."""
    names = list(s_pts['name'])
    groups = [('allsig', 'all signal', names)]
    for ct in sorted(set(s_pts['ctau'])):
        samps = list(s_pts['name'][np.isclose(s_pts['ctau'], ct)])
        groups.append((f"ctau-{ct:g}", rf"c$\tau$ = {ct:g} mm", samps))
    return groups


def _pooled(hname, samps, cut):
    """Hist at `cut` summed over the samples `samps` (raw MC counts), or None if none present."""
    h = s_hists[hname][{'cut': cut}]
    present = set(h.axes['samp'])
    samps = [s for s in samps if s in present]
    if not samps:
        return None
    out = h[{'samp': samps[0]}]
    for s in samps[1:]:
        out = out + h[{'samp': s}]
    return out


# ---- 1. efficiency vs gen ee dR ----
def plot_eff_vs_dr(var, gtag, gtitle, samps, cut, series=None, ftag='truthcat'):
    """series: [(truth categories summed, legend label)]; default one series per CATS entry.
    ftag: file-name tag ('truthcat', or 'combined' for the COMBINED series)."""
    if series is None:
        series = [([c], _CAT_LABELS.get(c, c)) for c in CATS]
    hname = f'{hists_tag}_{var}'
    h = _pooled(hname, samps, cut)
    if h is None:
        print(f"No samples of group {gtag} in {hname}; no plot")
        return
    n_all = h.values().sum(axis=0)              # per dR bin, all categories
    if n_all.sum() == 0:
        print(f"Empty {hname} for group {gtag}, {cut}; no plot")
        return
    dr_ax = h.axes['dr']
    edges = np.asarray(dr_ax.edges)
    centers = dr_ax.centers
    xerr = (centers - edges[:-1], edges[1:] - centers)
    # share of events outside the plotted dR range (flow bins), for the legend
    tot_flow = h.values(flow=True).sum()
    out_frac = 1 - n_all.sum() / tot_flow

    colors = ptools.cms_colors(len(series))
    fig, ax = ptools.new_fig(year)
    for i, (cats, label) in enumerate(series):
        k = sum(h[{'truthcat': hist.loc(c)}].values() for c in cats)
        _eff_points(ax, centers, k, n_all, colors[i], label, xerr=xerr)
    ax.plot([], [], linestyle='none', label=rf"{100 * out_frac:.1f}% of events outside $\Delta R$ range")
    title = f"Gen $e^+e^-$: Truth category efficiency\n({gtitle}, {CUTS[cut]})"
    outpath = os.path.join(plotdir, 'vs_dr', gtag,
                           f"hist_{hists_tag}_{ftag}-eff-vs-{DR_VARS[var]}_{cut}_{gtag}.png")
    _finish(fig, ax, dr_ax.label, 'Efficiency', title, outpath,
            logx=dr_ax.transform is not None, legend_kw={'fontsize': 20})


# ---- 2. efficiency per signal point vs m1 ----
def plot_eff_vs_m1(cat, ctau, cut):
    h = s_hists[f'{hists_tag}_count'][{'cut': cut}]
    present = set(h.axes['samp'])
    pts = s_pts[np.isclose(s_pts['ctau'], ctau)]
    m1s = sorted(set(np.round(pts['m1'], 6)))
    deltas = sorted(set(np.round(pts['delta'], 6)))
    colors = ptools.cms_colors(len(deltas))
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, delta in enumerate(deltas):
        x, k, n = [], [], []
        for m1 in m1s:
            samp = ptools.samp_name(s_pts, m1, delta, ctau)
            if samp is None or samp not in present:
                continue
            hs = h[{'samp': samp}]
            x.append(m1)
            k.append(float(hs[hist.loc(cat)]))
            n.append(hs.values().sum())
        if not x:
            print(f"No samples for delta={delta}, ctau={ctau}; series skipped")
            continue
        xoff = DELTA_XOFFSET[i] if len(deltas) == len(DELTA_XOFFSET) else 1.0
        drawn |= _eff_points(ax, np.asarray(x) * xoff, k, n, colors[i],
                             rf"$\delta$={ptools.fmt_delta(delta)}", fmt='o-')
    if not drawn:
        print(f"No entries for {cat}, ctau={ctau:g}, {cut}; no plot")
        plt.close(fig)
        return
    title = (f"Gen $e^+e^-$: {_CAT_LABELS.get(cat, cat)} efficiency\n"
             f"(c$\\tau$ = {ctau:g} mm, {CUTS[cut]})")
    outpath = os.path.join(plotdir, 'vs_m1', cat,
                           f"hist_{hists_tag}_{cat.replace('_', '-')}-eff-vs-m1_{cut}_ctau-{ctau:g}.png")
    _finish(fig, ax, r'$m_1$ (GeV)', 'Efficiency', title, outpath, logx=True,
            legend_kw={'fontsize': 20})


# ---- 2c. combined categories per signal point vs m1 ----
def plot_eff_vs_m1_combined(ctau, cut):
    h = s_hists[f'{hists_tag}_count'][{'cut': cut}]
    present = set(h.axes['samp'])
    pts = s_pts[np.isclose(s_pts['ctau'], ctau)]
    m1s = sorted(set(np.round(pts['m1'], 6)))
    deltas = sorted(set(np.round(pts['delta'], 6)))
    colors = ptools.cms_colors(len(deltas))
    fig, ax = ptools.new_fig(year)
    drawn = False
    for cats, clabel, ls in COMBINED:
        for i, delta in enumerate(deltas):
            x, k, n = [], [], []
            for m1 in m1s:
                samp = ptools.samp_name(s_pts, m1, delta, ctau)
                if samp is None or samp not in present:
                    continue
                hs = h[{'samp': samp}]
                x.append(m1)
                k.append(sum(float(hs[hist.loc(c)]) for c in cats))
                n.append(hs.values().sum())
            if not x:
                continue
            xoff = DELTA_XOFFSET[i] if len(deltas) == len(DELTA_XOFFSET) else 1.0
            drawn |= _eff_points(ax, np.asarray(x) * xoff, k, n, colors[i],
                                 rf"{clabel}, $\delta$={ptools.fmt_delta(delta)}",
                                 fmt='o', linestyle=ls)
    if not drawn:
        print(f"No entries for combined categories, ctau={ctau:g}, {cut}; no plot")
        plt.close(fig)
        return
    title = (f"Gen $e^+e^-$: Truth category efficiency\n"
             f"(c$\\tau$ = {ctau:g} mm, {CUTS[cut]})")
    outpath = os.path.join(plotdir, 'vs_m1', 'combined',
                           f"hist_{hists_tag}_combined-eff-vs-m1_{cut}_ctau-{ctau:g}.png")
    _finish(fig, ax, r'$m_1$ (GeV)', 'Efficiency', title, outpath, logx=True,
            legend_kw={'fontsize': 18, 'ncol': 2})


s_hists = util.load(saved_signal_hists)[0]
s_pts = utils.get_signal_point_dict(s_hists)

if __name__ == '__main__':
    for cut in CUTS:
        if cut not in s_hists[f'{hists_tag}_count'].axes['cut']:
            print(f"Cut stage {cut} not in {saved_signal_hists}; skipping")
            continue
        for var in DR_VARS:
            for gtag, gtitle, samps in _groups():
                plot_eff_vs_dr(var, gtag, gtitle, samps, cut)
                plot_eff_vs_dr(var, gtag, gtitle, samps, cut, ftag='combined',
                               series=[(cats, label) for cats, label, _ in COMBINED])
        for ctau in sorted(set(s_pts['ctau'])):
            for cat in CATS:
                plot_eff_vs_m1(cat, ctau, cut)
            plot_eff_vs_m1_combined(ctau, cut)
