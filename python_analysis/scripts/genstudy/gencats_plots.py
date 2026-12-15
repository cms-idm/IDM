# Gen ee kinematics split by truth category / number of matched reco objects, from the gencats hists
# (configs/histo_configs/gencats.py): gen_diele_<var>_<split>, with
#   var   in pt, dr_log, lxy_log, pt_asym, met_dphi_log (|dphi(gen ee, gen ptmiss)|)
#   split in truthcat   (setEventTruthCats category)
#            nmatch     (N matched AllLptElectrons + Photons, combined)
# and the 2D hists gen_diele_pt_asym_vs_<y>_<split> (y on a coarse axis).
#
# Hists are filled with eventWgt/sum_wgt (xsec x filter_eff x lumi x genWgt / sum genWgt), i.e. yields.
#
# 1. Scans: per variable, split and category, one plot per signal-point scan; colour = signal point,
#    each point unit-area (shape of that category for that point; legend gives the category fraction).
#    For truthcat only the main categories (SCAN_TRUTHCATS) are scanned.
# 2. All signal: per variable and split, one plot with all categories; colour = category. Each sample is
#    first normalized to unit total (all categories, incl. under/overflow) and the samples are averaged,
#    so every signal point counts equally. Category contents are shown as a fraction of all events
#    (shows the composition), log y. Second version (_allsig_norm): each category unit area, linear y
#    (compares the category shapes).
# 3. All signal slices: per 2D hist (truthcat split only), one pt-asym plot per bin of the coarse y axis,
#    for all categories summed and per combined truth category (_ALLSIG_MERGE). Samples combined as in 2.,
#    then each slice is unit area; the legend gives the slice's share of the category.
#
# Single-e study, from the per-leg hists (gen_leg_eff, gen_leg_role, gen_ee_legcells). These are
# filled with raw MC counts and pooled (summed) over the signal points of a group: all signal, and each
# c-tau separately (LEG_GROUPS). Pooling is not the equal weighting of 2.; it lets efficiencies get
# Clopper-Pearson errors. A leg passes if it has a good AllLptElectron match (setEventTruthCats
# definition). Outputs under plots/gencats/single_e/<group>/.
# 4. Per-leg efficiency vs gen pT (series = Lxy bin, |eta| < 2.5), vs gen |eta|, vs Lxy (|eta| < 2.5).
#    Only legs with Lxy inside the Lxy axis range (< 100 cm) are used; the share beyond is in the legend.
# 5. Leg spectra: gen pT and |eta| of the lost and kept leg in 'single' events, and of the legs of
#    events with both legs passing; plus lost-leg pT per signal-point scan.
# 6. Factorization closure, events with Lxy < CLOSURE_LXY_MAX only: per-leg efficiency
#    eps(pT, |eta|, Lxy) per cell, measured from all legs of the group; predicted
#    N(exactly one leg passes) = sum over cells of N (eps_s (1 - eps_h) + eps_h (1 - eps_s)) and
#    N(both) = sum N eps_s eps_h. Plotted as observed / predicted in bins of soft-leg pT, hard-leg pT
#    and Lxy; ratio 1 = the one-leg rate is explained by independent per-leg efficiency.
# 7. Lost-leg breakdown: in events with exactly one passing leg, the fraction of lost legs that are
#    out of acceptance, below 1 GeV, displaced (Lxy > 10 cm), in the 1-3 GeV turn-on, or on the
#    plateau (pT > 3 GeV, prompt-ish, in acceptance); per signal-point scan and per c-tau group.
import numpy as np
from scipy.stats import beta
import matplotlib.pyplot as plt
import mplhep as hep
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
hists_tag = 'gencats'
cut       = 'cut3'
sel_label = 'prevtx'
year      = 2024
plotdir   = os.path.join(REPO_ROOT, 'plots', 'gencats')
saved_signal_hists = f"{outdir}/hists_sig{vers}_{selection}-sel_{hists_tag}.coffea"

# Signal-point scans: (m1s, deltas, ctaus, file tag)
SCANS = [
    ([0.5, 1, 2, 5],     [0.1],             [10],          'm1-narrow_delta-0p1_ctau-10'),
    ([0.5, 5, 50],       [0.1],             [10],          'm1-wide_delta-0p1_ctau-10'),
    ([0.5],              [0.05, 0.1, 0.2],  [10],          'delta-low_m1-0p5_ctau-10'),
    ([0.5],              [0.1],             [1, 10, 100],  'ctau-low_m1-0p5_delta-0p1'),
    ([5],                [0.05, 0.1, 0.2],  [10],          'delta-high_m1-5_ctau-10'),
    ([5],                [0.1],             [1, 10, 100],  'ctau-high_m1-5_delta-0p1'),
]

VARS   = ['pt', 'dr_log', 'lxy_log', 'pt_asym', 'met_dphi_log']
SPLITS = ['truthcat', 'nmatch']
# 2D (x, y) hists, all-signal plots only
VARS_2D = [
    ('pt_asym', 'dr_log_coarse'),
    ('pt_asym', 'pt_coarse'),
    ('pt_asym', 'lxy_log_coarse'),
    ('pt_asym', 'met_dphi_log_coarse'),
]
# truth categories that get signal-point scan plots (all categories still appear in the all-signal plots)
SCAN_TRUTHCATS = ['vertexed', 'resolved', 'merged', 'merged_photon', 'single']

_VAR_TITLES = {
    'pt':      r'$p_T$',
    'dr_log':  r'$\Delta R$',
    'lxy_log': r'$L_{xy}$',
    'pt_asym': r'$p_T$ Asymmetry',
    'met_dphi_log': r'$|\Delta\phi(ee, p_T^{miss})|$',
    'pt_coarse':           r'$p_T$',
    'dr_log_coarse':       r'$\Delta R$',
    'lxy_log_coarse':      r'$L_{xy}$',
    'met_dphi_log_coarse': r'$|\Delta\phi(ee, p_T^{miss})|$',
}

# units of the slicing (coarse y) variables, for slice titles
_SLICE_UNITS = {
    'pt_coarse':      'GeV',
    'lxy_log_coarse': 'cm',
}

_SPLIT_TITLES = {
    'truthcat': 'by truth category',
    'nmatch':   'by N matched electrons + photons',
}

_TRUTHCAT_LABELS = {
    'vertexed':      'Vertexed',
    'resolved':      'Resolved',
    'merged':        'Merged',
    'merged_photon': r'Merged ($\gamma$)',
    'ele_photon':    r'$e$ + $\gamma$',
    'two_photon':    r'$\gamma$ + $\gamma$',
    'single':        r'Single $e$',
    'single_photon': r'Single $\gamma$',
    'zero':          'Zero',
    'other':         'Other',
    # combined categories (all-signal plots only, see _ALLSIG_MERGE)
    'single_merged_photon': 'Single/merged photon',
    'others':               'Others',
}

# truth categories combined in the all-signal plots: {category: combined category}
_ALLSIG_MERGE = {
    'vertexed':      'resolved',
    'merged_photon':'single_merged_photon',
    'single_photon': 'single_merged_photon',
    'ele_photon':    'others',
    'two_photon':    'others',
    'other':         'others',
}

def _cat_label(split, cat):
    if split == 'truthcat':
        return _TRUTHCAT_LABELS.get(cat, cat)
    return f"{cat} matched objects"


def _point_label(m1, delta, ctau):
    return rf"$m_1$={m1:g} GeV, $\delta$={ptools.fmt_delta(delta)}, c$\tau$={ctau:g} mm"


def _slice_title(m1s, deltas, ctaus):
    return (rf"$m_1$ = {m1s} GeV, $\delta$ = {ptools.fmt_delta(deltas)}, "
            rf"c$\tau$ = {ctaus} mm")


def _var_title(var):
    return f"Gen $e^+e^-$: {_VAR_TITLES.get(var, var)}"


def _hist_tag(var):
    return f"gen-diele-{var.replace('_', '-')}"


def _finish(fig, ax, xlabel, ylabel, title, outpath, logx=False, logy=False, legend_kw=None,
            ybottom=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    if ybottom is not None:
        ax.set_ylim(bottom=ybottom)
    plt.tight_layout()
    ptools.place_legend(ax, **(legend_kw or {}))
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    print(f"Saved: {outpath}")
    plt.close(fig)


def _points(m1s, deltas, ctaus):
    """(m1, delta, ctau, sample name) for every point of the scan that exists."""
    out = []
    for m1 in m1s:
        for delta in deltas:
            for ctau in ctaus:
                name = ptools.samp_name(s_pts, m1, delta, ctau)
                if name is None:
                    print(f"No sample for m1={m1}, delta={delta}, ctau={ctau}; skipping")
                    continue
                out.append((m1, delta, ctau, name))
    return out


def _sample_cats(hs):
    """For one sample's (category, x) hist: {cat: (contents, variances, integral incl. x flow)}
    and the sample total over all categories."""
    cat_ax = hs.axes[0]
    out = {}
    for c in cat_ax:
        hc = hs[{cat_ax.name: hist.loc(c)}]
        out[c] = (hc.values(), hc.variances(), hc.values(flow=True).sum())
    return out, sum(v[2] for v in out.values())


# ---- 1. signal-point scans ----
def plot_scan(var, split, cat, m1s, deltas, ctaus, tag):
    hname = f'gen_diele_{var}_{split}'
    points = _points(m1s, deltas, ctaus)
    colors = ptools.cms_colors(len(points))
    x_ax = s_hists[hname].axes[-1]
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, (m1, delta, ctau, samp) in enumerate(points):
        cats, total = _sample_cats(s_hists[hname][{'samp': samp, 'cut': cut}])
        vals, var2, n_c = cats[cat]
        if n_c <= 0:
            print(f"Empty {hname} [{cat}] for {samp}, {cut}; skipping")
            continue
        hep.histplot(vals / n_c, x_ax.edges, yerr=np.sqrt(var2) / n_c, histtype='step', linewidth=2,
                     color=colors[i], label=f"{_point_label(m1, delta, ctau)} ({100 * n_c / total:.1f}%)",
                     ax=ax)
        drawn = True
    if not drawn:
        print(f"No entries for {hname} [{cat}], scan {tag}; no plot")
        plt.close(fig)
        return
    title = f"{_var_title(var)}\n({_cat_label(split, cat)}; {_slice_title(m1s, deltas, ctaus)})"
    outpath = os.path.join(plotdir, 'scans', split, str(cat),
                           f"hist_{sel_label}_{_hist_tag(var)}_{cut}_{tag}.png")
    _finish(fig, ax, x_ax.label, 'Fraction of events in category', title, outpath,
            logx=x_ax.transform is not None, legend_kw={'fontsize': 20})


# ---- 2. all signal ----
def all_signal(hname, split):
    """Per-sample unit-normalized, sample-averaged {cat: (contents, variances, fraction of events)}.
    For truthcat, categories in _ALLSIG_MERGE are summed into their combined category."""
    h = s_hists[hname][{'cut': cut}]
    acc, n_used = {}, 0
    for samp in s_pts['name']:
        cats, total = _sample_cats(h[{'samp': samp}])
        if total <= 0:
            print(f"Empty {hname} for {samp}, {cut}; left out of the average")
            continue
        n_used += 1
        for c, (vals, var2, n_c) in cats.items():
            if split == 'truthcat':
                c = _ALLSIG_MERGE.get(c, c)
            a = acc.setdefault(c, [0., 0., 0.])
            a[0] = a[0] + vals / total
            a[1] = a[1] + var2 / total**2
            a[2] += n_c / total
    if n_used == 0:
        return None, 0
    return {c: (v / n_used, w / n_used**2, f / n_used) for c, (v, w, f) in acc.items()}, n_used


def plot_all_signal(var, split, shape=False):
    """shape=False: category contents as a fraction of all events (composition), log y -> *_allsig_frac.png.
    shape=True: each category unit area (incl. x under/overflow, as in the scans), so the category shapes
    can be compared directly, linear y, error bars at 0.5 opacity -> *_allsig_norm.png. The legend gives each category's event fraction
    in both."""
    hname = f'gen_diele_{var}_{split}'
    cats, n_used = all_signal(hname, split)
    if cats is None:
        print(f"No signal entries for {hname}, {cut}; no plot")
        return
    x_ax = s_hists[hname].axes[-1]
    # fixed colour per category (palette sized to the category count) so colours match across plots
    colors = ptools.cms_colors(len(cats))
    fig, ax = ptools.new_fig(year)
    ymin = np.inf  # smallest nonzero bin; log-y bottom is half of it so error bars don't stretch the axis
    for i, (c, (vals, var2, frac)) in enumerate(cats.items()):
        if frac <= 0:
            continue
        norm = frac if shape else 1.
        vals, err = vals / norm, np.sqrt(var2) / norm
        if (vals > 0).any():
            ymin = min(ymin, vals[vals > 0].min())
        arts = hep.histplot(vals, x_ax.edges, yerr=err, histtype='step', linewidth=2,
                            color=colors[i], label=f"{_cat_label(split, c)} ({100 * frac:.1f}%)", ax=ax)
        if shape:
            # fade only the error bars (vertical bar lines), keep the step line opaque
            for a in arts:
                if a.errorbar is not None:
                    for bars in a.errorbar.lines[2]:
                        bars.set_alpha(0.5)
    title = f"{_var_title(var)}\n(all signal, {n_used} points equally weighted; {_SPLIT_TITLES[split]})"
    outpath = os.path.join(plotdir, 'allsig', split,
                           f"hist_{sel_label}_{_hist_tag(var)}_{cut}_allsig_{'norm' if shape else 'frac'}.png")
    legend_kw = {'fontsize': 18, 'ncol': 2} if len(cats) > 5 else {'fontsize': 20}
    if shape:
        ax.set_ylim(bottom=0)
        _finish(fig, ax, x_ax.label, 'Fraction of events in category', title, outpath,
                logx=x_ax.transform is not None, legend_kw=legend_kw)
    else:
        _finish(fig, ax, x_ax.label, 'Fraction of events', title, outpath,
                logx=x_ax.transform is not None, logy=True, legend_kw=legend_kw,
                ybottom=0.5 * ymin if np.isfinite(ymin) else None)


# ---- 3. all signal, x in slices of a coarse y (from the 2D hists) ----
def _slice_str(yvar, lo, hi):
    unit = _SLICE_UNITS.get(yvar, '')
    return f"{lo:.3g} < {_VAR_TITLES.get(yvar, yvar)} < {hi:.3g}{' ' + unit if unit else ''}"


def plot_all_signal_slices(xvar, yvar):
    """One plot of xvar per bin of yvar (y under/overflow not plotted), for all categories summed and
    per combined truth category. Each slice is unit area; the legend gives the slice's share of the
    category."""
    split = 'truthcat'
    hname = f'gen_diele_{xvar}_vs_{yvar}_{split}'
    cats, n_used = all_signal(hname, split)
    if cats is None:
        print(f"No signal entries for {hname}, {cut}; no plot")
        return
    x_ax, y_ax = s_hists[hname].axes[-2], s_hists[hname].axes[-1]
    # categories are disjoint, so contents and variances add
    entries = [('all', sum(v for v, _, _ in cats.values()), sum(w for _, w, _ in cats.values()),
                sum(f for _, _, f in cats.values()))]
    entries += [(c, v, w, f) for c, (v, w, f) in cats.items()]
    color = ptools.cms_colors(1)[0]
    pair_tag = f"{_hist_tag(xvar)}-vs-{_hist_tag(yvar)[len('gen-diele-'):]}"
    for c, vals, var2, frac in entries:
        cat_str = 'all categories' if c == 'all' else _cat_label(split, c)
        n_cat = vals.sum()
        if n_cat <= 0:
            print(f"Empty {hname} [{c}] (all signal), {cut}; no plots")
            continue
        for j in range(len(y_ax)):
            lo, hi = y_ax.edges[j], y_ax.edges[j + 1]
            v, w = vals[:, j], var2[:, j]
            n_s = v.sum()
            if n_s <= 0:
                print(f"Empty {hname} [{c}] slice {j} ({lo:.3g}-{hi:.3g}), {cut}; no plot")
                continue
            fig, ax = ptools.new_fig(year)
            hep.histplot(v / n_s, x_ax.edges, yerr=np.sqrt(w) / n_s, histtype='step', linewidth=2,
                         color=color, label=f"{cat_str} ({100 * n_s / n_cat:.1f}% of category)", ax=ax)
            title = (f"{_var_title(xvar)}\n(all signal, {n_used} pts equal wgt; {cat_str}; "
                     f"{_slice_str(yvar, lo, hi)})")
            outpath = os.path.join(plotdir, 'allsig', 'slices', pair_tag,
                                   f"hist_{sel_label}_{pair_tag}_{cut}_allsig_{c}_bin{j}.png")
            _finish(fig, ax, x_ax.label, 'Fraction of events in slice', title, outpath,
                    logx=x_ax.transform is not None, legend_kw={'fontsize': 20})


# ---- single-e study helpers ----
_LEG_ROLE_LABELS = {
    'single_lost': r'Single $e$: lost leg',
    'single_kept': r'Single $e$: kept leg',
    'two_matched': 'Both legs matched',
}
LEG_ROLES_PLOT = list(_LEG_ROLE_LABELS)
_ETA_ACC = 2.5          # |eta| acceptance edge used to split off out-of-acceptance legs
CLOSURE_LXY_MAX = 10.   # cm; the closure test uses only events below this Lxy
# lost-leg classes, first that applies (edges must be cell-axis edges of gen_ee_legcells)
LOST_CLASSES = [
    ('acc',     rf'$|\eta|$ > {_ETA_ACC}'),
    ('thresh',  r'$p_T$ < 1 GeV'),
    ('displ',   r'$L_{xy}$ > 10 cm'),
    ('turnon',  r'1 < $p_T$ < 3 GeV'),
    ('plateau', r'$p_T$ > 3 GeV, $L_{xy}$ < 10 cm'),
]


def _clopper_pearson(k, n, cl=0.683):
    """Central Clopper-Pearson interval (lo, hi) for k passing out of n. NaN where n = 0.
    (Local: PLOTTING.md refers to ptools.clopper_pearson, which plotTools doesn't have yet.)"""
    k, n = np.asarray(k, float), np.asarray(n, float)
    a = (1 - cl) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.)
        hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.)
    bad = n <= 0
    return np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def _eff_points(ax, x, k, n, color, label, xerr=None, marker='o', fill=True):
    """Efficiency points with Clopper-Pearson errors; bins with n = 0 are not drawn."""
    ok = n > 0
    eff = np.divide(k, n, out=np.zeros_like(k, dtype=float), where=ok)
    lo, hi = _clopper_pearson(k, n)
    xe = None if xerr is None else (np.asarray(xerr[0])[ok], np.asarray(xerr[1])[ok])
    ax.errorbar(np.asarray(x)[ok], eff[ok], yerr=(eff[ok] - lo[ok], hi[ok] - eff[ok]), xerr=xe,
                fmt=marker, markersize=6, capsize=0, lw=2, color=color, label=label,
                mfc=color if fill else 'none')


def _place_legend_corners(ax, **kw):
    """Fixed-y-range legend: first clear corner (upper right, lower left, upper left, lower right),
    else place_legend."""
    for loc in ('upper right', 'lower left', 'upper left', 'lower right'):
        leg = ax.legend(loc=loc, **kw)
        plt.tight_layout()
        if not ptools.legend_covers_data(ax, leg):
            return
        leg.remove()
    ptools.place_legend(ax, **kw)


def _finish_eff(fig, ax, xlabel, ylabel, title, outpath, logx=False, legend_kw=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logx:
        ax.set_xscale('log')
    ax.set_ylim(0, 1)
    plt.tight_layout()
    _place_legend_corners(ax, **(legend_kw or {}))
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    print(f"Saved: {outpath}")
    plt.close(fig)


def _leg_groups():
    """[(tag, title text, sample names)]: all signal, then one group per c-tau."""
    names = list(s_pts['name'])
    groups = [('allsig', 'all signal', names)]
    for ct in sorted(set(s_pts['ctau'])):
        samps = list(s_pts['name'][np.isclose(s_pts['ctau'], ct)])
        groups.append((f"ctau-{ct:g}", rf"c$\tau$ = {ct:g} mm", samps))
    return groups


def _pooled(hname, samps):
    """Hist at `cut` summed over the samples `samps` (raw MC counts)."""
    h = s_hists[hname][{'cut': cut}]
    present = set(h.axes['samp'])
    samps = [s for s in samps if s in present]
    if not samps:
        return None
    out = h[{'samp': samps[0]}]
    for s in samps[1:]:
        out = out + h[{'samp': s}]
    return out


def _flow_edges(axis):
    """(lower, upper) edge of every bin in the values(flow=True) layout of a continuous axis."""
    e = np.asarray(axis.edges, float)
    lo, hi = list(e[:-1]), list(e[1:])
    if axis.traits.underflow:
        lo, hi = [-np.inf] + lo, [e[0]] + hi
    if axis.traits.overflow:
        lo, hi = lo + [e[-1]], hi + [np.inf]
    return np.array(lo), np.array(hi)


def _inner(axis):
    """Boolean mask over the flow layout selecting the regular (non-flow) bins."""
    lo, hi = _flow_edges(axis)
    return np.isfinite(lo) & np.isfinite(hi)


def _edges_err(edges):
    c = 0.5 * (edges[1:] + edges[:-1])
    return c, (c - edges[:-1], edges[1:] - c)


def _outdir(gtag, sub):
    return os.path.join(plotdir, 'single_e', gtag, sub)


# ---- 4. per-leg efficiency ----
def plot_leg_efficiency(gtag, gtitle, samps):
    h = _pooled('gen_leg_eff', samps)  # passed x pt x abseta x lxy
    if h is None:
        return
    _, pt_ax, eta_ax, lxy_ax = h.axes
    k_all = h[{'passed': hist.loc(1)}].values(flow=True)  # pt x abseta x lxy, flow layout
    n_all = h[{'passed': hist.loc(0)}].values(flow=True) + k_all
    if n_all.sum() <= 0:
        print(f"Empty gen_leg_eff for {gtag}; no efficiency plots")
        return
    pt_in, eta_in, lxy_in = _inner(pt_ax), _inner(eta_ax), _inner(lxy_ax)
    in_acc = _flow_edges(eta_ax)[1] <= _ETA_ACC  # |eta| bins below 2.5
    # only legs inside the Lxy axis range; report what's left out
    k_all, n_all, n_tot = k_all[:, :, lxy_in], n_all[:, :, lxy_in], n_all.sum()
    lxy_note = (f"$L_{{xy}}$ outside {lxy_ax.edges[0]:g}-{lxy_ax.edges[-1]:g} cm: "
                f"{100 * (1 - n_all.sum() / n_tot):.0f}% of legs, not shown")
    title_base = r"Gen $e$: good AllLptElectron match efficiency"
    sub = f"{gtitle}, pooled"

    def note(ax):
        ax.plot([], [], linestyle='none', label=lxy_note)

    # vs pT, series = Lxy bins (+ all of them in black)
    pt_c, pt_xerr = _edges_err(pt_ax.edges)
    fig, ax = ptools.new_fig(year)
    colors = ptools.cms_colors(len(lxy_ax))
    for j in range(len(lxy_ax)):
        lo, hi = lxy_ax.edges[j], lxy_ax.edges[j + 1]
        k = k_all[pt_in][:, in_acc, j].sum(axis=1)
        n = n_all[pt_in][:, in_acc, j].sum(axis=1)
        if n.sum() <= 0:
            continue
        _eff_points(ax, pt_c, k, n, colors[j], rf"{lo:.3g} < $L_{{xy}}$ < {hi:.3g} cm", xerr=pt_xerr)
    _eff_points(ax, pt_c, k_all[pt_in][:, in_acc].sum(axis=(1, 2)), n_all[pt_in][:, in_acc].sum(axis=(1, 2)),
                'black', rf"All of the above", xerr=pt_xerr)
    note(ax)
    _finish_eff(fig, ax, pt_ax.label, 'Efficiency', f"{title_base}\n({sub}; $|\\eta| < {_ETA_ACC}$)",
                os.path.join(_outdir(gtag, 'eff'), f"hist_{sel_label}_gen-leg-eff_pt_{cut}_{gtag}.png"),
                logx=True, legend_kw={'fontsize': 18})

    # vs |eta|, all pT
    eta_c, eta_xerr = _edges_err(eta_ax.edges)
    fig, ax = ptools.new_fig(year)
    _eff_points(ax, eta_c, k_all.sum(axis=(0, 2))[eta_in], n_all.sum(axis=(0, 2))[eta_in],
                ptools.cms_colors(1)[0], 'All gen $e$', xerr=eta_xerr)
    note(ax)
    ax.axvline(_ETA_ACC, color='black', linestyle=':', linewidth=2)
    _finish_eff(fig, ax, eta_ax.label, 'Efficiency', f"{title_base}\n({sub})",
                os.path.join(_outdir(gtag, 'eff'), f"hist_{sel_label}_gen-leg-eff_abseta_{cut}_{gtag}.png"),
                legend_kw={'fontsize': 20})

    # vs Lxy, |eta| < 2.5, series = pT ranges
    lxy_c, lxy_xerr = _edges_err(lxy_ax.edges)
    pt_ranges = [(0, 1), (1, 3), (3, 10), (10, np.inf)]
    colors = ptools.cms_colors(len(pt_ranges))
    pt_lo, pt_hi = _flow_edges(pt_ax)
    fig, ax = ptools.new_fig(year)
    for i, (plo, phi) in enumerate(pt_ranges):
        sel = (pt_hi <= phi) & ((pt_lo >= plo) | (plo == 0))
        k = k_all[sel][:, in_acc].sum(axis=(0, 1))
        n = n_all[sel][:, in_acc].sum(axis=(0, 1))
        lab = rf"$p_T$ > {plo:g} GeV" if not np.isfinite(phi) else rf"{plo:g} < $p_T$ < {phi:g} GeV"
        _eff_points(ax, lxy_c, k, n, colors[i], lab, xerr=lxy_xerr)
    note(ax)
    _finish_eff(fig, ax, lxy_ax.label, 'Efficiency', f"{title_base}\n({sub}; $|\\eta| < {_ETA_ACC}$)",
                os.path.join(_outdir(gtag, 'eff'), f"hist_{sel_label}_gen-leg-eff_lxy_{cut}_{gtag}.png"),
                logx=True, legend_kw={'fontsize': 20})


# ---- 5. leg spectra ----
def _role_values(h, role):
    """(pt x abseta) raw counts with flow for one role."""
    return h[{'role': hist.loc(role)}].values(flow=True)


def plot_leg_spectra(gtag, gtitle, samps):
    h = _pooled('gen_leg_role', samps)  # role x pt x abseta
    if h is None:
        return
    _, pt_ax, eta_ax = h.axes
    colors = ptools.cms_colors(len(LEG_ROLES_PLOT))
    for var, axis, sum_axis in (('pt', pt_ax, 1), ('abseta', eta_ax, 0)):
        fig, ax = ptools.new_fig(year)
        drawn = False
        for i, role in enumerate(LEG_ROLES_PLOT):
            v = _role_values(h, role).sum(axis=sum_axis)  # flow-layout 1D
            n = v.sum()
            if n <= 0:
                print(f"Empty gen_leg_role [{role}] for {gtag}, {cut}; skipped")
                continue
            hep.histplot(v[1:-1] / n, axis.edges, yerr=np.sqrt(v[1:-1]) / n, histtype='step', linewidth=2,
                         color=colors[i], label=f"{_LEG_ROLE_LABELS[role]} ({int(n)} legs)", ax=ax)
            drawn = True
        if not drawn:
            plt.close(fig)
            continue
        if var == 'abseta':
            ax.axvline(_ETA_ACC, color='black', linestyle=':', linewidth=2)
        qty = '$p_T$' if var == 'pt' else r'$|\eta|$'
        title = f"Gen $e$: {qty}\n({gtitle}, pooled; unit area incl. under/overflow)"
        outpath = os.path.join(_outdir(gtag, 'spectra'),
                               f"hist_{sel_label}_gen-leg-{var}_{cut}_{gtag}_roles.png")
        _finish(fig, ax, axis.label, 'Fraction of legs', title, outpath, logx=(var == 'pt'), logy=(var == 'pt'),
                legend_kw={'fontsize': 20})

    # summary numbers for the lost leg
    lost = _role_values(h, 'single_lost')  # pt(flow) x abseta(flow)
    n = lost.sum()
    if n > 0:
        eta_lo = _flow_edges(eta_ax)[0]
        pt_hi = _flow_edges(pt_ax)[1]
        out_acc = lost[:, eta_lo >= _ETA_ACC].sum()
        in_acc = lost[:, eta_lo < _ETA_ACC]
        print(f"[single e, {gtag}, {cut}] lost legs: {int(n)}; |eta| > {_ETA_ACC}: {100 * out_acc / n:.1f}%")
        for thr in (0.5, 1, 2, 3):
            print(f"    |eta| < {_ETA_ACC} and pT < {thr} GeV: {100 * in_acc[pt_hi <= thr].sum() / n:.1f}%")


def plot_lost_leg_scan(m1s, deltas, ctaus, tag):
    h = s_hists['gen_leg_role'][{'cut': cut}]
    pt_ax = h.axes['pt']
    points = _points(m1s, deltas, ctaus)
    colors = ptools.cms_colors(len(points))
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, (m1, delta, ctau, samp) in enumerate(points):
        v = h[{'samp': samp, 'role': hist.loc('single_lost')}].values(flow=True).sum(axis=1)
        n = v.sum()
        if n <= 0:
            print(f"No single-e lost legs for {samp}, {cut}; skipping")
            continue
        hep.histplot(v[1:-1] / n, pt_ax.edges, yerr=np.sqrt(v[1:-1]) / n, histtype='step', linewidth=2,
                     color=colors[i], label=f"{_point_label(m1, delta, ctau)} ({int(n)} legs)", ax=ax)
        drawn = True
    if not drawn:
        print(f"No single-e lost legs for scan {tag}; no plot")
        plt.close(fig)
        return
    title = (f"Gen $e$: $p_T$\n(single $e$, lost leg; {_slice_title(m1s, deltas, ctaus)})")
    outpath = os.path.join(_outdir('scans', 'spectra'),
                           f"hist_{sel_label}_gen-leg-pt_{cut}_single-lost_{tag}.png")
    _finish(fig, ax, pt_ax.label, 'Fraction of lost legs', title, outpath, logx=True, logy=True,
            legend_kw={'fontsize': 20})


# ---- 6. factorization closure ----
def _cell_labels(edges):
    """Tick labels for a no-underflow axis drawn with its overflow bin."""
    labs = [f"{lo:g}-{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]
    return labs + [f"> {edges[-1]:g}"]


def _cells(h):
    """gen_ee_legcells counts [outcome, ps, ph, es, eh, l] in flow layout."""
    return np.stack([h[{'outcome': hist.loc(o)}].values(flow=True) for o in range(4)])


def plot_closure(gtag, gtitle, samps):
    h = _pooled('gen_ee_legcells', samps)  # outcome x pt_soft x pt_hard x eta_soft x eta_hard x lxy
    if h is None:
        return
    lxy_ax = h.axes['lxy']
    lxy_lo, lxy_hi = _flow_edges(lxy_ax)
    keep = lxy_hi <= CLOSURE_LXY_MAX
    H = _cells(h)[..., keep]  # [o, ps, ph, es, eh, l], l restricted to Lxy < CLOSURE_LXY_MAX
    lxy_lo, lxy_hi = lxy_lo[keep], lxy_hi[keep]
    N = H.sum(axis=0)
    if N.sum() <= 0:
        print(f"Empty gen_ee_legcells below {CLOSURE_LXY_MAX:g} cm for {gtag}; no closure plots")
        return
    # per-leg efficiency per (pt cell, eta cell, lxy cell), from soft and hard legs together
    soft_pass = (H[1] + H[3]).sum(axis=(1, 3))  # [ps, es, l]
    hard_pass = (H[2] + H[3]).sum(axis=(0, 2))  # [ph, eh, l]
    soft_tot, hard_tot = N.sum(axis=(1, 3)), N.sum(axis=(0, 2))
    tot = soft_tot + hard_tot
    eps = np.divide(soft_pass + hard_pass, tot, out=np.zeros_like(tot, dtype=float), where=tot > 0)
    eps_s = eps[:, None, :, None, :]  # broadcast to [ps, ph, es, eh, l]
    eps_h = eps[None, :, None, :, :]
    pred1 = N * (eps_s * (1 - eps_h) + eps_h * (1 - eps_s))
    pred2 = N * eps_s * eps_h
    obs1 = H[1] + H[2]
    obs2 = H[3]

    n_ev = N.sum()
    print(f"[closure, {gtag}, {cut}, Lxy < {CLOSURE_LXY_MAX:g} cm] events {int(n_ev)}; exactly one leg: "
          f"observed {100 * obs1.sum() / n_ev:.2f}%, predicted {100 * pred1.sum() / n_ev:.2f}%; both: "
          f"observed {100 * obs2.sum() / n_ev:.2f}%, predicted {100 * pred2.sum() / n_ev:.2f}%")

    pt_labels = _cell_labels(h.axes['pt_soft'].edges)
    lxy_labels = [f"{lo:g}-{hi:g}" for lo, hi in zip(lxy_lo, lxy_hi)]
    views = [
        ('pt-soft', (1, 2, 3, 4), pt_labels,  'Softer gen $e$ $p_T$ (GeV)'),
        ('pt-hard', (0, 2, 3, 4), pt_labels,  'Harder gen $e$ $p_T$ (GeV)'),
        ('lxy',     (0, 1, 2, 3), lxy_labels, '$L_{xy}$ (cm)'),
    ]
    colors = ptools.cms_colors(2)
    for vtag, sum_axes, labels, xlabel in views:
        x = np.arange(len(labels))
        fig, ax = ptools.new_fig(year)
        drawn = False
        for i, (obs, pred, name) in enumerate(((obs1, pred1, 'Exactly one leg passes'),
                                               (obs2, pred2, 'Both legs pass'))):
            o, p = obs.sum(axis=sum_axes), pred.sum(axis=sum_axes)
            ok = p > 0
            if not ok.any():
                continue
            # error: Poisson on the observed count only (prediction's statistical error neglected)
            r, err = o[ok] / p[ok], np.sqrt(o[ok]) / p[ok]
            off = 0.08 * (2 * i - 1)
            ax.errorbar(x[ok] + off, r, yerr=err, fmt='o', markersize=6, capsize=0, lw=2, color=colors[i],
                        label=f"{name} ({100 * o.sum() / n_ev:.1f}% of events)")
            drawn = True
        if not drawn:
            plt.close(fig)
            continue
        ax.axhline(1, color='black', linestyle='--', linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30 if vtag == 'lxy' else 0, fontsize=22)
        ax.set_ylim(bottom=0)
        title = (f"Gen $e^+e^-$: per-leg factorization closure\n({gtitle}, pooled; "
                 rf"$L_{{xy}}$ < {CLOSURE_LXY_MAX:g} cm; pred. from $\epsilon(p_T, |\eta|, L_{{xy}})$)")
        outpath = os.path.join(_outdir(gtag, 'closure'),
                               f"hist_{sel_label}_gen-ee-closure_{vtag}_{cut}_{gtag}.png")
        _finish(fig, ax, xlabel, 'Observed / predicted', title, outpath, legend_kw={'fontsize': 20})


# ---- 7. lost-leg breakdown ----
def _lost_breakdown(h):
    """{class: lost legs} in events with exactly one passing leg, and the total, from gen_ee_legcells."""
    H = _cells(h)
    lost = H[2].sum(axis=(1, 3)) + H[1].sum(axis=(0, 2))  # soft lost + hard lost: [pt, eta, l]
    pt_lo, pt_hi = _flow_edges(h.axes['pt_soft'])
    eta_lo, _ = _flow_edges(h.axes['eta_soft'])
    lxy_lo, _ = _flow_edges(h.axes['lxy'])
    P, E, L = np.meshgrid(np.arange(len(pt_lo)), np.arange(len(eta_lo)), np.arange(len(lxy_lo)), indexing='ij')
    cls = np.select([eta_lo[E] >= _ETA_ACC, pt_hi[P] <= 1, lxy_lo[L] >= 10, pt_hi[P] <= 3],
                    ['acc', 'thresh', 'displ', 'turnon'], default='plateau')
    return {c: lost[cls == c].sum() for c, _ in LOST_CLASSES}, lost.sum()


def _plot_breakdown(entries, xlabels, title, outpath):
    """entries: [(class counts dict, total)] per x position."""
    x = np.arange(len(entries))
    colors = ptools.cms_colors(len(LOST_CLASSES))
    offsets = np.linspace(-0.2, 0.2, len(LOST_CLASSES)) if len(entries) > 1 else np.zeros(len(LOST_CLASSES))
    fig, ax = ptools.new_fig(year)
    n = np.array([t for _, t in entries], float)
    for i, (c, lab) in enumerate(LOST_CLASSES):
        k = np.array([d[c] for d, _ in entries], float)
        _eff_points(ax, x + offsets[i], k, n, colors[i], lab)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=20 if len(entries) > 3 else 0, fontsize=20, ha='right' if len(entries) > 3 else 'center')
    ax.set_xlim(-0.5, len(entries) - 0.5)
    _finish_eff(fig, ax, '', 'Fraction of lost legs', title, outpath, legend_kw={'fontsize': 18})


def plot_breakdown_groups(groups):
    entries, labels = [], []
    for gtag, gtitle, samps in groups:
        h = _pooled('gen_ee_legcells', samps)
        if h is None:
            continue
        d, t = _lost_breakdown(h)
        if t <= 0:
            continue
        entries.append((d, t))
        labels.append(f"{gtitle}\n({int(t)} legs)")
    if not entries:
        print("No lost legs in any group; no breakdown plot")
        return
    title = "Lost gen $e$ in events with one passing leg\n(pooled per group)"
    _plot_breakdown(entries, labels, title,
                    os.path.join(_outdir('groups', 'breakdown'), f"hist_{sel_label}_gen-leg-lost-breakdown_{cut}_groups.png"))


def plot_breakdown_scan(m1s, deltas, ctaus, tag):
    h_all = s_hists['gen_ee_legcells'][{'cut': cut}]
    present = set(h_all.axes['samp'])
    entries, labels = [], []
    for m1, delta, ctau, samp in _points(m1s, deltas, ctaus):
        if samp not in present:
            continue
        d, t = _lost_breakdown(h_all[{'samp': samp}])
        if t <= 0:
            print(f"No lost legs for {samp}, {cut}; skipping")
            continue
        entries.append((d, t))
        lab = (rf"$m_1$={m1:g} GeV" if len(m1s) > 1 else
               rf"$\delta$={ptools.fmt_delta(delta)}" if len(deltas) > 1 else rf"c$\tau$={ctau:g} mm")
        labels.append(f"{lab}\n({int(t)} legs)")
    if not entries:
        print(f"No lost legs for scan {tag}; no breakdown plot")
        return
    title = f"Lost gen $e$ in events with one passing leg\n({_slice_title(m1s, deltas, ctaus)})"
    _plot_breakdown(entries, labels, title,
                    os.path.join(_outdir('scans', 'breakdown'), f"hist_{sel_label}_gen-leg-lost-breakdown_{cut}_{tag}.png"))


# ---- LOAD ----
s_hists = util.load(saved_signal_hists)[0]
s_pts = utils.get_signal_point_dict(s_hists)

# ---- PLOT ----
for var in VARS:
    for split in SPLITS:
        cats = s_hists[f'gen_diele_{var}_{split}'].axes[split]
        if split == 'truthcat':
            cats = [c for c in cats if c in SCAN_TRUTHCATS]
        for cat in cats:
            for m1s, deltas, ctaus, tag in SCANS:
                plot_scan(var, split, cat, m1s, deltas, ctaus, tag)
        plot_all_signal(var, split)
        plot_all_signal(var, split, shape=True)

for xvar, yvar in VARS_2D:
    plot_all_signal_slices(xvar, yvar)

# single-e study (needs the per-leg hists; older gencats outputs don't have them)
if all(k in s_hists for k in ('gen_leg_eff', 'gen_leg_role', 'gen_ee_legcells')):
    groups = _leg_groups()
    for gtag, gtitle, samps in groups:
        plot_leg_efficiency(gtag, gtitle, samps)
        plot_leg_spectra(gtag, gtitle, samps)
        plot_closure(gtag, gtitle, samps)
    plot_breakdown_groups(groups)
    for m1s, deltas, ctaus, tag in SCANS:
        plot_lost_leg_scan(m1s, deltas, ctaus, tag)
        plot_breakdown_scan(m1s, deltas, ctaus, tag)
else:
    print("Per-leg hists (gen_leg_eff/gen_leg_role/gen_ee_legcells) not in the hist file; "
          "rerun histmaker_signal.py with the updated gencats config")
