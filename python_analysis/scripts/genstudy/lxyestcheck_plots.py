# Check of the reco Lxy estimate lxyest = |dxy| / sin|dphi(e, PFMET)|, from the lxyestcheck hists
# (configs/histo_configs/lxyestcheck.py). Events of the gencats 'single' and 'merged' truth categories;
# the reco electron is the category's one electron.
#   reco_ele_<var>[_log]     (truthcat, gen ee dR (coarse, log), var), var in dxy, metdphi, lxyest
#   gen_lxy_vs_reco_lxyest   (truthcat, gen Lxy, lxyest)
#
# Hists are filled with eventWgt/sum_wgt (yields). Sample groups: all signal, and each c-tau. Within a
# group each sample is first normalized to unit total (both categories, incl. under/overflow) and the
# samples are averaged, so every signal point counts equally.
#
# 1. dR slices: per variable, category and group, one curve per gen dR bin, each unit area (incl. the
#    x under/overflow, so for lxyest the area drawn is < 1 when sin(dphi) ~ 0 pushes events into the
#    overflow); the legend gives the slice's share of the category.
# 2. Categories: per variable and group, single vs merged (summed over dR), each unit area; the legend
#    gives the category's share of single + merged.
# 3. Scans: per variable and category, one curve per signal point (summed over dR), each unit area.
# 4. 2D: per category and group, gen Lxy vs lxyest as a fraction of the category's events, y = x guide.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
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
hists_tag = 'lxyestcheck'
cut       = 'cut3'
sel_label = 'prevtx'
year      = 2024
plotdir   = os.path.join(REPO_ROOT, 'plots', 'lxyestcheck')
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

VARS = ['reco_ele_dxy', 'reco_ele_dxy_log', 'reco_ele_metdphi', 'reco_ele_metdphi_log',
        'reco_ele_lxyest', 'reco_ele_lxyest_log']
HIST_2D = 'gen_lxy_vs_reco_lxyest'
GEN_LXY_XMAX = 1e2   # cm; x-axis (gen Lxy) upper limit of the 2D plots (display only)
DR_SKIP_BINS = 1     # lowest gen dR bins left out of the dR-slice plots (they dominate); 0 = show all
CATS = ['single', 'merged']

_VAR_TITLES = {
    'reco_ele_dxy':     r'$|d_{xy}|$',
    'reco_ele_metdphi': r'$|\Delta\phi(e, p_T^{miss})|$',
    'reco_ele_lxyest':  r'$L_{xy}^{est}$',
}

_CAT_LABELS = {
    'single': r'Single $e$',
    'merged': 'Merged',
}

DR_LABEL = r'$\Delta R_{ee}^{gen}$'


def _var_title(var):
    base = var[:-len('_log')] if var.endswith('_log') else var
    return f"Reco Electron: {_VAR_TITLES.get(base, base)}"


def _hist_tag(var):
    return var.replace('_', '-')


def _point_label(m1, delta, ctau):
    return rf"$m_1$={m1:g} GeV, $\delta$={ptools.fmt_delta(delta)}, c$\tau$={ctau:g} mm"


def _scan_title(m1s, deltas, ctaus):
    return (rf"$m_1$ = {m1s} GeV, $\delta$ = {ptools.fmt_delta(deltas)}, "
            rf"c$\tau$ = {ctaus} mm")


def _fmt_edge(x):
    """Axis edge for labels: exact powers of 10 as $10^{n}$, else 3 significant digits."""
    e = np.log10(x) if x > 0 else np.nan
    if np.isfinite(e) and np.isclose(e, round(e)):
        return rf"$10^{{{int(round(e))}}}$"
    return f"{x:.3g}"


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


def _groups():
    """[(tag, title text, sample names)]: all signal, then one group per c-tau."""
    groups = [('allsig', 'all signal', list(s_pts['name']))]
    for ct in sorted(set(s_pts['ctau'])):
        samps = list(s_pts['name'][np.isclose(s_pts['ctau'], ct)])
        groups.append((f"ctau-{ct:g}", rf"c$\tau$ = {ct:g} mm", samps))
    return groups


def _sample_cats(hname, samp):
    """{cat: (contents, variances)} of one sample, incl. all flow bins (the axes after truthcat),
    and the sample total over both categories."""
    hs = s_hists[hname][{'samp': samp, 'cut': cut}]
    out = {c: (hs[{'truthcat': hist.loc(c)}].values(flow=True),
               hs[{'truthcat': hist.loc(c)}].variances(flow=True)) for c in CATS}
    return out, sum(v.sum() for v, _ in out.values())


def _group_avg(hname, samps):
    """Per-sample unit-normalized, sample-averaged {cat: (contents, variances)} incl. flow bins,
    and the number of samples used."""
    acc, n_used = {c: [0., 0.] for c in CATS}, 0
    for samp in samps:
        cats, total = _sample_cats(hname, samp)
        if total <= 0:
            print(f"Empty {hname} for {samp}, {cut}; left out of the average")
            continue
        n_used += 1
        for c, (vals, var2) in cats.items():
            acc[c][0] = acc[c][0] + vals / total
            acc[c][1] = acc[c][1] + var2 / total**2
    if n_used == 0:
        return None, 0
    return {c: (v / n_used, w / n_used**2) for c, (v, w) in acc.items()}, n_used


def _step(ax, vals_flow, var2_flow, edges, color, label):
    """Unit-area step line (normalized incl. x flow) of a 1D array with flow bins; False if empty."""
    n = vals_flow.sum()
    if n <= 0:
        return False
    hep.histplot(vals_flow[1:-1] / n, edges, yerr=np.sqrt(var2_flow[1:-1]) / n, histtype='step',
                 linewidth=2, color=color, label=label, ax=ax)
    return True


# ---- 1. gen dR slices ----
def plot_dr_slices(var, gtag, gtitle, samps):
    cats, n_used = _group_avg(var, samps)
    if cats is None:
        print(f"No entries for {var}, group {gtag}; no plots")
        return
    dr_ax, x_ax = s_hists[var].axes['dr'], s_hists[var].axes[-1]
    slices = range(DR_SKIP_BINS, len(dr_ax))
    colors = ptools.cms_colors(len(slices))
    for c in CATS:
        vals, var2 = cats[c]          # (dr + flow, x + flow)
        n_cat = vals.sum()
        if n_cat <= 0:
            print(f"Empty {var} [{c}], group {gtag}; no plot")
            continue
        fig, ax = ptools.new_fig(year)
        for i, j in enumerate(slices):
            lo, hi = dr_ax.edges[j], dr_ax.edges[j + 1]
            v, w = vals[j + 1], var2[j + 1]
            _step(ax, v, w, x_ax.edges, colors[i],
                  f"{_fmt_edge(lo)} < {DR_LABEL} < {_fmt_edge(hi)} ({100 * v.sum() / n_cat:.1f}%)")
        title = f"{_var_title(var)}\n({gtitle}, {n_used} pts equal wgt; {_CAT_LABELS[c]}; by {DR_LABEL})"
        outpath = os.path.join(plotdir, gtag, 'dr_slices', c,
                               f"hist_{sel_label}_{_hist_tag(var)}_{cut}_{gtag}_{c}.png")
        ax.set_ylim(bottom=0)
        _finish(fig, ax, x_ax.label, 'Fraction of events in slice', title, outpath,
                logx=x_ax.transform is not None, legend_kw={'fontsize': 20})


# ---- 2. single vs merged ----
def plot_cats(var, gtag, gtitle, samps):
    cats, n_used = _group_avg(var, samps)
    if cats is None:
        print(f"No entries for {var}, group {gtag}; no plot")
        return
    x_ax = s_hists[var].axes[-1]
    colors = ptools.cms_colors(len(CATS))
    n_all = sum(v.sum() for v, _ in cats.values())
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, c in enumerate(CATS):
        vals, var2 = cats[c][0].sum(axis=0), cats[c][1].sum(axis=0)   # summed over dR (incl. flow)
        drawn |= _step(ax, vals, var2, x_ax.edges, colors[i],
                       f"{_CAT_LABELS[c]} ({100 * vals.sum() / n_all:.1f}%)")
    if not drawn:
        print(f"Empty {var}, group {gtag}; no plot")
        plt.close(fig)
        return
    title = f"{_var_title(var)}\n({gtitle}, {n_used} pts equal wgt; by truth category)"
    outpath = os.path.join(plotdir, gtag, 'cats',
                           f"hist_{sel_label}_{_hist_tag(var)}_{cut}_{gtag}_cats.png")
    ax.set_ylim(bottom=0)
    _finish(fig, ax, x_ax.label, 'Fraction of events in category', title, outpath,
            logx=x_ax.transform is not None, legend_kw={'fontsize': 20})


# ---- 3. signal-point scans ----
def plot_scan(var, cat, m1s, deltas, ctaus, tag):
    points = _points(m1s, deltas, ctaus)
    colors = ptools.cms_colors(len(points))
    x_ax = s_hists[var].axes[-1]
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, (m1, delta, ctau, samp) in enumerate(points):
        cats, total = _sample_cats(var, samp)
        vals, var2 = cats[cat][0].sum(axis=0), cats[cat][1].sum(axis=0)
        if vals.sum() <= 0:
            print(f"Empty {var} [{cat}] for {samp}, {cut}; skipping")
            continue
        drawn |= _step(ax, vals, var2, x_ax.edges, colors[i],
                       f"{_point_label(m1, delta, ctau)} ({100 * vals.sum() / total:.1f}%)")
    if not drawn:
        print(f"No entries for {var} [{cat}], scan {tag}; no plot")
        plt.close(fig)
        return
    title = f"{_var_title(var)}\n({_CAT_LABELS[cat]}; {_scan_title(m1s, deltas, ctaus)})"
    outpath = os.path.join(plotdir, 'scans', cat, f"hist_{sel_label}_{_hist_tag(var)}_{cut}_{tag}.png")
    ax.set_ylim(bottom=0)
    _finish(fig, ax, x_ax.label, 'Fraction of events in category', title, outpath,
            logx=x_ax.transform is not None, legend_kw={'fontsize': 18})


# ---- 4. gen Lxy vs lxyest ----
def plot_2d(gtag, gtitle, samps):
    cats, n_used = _group_avg(HIST_2D, samps)
    if cats is None:
        print(f"No entries for {HIST_2D}, group {gtag}; no plots")
        return
    x_ax, y_ax = s_hists[HIST_2D].axes[-2], s_hists[HIST_2D].axes[-1]
    for c in CATS:
        vals = cats[c][0]             # (gen Lxy + flow, lxyest + flow)
        n_cat = vals.sum()
        if n_cat <= 0:
            print(f"Empty {HIST_2D} [{c}], group {gtag}; no plot")
            continue
        frac = vals[1:-1, 1:-1] / n_cat
        frac = np.where(frac > 0, frac, np.nan)
        y_over = vals[:, -1].sum() / n_cat
        fig, ax = ptools.new_fig(year, cms_label=False)
        # cbarextend=False keeps the figure at FIGSIZE; mplhep's default widens it for the colorbar.
        art = hep.hist2dplot(frac, x_ax.edges, y_ax.edges, ax=ax, norm=LogNorm(), flow=None,
                             cbarextend=False)
        art.cbar.set_label('Fraction of events in category')
        ax.axline((1, 1), slope=1, color='black', linestyle=':', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(x_ax.edges[0], GEN_LXY_XMAX)
        ax.set_xlabel(x_ax.label)
        ax.set_ylabel(r'$L_{xy}^{est}$ (cm)')
        ax.set_title(f"Reco Electron: $L_{{xy}}^{{est}}$ vs Gen $L_{{xy}}$\n({gtitle}, {n_used} pts equal wgt; "
                     f"{_CAT_LABELS[c]}; {100 * y_over:.1f}% above {_fmt_edge(y_ax.edges[-1])} cm)")
        ptools.add_cms_label(ax, year)
        plt.tight_layout()
        outpath = os.path.join(plotdir, gtag, '2d',
                               f"hist_{sel_label}_{_hist_tag(HIST_2D)}_{cut}_{gtag}_{c}.png")
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        fig.savefig(outpath)
        print(f"Saved: {outpath}")
        plt.close(fig)


# ---- LOAD ----
s_hists = util.load(saved_signal_hists)[0]
s_pts = utils.get_signal_point_dict(s_hists)

# ---- PLOT ----
for gtag, gtitle, samps in _groups()[:1]:   # all signal only; drop [:1] to restore the per-c-tau groups
    for var in VARS:
        plot_dr_slices(var, gtag, gtitle, samps)
        plot_cats(var, gtag, gtitle, samps)
    plot_2d(gtag, gtitle, samps)

# signal-point scans: off for now, aggregated-signal plots only
# for var in VARS:
#     for c in CATS:
#         for m1s, deltas, ctaus, tag in SCANS:
#             plot_scan(var, c, m1s, deltas, ctaus, tag)
