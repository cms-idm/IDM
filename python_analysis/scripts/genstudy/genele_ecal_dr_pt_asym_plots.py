# Gen-level electron plots from the genstudy hists:
#   - dR at the ECAL entrance from each gen electron (leading / subleading) to the
#     nearest AllLptElectron (gen_{leading,subleading}_ele_ecal_dr_nearest_alllpt[_log])
#   - gen electron pT asymmetry (gen_ele_pt_asym)
# One plot per signal-point scan; colour = signal point, linestyle = leading/subleading.
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep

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
hists_tag = 'genstudy'
cut       = 'cut3'
sel_label = 'prevtx'
year      = 2024
plotdir   = os.path.join(REPO_ROOT, 'plots', 'genstudy', 'ecal_dr_pt_asym')
saved_signal_hists = f"{outdir}/hists_sig{vers}_{selection}-sel_{hists_tag}.coffea"

# Signal-point scans: (m1s, deltas, ctaus, file tag)
SCANS = [
    ([0.5, 1, 2, 5],     [0.1],             [10],          'm1-narrow_delta-0p1_ctau-10'),
    ([0.5, 5, 50],       [0.1],             [10],          'm1-wide_delta-0p1_ctau-10'),
    ([0.5],              [0.05, 0.1, 0.2],  [10],          'delta-low_m1-5_ctau-10'),
    ([0.5],              [0.1],             [1, 10, 100],  'ctau-low_m1-5_delta-0p1'),
    ([5],                [0.05, 0.1, 0.2],  [10],          'delta-high_m1-5_ctau-10'),
    ([5],                [0.1],             [1, 10, 100],  'ctau-high_m1-5_delta-0p1'),
]

ECAL_DR_TITLE = r'Gen Electrons: $\Delta R_{ECAL}$ to Nearest Low-$p_T$ Electron'
PT_ASYM_TITLE = r'Gen Electrons: $p_T$ Asymmetry'

os.makedirs(plotdir, exist_ok=True)


def _unit_area(h):
    """Contents and Poisson errors (sqrt(sum w^2)) of a Weight-storage hist, both
    divided by the total weight including under/overflow, so each bin is the
    fraction of all entries."""
    tot = h.values(flow=True).sum()
    if tot <= 0:
        return None, None
    return h.values() / tot, np.sqrt(h.variances()) / tot


def _point_label(m1, delta, ctau):
    return rf"$m_1$={m1:g} GeV, $\delta$={ptools.fmt_delta(delta)}, c$\tau$={ctau:g} mm"


def _slice_title(m1s, deltas, ctaus):
    return (rf"($m_1$ = {m1s} GeV, $\delta$ = {ptools.fmt_delta(deltas)}, "
            rf"c$\tau$ = {ctaus} mm)")


def _finish(fig, ax, xlabel, ylabel, title, outname, logx=False, logy=False, legend_kw=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    plt.tight_layout()
    ptools.place_legend(ax, **(legend_kw or {}))
    plt.tight_layout()
    path = os.path.join(plotdir, outname)
    fig.savefig(path)
    print(f"Saved: {path}")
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


def plot_ecal_dr(m1s, deltas, ctaus, tag, log=False):
    suffix = '_log' if log else ''
    points = _points(m1s, deltas, ctaus)
    colors = ptools.cms_colors(len(points))
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, (m1, delta, ctau, samp) in enumerate(points):
        for which, ls in [('leading', '-'), ('subleading', '--')]:
            h = s_hists[f'gen_{which}_ele_ecal_dr_nearest_alllpt{suffix}'][{'samp': samp, 'cut': cut}]
            vals, errs = _unit_area(h)
            if vals is None:
                print(f"Empty ECAL dR hist ({which}, {samp}, {cut}); skipping")
                continue
            hep.histplot(vals, h.axes[0].edges, yerr=errs, histtype='step', linewidth=2,
                         color=colors[i], ls=ls,
                         label=_point_label(m1, delta, ctau) if which == 'leading' else None, ax=ax)
            drawn = True
    if not drawn:
        print(f"No ECAL dR entries for scan {tag}; no plot")
        plt.close(fig)
        return
    # linestyle key
    ax.plot([], [], color='black', ls='-',  lw=2, label='Leading')
    ax.plot([], [], color='black', ls='--', lw=2, label='Subleading')
    _finish(fig, ax, r'$\Delta R_{ECAL}$(gen e, nearest low-$p_T$ e)', 'Fraction of electrons',
            f'{ECAL_DR_TITLE}\n{_slice_title(m1s, deltas, ctaus)}',
            f'hist_{sel_label}_gen-ele-ecal-dr-nearest-alllpt{suffix.replace("_", "-")}_{cut}_{tag}.png',
            logx=log, logy=log, legend_kw={'fontsize': 20})


def plot_pt_asym(m1s, deltas, ctaus, tag):
    points = _points(m1s, deltas, ctaus)
    colors = ptools.cms_colors(len(points))
    fig, ax = ptools.new_fig(year)
    drawn = False
    for i, (m1, delta, ctau, samp) in enumerate(points):
        h = s_hists['gen_ele_pt_asym'][{'samp': samp, 'cut': cut}]
        vals, errs = _unit_area(h)
        if vals is None:
            print(f"Empty pT asymmetry hist ({samp}, {cut}); skipping")
            continue
        hep.histplot(vals, h.axes[0].edges, yerr=errs, histtype='step', linewidth=2,
                     color=colors[i], label=_point_label(m1, delta, ctau), ax=ax)
        drawn = True
    if not drawn:
        print(f"No pT asymmetry entries for scan {tag}; no plot")
        plt.close(fig)
        return
    _finish(fig, ax, h.axes[0].label, 'Fraction of events',
            f'{PT_ASYM_TITLE}\n{_slice_title(m1s, deltas, ctaus)}',
            f'hist_{sel_label}_gen-ele-pt-asym_{cut}_{tag}.png',
            legend_kw={'fontsize': 20})


# ---- LOAD ----
s_hists = util.load(saved_signal_hists)[0]
s_pts = utils.get_signal_point_dict(s_hists)

# ---- PLOT ----
for m1s, deltas, ctaus, tag in SCANS:
    plot_ecal_dr(m1s, deltas, ctaus, tag, log=False)
    plot_ecal_dr(m1s, deltas, ctaus, tag, log=True)
    plot_pt_asym(m1s, deltas, ctaus, tag)
