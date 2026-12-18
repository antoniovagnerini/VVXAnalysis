"""Slide plots for v5 (no-HT XGBoost BDT) vs v4 (deployed TMVA BDT): pre-fit SR BDT score from the two cards
(dR(l,gamma)>0.05, 4-region dyC weights, card binning), stacked background + signal at mu=1, data/(B+S) panel.
usage: python3 v5_slide_plots.py <outdir>   -> vzg_v5_prefit.{pdf,png}"""
import sys, numpy as np, uproot, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]
D = '/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo/vzg_dRcut/'
CARDS = (('v4: deployed BDT (TMVA, with $H_T$)', D + 'SR2P_dr005_sbmerge_dyC.root'),
         ('v5: retrained BDT (XGBoost, no $H_T$)', D + 'SR2P_dr005_sbmerge_dyC_v5.root'))
# colours as in the AN-25-026 style plots (kin_plots.py, bdt_wp_compare.py): tt #0000ff, Z-gamma #ffcc00, DY #3399ff, signal #ff0000
PROC = (('ZGToLLG', r'Z$\gamma$', '#ffcc00'), ('DYJetsToLL_M50', 'DY', '#3399ff'), ('TTTo2L2Nu', r't$\bar{\rm t}$', '#0000ff'),
        ('VZG', r'VZ$\gamma$ ($\mu=1$)', '#ff0000'))
YMAX = 0.0
for _, fn in CARDS:
    _f = uproot.open(fn); YMAX = max(YMAX, float((sum(_f['BDTScore/' + p].values() for p, _, _ in PROC)).max()), float(_f['BDTScore/data_obs'].values().max()))
YMAX *= 1.30
fig, axs = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True, gridspec_kw=dict(height_ratios=(3, 1.3), hspace=0.05, wspace=0.22))
for j, (lab, fn) in enumerate(CARDS):
    f = uproot.open(fn); E = f['BDTScore/data_obs'].axis().edges(); c = 0.5 * (E[1:] + E[:-1])
    d = f['BDTScore/data_obs'].values(); H = {p: f['BDTScore/' + p].values() for p, _, _ in PROC}
    tot = sum(H.values()); b = tot - H['VZG']
    ax, rx = axs[0, j], axs[1, j]; bot = np.zeros_like(tot)
    for p, n, col in PROC:
        ax.stairs(bot + H[p], E, baseline=bot, fill=True, color=col, label=n); bot = bot + H[p]
    ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=3.5, label='data')
    ax.set_ylim(0, YMAX); ax.set_ylabel('events / bin')
    ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, va='bottom')
    ax.text(1.0, 1.01, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom')
    ax.text(0.03, 0.95, lab + '\nwp80, $\\Delta R(\\ell,\\gamma)>0.05$, pre-fit', transform=ax.transAxes, va='top', fontsize=9)
    if j == 0: ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.82), frameon=False, fontsize=8.5, ncol=2)
    rx.errorbar(c, d / tot, yerr=np.sqrt(d) / tot, fmt='ko', ms=3.5)
    rx.stairs(b / tot, E, color='#ff0000', ls='--', lw=1, label='B only / (B+S)')
    rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.75, 1.35); rx.set_ylabel('data / (B+S)'); rx.set_xlabel('BDT score'); rx.set_xlim(-1, 1)
    if j == 0: rx.legend(loc='upper left', frameon=False, fontsize=8)
    ex = d[15:].sum() - tot[15:].sum()
    print(f'{lab}: data {d.sum():.0f} B {b.sum():.1f} S {H["VZG"].sum():.1f} | bins 15-19: data {d[15:].sum():.0f} B {b[15:].sum():.1f} '
          f'S {H["VZG"][15:].sum():.1f} (data-B-S) {ex:+.1f} = {ex / H["VZG"][15:].sum():+.2f} S | S/B bin 19 {100 * H["VZG"][19] / b[19]:.1f}%')
fig.savefig(f'{out}/vzg_v5_prefit.pdf', bbox_inches='tight'); fig.savefig(f'{out}/vzg_v5_prefit.png', dpi=110, bbox_inches='tight')
