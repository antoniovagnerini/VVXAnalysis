"""Unblinded pre-fit SR BDT-score stacks (wp80) for the reweighting versions, from the card templates:
v1 published weights, v2 6-region weights (main card), v3 6 regions + dR(l,gamma)>0.05, v4 4 regions (DY grouping C) + dR cut,
v4bis = v4 + Zgamma BDT-shape correction. Last panel: data/(B+S) of all versions.  usage: python3 plot_sr_versions.py <outdir>"""
import sys, uproot, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
hep.style.use(hep.style.CMS); out = sys.argv[1]; D = '/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo/'
V = [('v1', 'wp80, published weights', 'vzg_allshape_wp80/SR2P_dysmooth.root', '#7f7f7f'),
     ('v2', '6-region weights (main card)', 'vzg_allshape_wp80rw6/SR2P_dysmooth_thso_rwm.root', '#5790fc'),
     ('v3', r'6 regions + $\Delta R(\ell,\gamma)>0.05$', 'vzg_dRcut/SR2P_dr005.root', '#e42536'),
     ('v4', r'4 regions + $\Delta R(\ell,\gamma)>0.05$', 'vzg_dRcut/SR2P_dr005_sbmerge_dyC.root', '#f89c20'),
     ('v4bis', r'v4 + Z$\gamma$ BDT-shape corr.', 'vzg_dRcut/SR2P_drC_sbmerge_dyC.root', '#964a8b')]
COL = {'TTTo2L2Nu': '#0000ff', 'ZGToLLG': '#ffcc00', 'DYJetsToLL_M50': '#3399ff'}
LAB = {'TTTo2L2Nu': r't$\bar{t}\to2\ell2\nu$', 'ZGToLLG': r'Z$\gamma$', 'DYJetsToLL_M50': 'Drell-Yan'}
fig = plt.figure(figsize=(27, 17)); gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.22)
R = {}
for k, (tag, title, fn, col) in enumerate(V + [(None, None, None, None)]):
    if tag is None:   # summary panel: data/(B+S) of all versions, full panel height
        rx = fig.add_subplot(gs[k // 3, k % 3])
        for j, (t, ti, _, c) in enumerate(V):
            e, r, er = R[t]; cc = 0.5*(e[1:] + e[:-1]); rx.errorbar(cc + (j - 2)*0.012, r, yerr=er, fmt='o', ms=6, color=c, label=f'{t}: {ti}')
        rx.axhline(1, color='k', ls='--', lw=1); rx.set_ylim(0.7, 1.4); rx.set_xlim(-1, 1); rx.set_xlabel('BDT score'); rx.set_ylabel('Data / (B+S)')
        rx.axvspan(0.67, 1, color='0.92', zorder=0); rx.legend(loc='upper left', frameon=False, fontsize=14, ncol=1)
        hep.cms.text('Internal', ax=rx, fontsize=20); rx.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=rx.transAxes, ha='right', va='bottom', fontsize=16)
        continue
    sub = gs[k // 3, k % 3].subgridspec(2, 1, height_ratios=(3, 1), hspace=0.05)
    ax, rx = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    f = uproot.open(D + fn)['BDTScore']; e = f['data_obs'].axis().edges(); d = f['data_obs'].values()
    B = {p: f[p].values() for p in COL}; VB = sum(f[p].variances() for p in COL); S = f['VZG'].values()
    tot = sum(B.values()) + S
    hep.histplot([B[p] for p in COL], e, stack=True, histtype='fill', color=[COL[p] for p in COL], label=[LAB[p] for p in COL], ax=ax)
    hep.histplot(S, e, histtype='fill', facecolor='none', edgecolor='#e42536', hatch='////', label=r'VZ$\gamma$ ($\mu$=1)', ax=ax)
    err = np.sqrt(VB + f['VZG'].variances())
    ax.stairs(tot + err, e, baseline=tot - err, fill=True, facecolor='none', edgecolor='0.5', hatch='////', lw=0, label='MC stat.')
    cc = 0.5*(e[1:] + e[:-1]); ax.errorbar(cc, d, yerr=np.sqrt(d), fmt='o', color='k', ms=5, label='Data')
    ax.set_yscale('log'); ax.set_ylim(5, 3e5); ax.set_xlim(-1, 1); ax.set_xticklabels([]); ax.set_ylabel('Events / bin')
    ax.axvspan(0.67, 1, color='0.95', zorder=0)
    g = lambda a, b: d[a:b].sum()/tot[a:b].sum()
    ax.text(0.98, 0.97, f'{tag}: {title}\nbins 15-19: data/(B+S) = {g(15, 20):.3f}\nbins 18-19: data/(B+S) = {g(18, 20):.3f}', transform=ax.transAxes, ha='right', va='top', fontsize=15)
    if k == 0: ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), ncol=2, fontsize=13, frameon=False)
    hep.cms.text('Internal', ax=ax, fontsize=20); ax.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom', fontsize=16)
    r, er = d/tot, np.sqrt(d)/tot; R[tag] = (e, r, er)
    rx.errorbar(cc, r, yerr=er, fmt='o', color='k', ms=5)
    rx.stairs(1 + err/tot, e, baseline=1 - err/tot, fill=True, facecolor='none', edgecolor='0.5', hatch='////', lw=0)
    rx.axhline(1, color='k', ls='--', lw=1); rx.set_ylim(0.65, 1.35); rx.set_xlim(-1, 1); rx.set_xlabel('BDT score'); rx.set_ylabel('Data / (B+S)', fontsize=18)
    print(f'{tag:6s} data {d.sum():7.0f}  B {sum(B.values()).sum():8.1f}  S {S.sum():6.1f}  data/(B+S) all {d.sum()/tot.sum():.3f}  15-19 {g(15,20):.3f}  18-19 {g(18,20):.3f}  '
          + f'shape chi2/19 {np.sum((d - tot*d.sum()/tot.sum())**2/np.maximum(d, 1)):.0f}  DY {B["DYJetsToLL_M50"].sum():.0f} ZG {B["ZGToLLG"].sum():.0f} TT {B["TTTo2L2Nu"].sum():.0f}')
fig.savefig(f'{out}/vzg_sr_versions.pdf', bbox_inches='tight'); fig.savefig(f'{out}/vzg_sr_versions.png', dpi=60, bbox_inches='tight')
