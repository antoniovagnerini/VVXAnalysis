#!/usr/bin/env python3
"""Pre-fit BDT score in the VZgamma SR with photon MVA wp90 (card f5 inputs) and wp80 (f9 inputs), side by side.
Card weights, signal at mu=1, MC stat. band. Usage: python3 condor_vzg/bdt_wp_compare.py <out prefix>  (from TreeAnalysis/)"""
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

hep.style.use(hep.style.CMS)
OUT = sys.argv[1]
BKG = [('TTTo2L2Nu', r't$\bar{t}\to2\ell2\nu$', '#0000ff'), ('ZGToLLG', r'Z$\gamma$', '#ffcc00'), ('DYJetsToLL_M50', 'Drell-Yan', '#3399ff')]
SIG = ('VZG', r'VZ$\gamma$ ($\mu$=1)', '#ff0000')
SETS = [('results_step1', 'photon MVA wp90'), ('results_wp80', 'photon MVA wp80')]
fig, axes = plt.subplots(2, 2, figsize=(20, 10), gridspec_kw={'height_ratios': (3, 1)}, sharex=True)
for col, (R, lab) in enumerate(SETS):
    get = lambda s: uproot.open(f'{R}/Run2/VZGAnalyzer_SR2P/{s}.root')['SYS_BDTScore_central']
    h = get(SIG[0]); edges = h.axis().edges(); sig, sigv = h.values(), h.variances()
    comps = [(get(s).values(), get(s).variances()) for s, _, _ in BKG]
    d = get('data_obs').values()
    mc = sig + sum(c[0] for c in comps); mcv = sigv + sum(c[1] for c in comps)
    ax, rax = axes[0, col], axes[1, col]
    base = sig.copy()
    ax.stairs(base, edges, baseline=1e-3, fill=True, facecolor='white', edgecolor=SIG[2], hatch='////', linewidth=1.5, label=SIG[1])
    for (s, l, c), (v, _) in zip(BKG, comps):
        ax.stairs(base + v, edges, baseline=base, fill=True, color=c, label=l); base = base + v
    ax.stairs(mc + np.sqrt(mcv), edges, baseline=mc - np.sqrt(mcv), fill=True, color='none', hatch='///', edgecolor='grey', linewidth=0, label='MC stat.')
    c = 0.5 * (edges[1:] + edges[:-1])
    ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', label='Data')
    ax.set_yscale('log'); ax.set_ylim(5, 3e5); ax.set_ylabel('Events / bin')
    ax.axvspan(edges[15], edges[-1], color='grey', alpha=0.08)
    hh, ll = ax.get_legend_handles_labels()
    order = [ll.index(x) for x in [SIG[1], 'Drell-Yan', r'Z$\gamma$', BKG[0][1], 'MC stat.', 'Data']]
    t = (f'{lab}\nbins 15-19: data/(B+S) = {d[15:].sum()/mc[15:].sum():.3f}\n'
         f'bins 18-19: data/(B+S) = {d[18:].sum()/mc[18:].sum():.3f}')
    ax.legend([hh[i] for i in order], [ll[i] for i in order], fontsize=14, ncol=2, loc='upper right', title=t, title_fontsize=14)
    hep.cms.label('Internal', data=True, lumi=138, com=13, ax=ax, loc=0)
    rat = d / mc; rerr = np.sqrt(d) / mc
    rax.errorbar(c, rat, yerr=rerr, fmt='ko')
    rax.stairs(1 + np.sqrt(mcv) / mc, edges, baseline=1 - np.sqrt(mcv) / mc, fill=True, color='none', hatch='///', edgecolor='grey', linewidth=0)
    rax.axhline(1, color='k', ls='--', lw=1); rax.set_ylim(0.6, 1.4)
    rax.set_ylabel('Data / (B+S)', fontsize=18); rax.set_xlabel('BDT score')
    print(lab, 'total d/(b+s) %.3f' % (d.sum() / mc.sum()), 'bins15-19 %.3f' % (d[15:].sum() / mc[15:].sum()), 'bins18-19 %.3f' % (d[18:].sum() / mc[18:].sum()))
plt.tight_layout()
plt.savefig(OUT + '.pdf'); plt.savefig(OUT + '.png', dpi=80)
print('saved', OUT)
