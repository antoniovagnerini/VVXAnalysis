#!/usr/bin/env python3
"""VZgamma SR: data/MC of kinematic variables in three BDT ranges (study, wt_flav build).

Input: <results>/Run2/VZGAnalyzer_SR2P/{DYJetsToLL_M50,ZGToLLG,TTTo2L2Nu,VZG,data_obs}.root
       histograms KIN_<var>_<all|hi|top>, filled next to SYS_BDTScore_central with the card weight
       (all = full SR, hi = BDT > 0.67 = card bins 15-19, top = BDT > 0.88 = bins 18-19)
Output: <results>/plots_kin/KIN_<var>_<range>.pdf|png and kin_summary.txt
        (per variable and range: data/MC, chi2/ndf with data and MC stat., slope of data/MC vs bin)
Usage:  python3 condor_vzg/kin_plots.py [results_kin]   (from TreeAnalysis/)
"""
import os
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

hep.style.use(hep.style.CMS)
R = sys.argv[1] if len(sys.argv) > 1 else 'results_kin'
IN = R + '/Run2/VZGAnalyzer_SR2P/%s.root'
OUT = R + '/plots_kin'
os.makedirs(OUT, exist_ok=True)
LUMI = 138
# colours and stacking order as in AN-25-026 (bottom to top: VZgamma, ttbar, Zgamma, Drell-Yan)
BKG = [('TTTo2L2Nu', r't$\bar{t}\to2\ell2\nu$', '#0000ff'), ('ZGToLLG', r'Z$\gamma$', '#ffcc00'), ('DYJetsToLL_M50', 'Drell-Yan', '#3399ff')]
SIG = ('VZG', r'VZ$\gamma$ ($\mu$=1)', '#ff0000')
RANGES = {'all': 'full SR', 'hi': 'BDT > 0.67 (bins 15-19)', 'top': 'BDT > 0.88 (bins 18-19)'}
VARS = {
    'ptGamma': r'photon $p_{\rm T}$ [GeV]', 'etaGamma': r'photon $\eta$', 'PhMVA': 'photon ID MVA',
    'mjj': r'$m_{jj}$ [GeV]', 'ptjj': r'$p_{\rm T}^{jj}$ [GeV]', 'ptJ0': r'leading jet $p_{\rm T}$ [GeV]',
    'ptJ1': r'subleading jet $p_{\rm T}$ [GeV]', 'etaJ0': r'leading jet $\eta$', 'etaJ1': r'subleading jet $\eta$',
    'girthJ0': 'leading jet girth', 'girthJ1': 'subleading jet girth', 'qvgJ0': 'leading jet DeepJet q/(q+g)',
    'qvgJ1': 'subleading jet DeepJet q/(q+g)', 'btagJ0': 'leading jet DeepJet b', 'btagJ1': 'subleading jet DeepJet b',
    'dRJ0G': r'$\Delta R$(j$_0$,$\gamma$)', 'dRJ1G': r'$\Delta R$(j$_1$,$\gamma$)', 'dRJJ': r'$\Delta R$(j$_0$,j$_1$)',
    'dRminLG': r'min $\Delta R$($\ell$,$\gamma$)', 'dPhiZG': r'$\Delta\phi$(Z,$\gamma$)', 'mll': r'$m_{\ell\ell}$ [GeV]',
    'ptZ': r'$p_{\rm T}^{\rm Z}$ [GeV]', 'mllG': r'$m_{\ell\ell\gamma}$ [GeV]', 'mjjG': r'$m_{jj\gamma}$ [GeV]',
    'ptlljjG': r'$p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', 'mlljjG': r'$m(\ell\ell jj\gamma)$ [GeV]',
    'MET': r'$p_{\rm T}^{\rm miss}$ [GeV]', 'nJets': 'number of jets'}

files = {s: uproot.open(IN % s) for s in [b[0] for b in BKG] + [SIG[0], 'data_obs']}


def get(sample, name):
    h = files[sample][name]
    return h.values(flow=False).astype(float), h.variances(flow=False).astype(float), h.axis().edges()


lines = ['%-9s %-5s %9s %9s %7s %9s %9s' % ('var', 'range', 'data', 'MC', 'dat/MC', 'chi2/ndf', 'slope')]
for var, xlabel in VARS.items():
    for rng, rlab in RANGES.items():
        name = 'KIN_%s_%s' % (var, rng)
        comps = [get(s, name) for s, _, _ in BKG]
        edges = comps[0][2]
        sig = get(SIG[0], name)
        dv = get('data_obs', name)[0]
        mc = sum(c[0] for c in comps) + sig[0]
        mcvar = sum(c[1] for c in comps) + sig[1]

        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={'height_ratios': (3, 1)}, sharex=True)
        base = sig[0].copy()   # signal at the bottom, red hatched as in the AN
        ax.stairs(base, edges, baseline=0, fill=True, facecolor='white', edgecolor=SIG[2], hatch='////', linewidth=1.5, label=SIG[1])
        for (s_, lab, col), cmp in zip(BKG, comps):
            ax.stairs(base + cmp[0], edges, baseline=base, fill=True, color=col, label=lab)
            base = base + cmp[0]
        hh, ll = ax.get_legend_handles_labels()
        ax.stairs(mc + np.sqrt(mcvar), edges, baseline=mc - np.sqrt(mcvar), fill=True, color='none',
                  hatch='///', edgecolor='grey', linewidth=0, label='MC stat.')
        c = 0.5 * (edges[1:] + edges[:-1])
        ax.errorbar(c, dv, yerr=np.sqrt(dv), fmt='ko', label='Data')
        ax.set_ylabel('Events / bin')
        ax.set_ylim(0, 1.5 * max(mc.max(), (dv + np.sqrt(dv)).max()))
        hh, ll = ax.get_legend_handles_labels()   # legend order as in the AN: VZgamma, DY, Zgamma, ttbar, unc., data
        order = [ll.index(x) for x in [SIG[1], 'Drell-Yan', r'Z$\gamma$', BKG[0][1], 'MC stat.', 'Data']]
        ax.legend([hh[i] for i in order], [ll[i] for i in order], fontsize=15, ncol=2, loc='upper right', title=rlab, title_fontsize=15)
        hep.cms.label('Private work', data=True, lumi=LUMI, com=13, ax=ax, loc=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            rat = np.where(mc > 0, dv / mc, np.nan)
            rerr = np.where(mc > 0, np.sqrt(dv) / mc, np.nan)
            mrel = np.where(mc > 0, np.sqrt(mcvar) / mc, 0)
        rax.stairs(1 + mrel, edges, baseline=1 - mrel, fill=True, color='none', hatch='///', edgecolor='grey', linewidth=0)
        rax.errorbar(c, rat, yerr=rerr, fmt='ko')
        rax.axhline(1, color='k', lw=1)
        rax.set_ylim(0.4, 1.6); rax.set_ylabel('Data / MC'); rax.set_xlabel(xlabel)
        fig.savefig('%s/%s.pdf' % (OUT, name)); fig.savefig('%s/%s.png' % (OUT, name), dpi=80)
        plt.close(fig)

        # summary: bins with MC > 1 event; chi2 with data + MC stat; slope of data/MC vs bin position (weighted fit)
        ok = mc > 1
        chi2 = np.sum((dv[ok] - mc[ok]) ** 2 / (np.maximum(dv[ok], 1) + mcvar[ok]))
        ndf = int(ok.sum())
        x = (c[ok] - c[ok].min()) / max(c[ok].max() - c[ok].min(), 1e-9)   # bin position 0..1
        w = 1 / (rerr[ok] ** 2 + mrel[ok] ** 2 + 1e-12)
        slope = np.polyfit(x, rat[ok], 1, w=np.sqrt(w))[0] if ndf > 2 else np.nan
        lines.append('%-9s %-5s %9.1f %9.1f %7.3f %9.2f %+9.3f' % (var, rng, dv.sum(), mc.sum(), dv.sum() / mc.sum(), chi2 / max(ndf, 1), slope))

open(OUT + '/kin_summary.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('plots in', OUT)
