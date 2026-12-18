"""DY and Zgamma weights vs reco pT(Z), one colour per n_jets: v3 (min dR(l,gamma) > 0.05, refitted) as filled markers,
v2 (6-region, no cut) as open markers. usage: python3 rwv3_weight_plots.py <out prefix>"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
hep.style.use(hep.style.CMS)
T = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/'
V2 = np.load(T + 'results_rw/rwfit/weights6_nosig.npz'); V3 = np.load(T + 'results_rwt/analysis/weights6cut_dr005.npz')
PT = np.array([0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 650.]); cen = 0.5*(PT[1:] + PT[:-1]); cen[0] = 17.5; hw = 0.5*(PT[1:] - PT[:-1])
NJC = ['#5790fc', '#f89c20', '#e42536', '#964a8b']; NJL = [r'$n_{\rm jets}=2$', r'$n_{\rm jets}=3$', r'$n_{\rm jets}=4$', r'$n_{\rm jets}\geq5$']
fig, axs = plt.subplots(1, 2, figsize=(22, 8.5)); fig.subplots_adjust(wspace=0.18)
for ax, key, ekey, title, grp in ((axs[0], 'wdy', 'edy', 'Drell-Yan', False), (axs[1], 'wzg', 'ezg', r'Z$\gamma$', True)):
    for V, filled, tag in ((V2, False, 'v2'), (V3, True, 'v3')):
        w, e = V[key].reshape(10, 4), V[ekey].reshape(10, 4)
        js = range(4) if not grp else range(2)
        for j in js:
            off = 1 + ((j - 1.5) if not grp else (j - 0.5))*0.035 + (0.012 if filled else -0.012)
            ax.errorbar(cen*off, w[:, j], yerr=e[:, j], fmt='o' if filled else 'o', ms=8 if filled else 7,
                        mfc=NJC[j] if filled else 'white', mec=NJC[j], color=NJC[j], lw=1.8 if filled else 1.0, alpha=1 if filled else 0.6,
                        label=f'{NJL[j]} ({tag})')
        if grp:
            for a0, b0 in ((0, 3), (3, 6), (6, 10)):
                v, ev = w[a0, 2], e[a0, 2]
                if filled: ax.fill_between([PT[a0] if a0 else 10, PT[b0]], v - ev, v + ev, color=NJC[2], alpha=0.25, lw=0)
                ax.plot([PT[a0] if a0 else 10, PT[b0]], [v, v], color=NJC[2], lw=2.4 if filled else 1.4, ls='-' if filled else '--',
                        label=(r'$n_{\rm jets}\geq4$, grouped' + f' ({tag})') if a0 == 0 else None)
    ax.axhline(1, color='k', ls=':', lw=1)
    ax.set_xscale('log'); ax.set_xlim(10, 650); ax.set_xticks([10, 25, 50, 100, 200, 300, 650]); ax.set_xticklabels(['10', '25', '50', '100', '200', '300', '650'])
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]'); ax.set_ylabel(f'{title} weight'); ax.set_ylim(0, 3.4 if not grp else 3.4)
    ax.legend(loc='upper left', frameon=False, fontsize=14, ncol=2)
    hep.cms.text('Internal', ax=ax, fontsize=20); ax.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom', fontsize=17)
axs[0].text(0.98, 0.04, f'DY scale in CR2P_1F: v2 {float(V2["a"][0]):.2f}, v3 {float(V3["a"][0]):.2f} $\\pm$ 0.13\nopen: v2 (no cut)   filled: v3 ($\\Delta R(\\ell,\\gamma)$ > 0.05)',
            transform=axs[0].transAxes, ha='right', va='bottom', fontsize=15)
axs[1].text(0.98, 0.04, 'first bin (0-25 GeV) drawn at 17.5 GeV', transform=axs[1].transAxes, ha='right', va='bottom', fontsize=13, color='grey')
fig.savefig(sys.argv[1] + '.pdf', bbox_inches='tight'); fig.savefig(sys.argv[1] + '.png', dpi=80, bbox_inches='tight'); print('saved')
