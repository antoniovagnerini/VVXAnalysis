"""DY and Zgamma weights vs reco pT(Z), one colour per n_jets: new 4-region fit (dR(l,gamma)>0.05, DY grouping C) as filled markers,
published AN weights as open markers. The published weights depend on the generator Z pT only (no n_jets dependence); they are shown
as their effective average in each (reco pT(Z), n_jets) bin, computed from the simulated events (wp80 and VR photons, dR(l,gamma)>0.05).
Same style as rwv3_weight_plots.py.  usage: python3 rwv4_pub_weight_plots.py <out prefix>"""
import sys, io, contextlib, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
V4 = np.load(R.T + '/results_rwt/analysis/weights6cut_dr005_sbmerge_dyC.npz')
with contextlib.redirect_stdout(io.StringIO()):
    a = R.load()
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); keep = a['dRlg_min'] > 0.05; w0 = a['w'].astype(float); rw = a['rw'].astype(float)
PUB = {}
for key, p in (('wdy', 'DY'), ('wzg', 'ZG')):
    m = (a['proc'] == p) & keep & (w0 > 0)
    num = np.bincount(ix[m], w0[m] * rw[m], 40); den = np.bincount(ix[m], w0[m], 40)
    PUB[key] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).reshape(10, 4)
PT = np.array([0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 650.]); cen = 0.5*(PT[1:] + PT[:-1]); cen[0] = 17.5
NJC = ['#5790fc', '#f89c20', '#e42536', '#964a8b']; NJL = [r'$n_{\rm jets}=2$', r'$n_{\rm jets}=3$', r'$n_{\rm jets}=4$', r'$n_{\rm jets}\geq5$']
fig, axs = plt.subplots(1, 2, figsize=(22, 8.5)); fig.subplots_adjust(wspace=0.18)
for ax, key, ekey, title, grp in ((axs[0], 'wdy', 'edy', 'Drell-Yan', False), (axs[1], 'wzg', 'ezg', r'Z$\gamma$', True)):
    # published (open markers, all n_jets, no uncertainty shown)
    for j in range(4):
        off = 1 + (j - 1.5)*0.035 - 0.012
        ax.plot(cen*off, PUB[key][:, j], 'o', ms=7, mfc='white', mec=NJC[j], alpha=0.8, label=f'{NJL[j]} (published)')
    # new 4-region fit (filled)
    w, e = V4[key].reshape(10, 4), V4[ekey].reshape(10, 4)
    for j in (range(4) if not grp else range(2)):
        off = 1 + ((j - 1.5) if not grp else (j - 0.5))*0.035 + 0.012
        ax.errorbar(cen*off, w[:, j], yerr=e[:, j], fmt='o', ms=8, color=NJC[j], lw=1.8, label=f'{NJL[j]} (4 regions)')
    if grp:
        for a0, b0 in ((0, 3), (3, 6), (6, 10)):
            v, ev = w[a0, 2], e[a0, 2]
            ax.fill_between([PT[a0] if a0 else 10, PT[b0]], v - ev, v + ev, color=NJC[2], alpha=0.25, lw=0)
            ax.plot([PT[a0] if a0 else 10, PT[b0]], [v, v], color=NJC[2], lw=2.4, label=r'$n_{\rm jets}\geq4$, grouped (4 regions)' if a0 == 0 else None)
    ax.axhline(1, color='k', ls=':', lw=1)
    ax.set_xscale('log'); ax.set_xlim(10, 650); ax.set_xticks([10, 25, 50, 100, 200, 300, 650]); ax.set_xticklabels(['10', '25', '50', '100', '200', '300', '650'])
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]'); ax.set_ylabel(f'{title} weight'); ax.set_ylim(0, 3.4)
    ax.legend(loc='upper left', frameon=False, fontsize=13, ncol=2)
    hep.cms.text('Internal', ax=ax, fontsize=20); ax.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom', fontsize=17)
axs[0].text(0.98, 0.04, f'DY scale in CR2P_1F (4 regions): {float(V4["a"][0]):.2f}\nopen: published (gen. Z $p_{{\\rm T}}$ only, per-bin average)   filled: 4-region fit',
            transform=axs[0].transAxes, ha='right', va='bottom', fontsize=14)
axs[1].text(0.98, 0.04, 'first bin (0-25 GeV) drawn at 17.5 GeV', transform=axs[1].transAxes, ha='right', va='bottom', fontsize=13, color='grey')
fig.savefig(sys.argv[1] + '.pdf', bbox_inches='tight'); fig.savefig(sys.argv[1] + '.png', dpi=80, bbox_inches='tight'); print('saved')
