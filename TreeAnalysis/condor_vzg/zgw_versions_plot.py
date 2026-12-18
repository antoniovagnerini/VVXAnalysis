"""Zgamma weights vs reco pT(Z) per n_jets for all versions: published (effective = w1/w0 Zgamma MC in the wp80 SR, fills, no cut),
6-region fit without the cut (v2, main result), 6-region fit with min dR(l,gamma) > 0.05 (v3), 4-region fit (SBlo+SBhi merged, DY grouping C).
usage: python3 zgw_versions_plot.py <outdir>"""
import sys, io, contextlib, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
hep.style.use(hep.style.CMS); out = sys.argv[1]
T = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/'
def merge(x):
    x = x.reshape(x.shape[:-1] + (11, 4)); x = np.concatenate([x[..., :9, :], x[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return x.reshape(x.shape[:-2] + (40,))
H = L.load()
w0 = sum(merge(H[('T', 'SR', z, 'w0')]['ZG'][0].sum(0)) for z in ('on', 'off'))
w1 = sum(merge(H[('T', 'SR', z, 'w1')]['ZG'][0].sum(0)) for z in ('on', 'off'))
v0 = sum(merge(H[('T', 'SR', z, 'w0')]['ZG'][1].sum(0)) for z in ('on', 'off'))
pub = np.where(w0 > 0, w1 / np.maximum(w0, 1e-12), np.nan)
# >=4 jets: combine 4 and >=5 for the published effective weight (the fits share one weight there)
w0g, w1g = w0.reshape(10, 4), w1.reshape(10, 4)
pub4 = (w1g[:, 2] + w1g[:, 3]) / np.maximum(w0g[:, 2] + w0g[:, 3], 1e-12)
V = [('published (AN-25-026), effective', None, '#7f7f7f', 'o'),
     ('6 regions, no cut (v2, main result)', T + 'results_rw/rwfit/weights6_nosig.npz', '#5790fc', 's'),
     (r'6 regions, $\Delta R(\ell,\gamma)>0.05$ (v3)', T + 'results_rwt/analysis/weights6cut_dr005.npz', '#e42536', '^'),
     (r'4 regions (SB merged), $\Delta R>0.05$', T + 'results_rwt/analysis/weights6cut_dr005_sbmerge_dyC.npz', '#f89c20', 'D')]
PT = np.array([0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 650.]); cen = 0.5 * (PT[1:] + PT[:-1]); hw = 0.5 * (PT[1:] - PT[:-1])
fig, axs = plt.subplots(1, 3, figsize=(24, 8), sharey=True)
for jj, (ax, tl) in enumerate(zip(axs, (r'$n_{\rm jets}=2$', r'$n_{\rm jets}=3$', r'$n_{\rm jets}\geq4$'))):
    for k, (lab, fn, col, mk) in enumerate(V):
        off = np.exp((k - 1.5) * 0.035)
        if fn is None:
            y = pub.reshape(10, 4)[:, jj] if jj < 2 else pub4; e = np.zeros(10)
            ax.plot(cen * off, y, mk, color=col, ms=9, mfc='none', mew=2, label=lab)
            continue
        W = np.load(fn); y, e = W['wzg'].reshape(10, 4)[:, jj], W['ezg'].reshape(10, 4)[:, jj]
        if jj < 2:
            ax.errorbar(cen * off, y, yerr=e, fmt=mk, ms=8, color=col, lw=1.6, label=lab)
        else:
            for a, b in ((0, 3), (3, 6), (6, 10)):
                ax.fill_between([PT[a] * off, PT[b] * off], y[a] - e[a], y[a] + e[a], color=col, alpha=0.18, lw=0)
                ax.plot([PT[a] * off, PT[b] * off], [y[a], y[a]], color=col, lw=2.4, label=lab if a == 0 else None)
    ax.axhline(1, color='k', ls='--', lw=1); ax.set_xscale('log'); ax.set_xlim(10, 650)
    ax.set_xticks([10, 25, 50, 100, 200, 300, 650]); ax.set_xticklabels(['10', '25', '50', '100', '200', '300', '650'])
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]'); ax.text(0.5, 0.93, tl, transform=ax.transAxes, ha='center', fontsize=22)
    ax.set_ylim(0, 3.2); hep.cms.text('Internal', ax=ax, fontsize=20)
    if jj == 2: ax.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom', fontsize=17)
axs[0].set_ylabel(r'Z$\gamma$ weight')
axs[0].text(0.03, 0.03, '0-25 GeV bin drawn from 10 GeV (log scale)', transform=axs[0].transAxes, fontsize=12, color='grey')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=17, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f'{out}/vzg_zgw_versions.pdf', bbox_inches='tight'); fig.savefig(f'{out}/vzg_zgw_versions.png', dpi=80, bbox_inches='tight')
for lab, fn, _, _ in V:
    if fn is None: y = np.concatenate([pub.reshape(10, 4)[:, :2].mean(0), [np.nanmean(pub4)]])
    else: W = np.load(fn)['wzg'].reshape(10, 4); y = np.array([W[:, 0].mean(), W[:, 1].mean(), W[:, 2].mean()])
    print(f'{lab:45s} mean over pT bins  2j {y[0]:.2f}  3j {y[1]:.2f}  >=4j {y[2]:.2f}')
