"""Data/MC vs photon MVA in BDT-score ranges (SR photons passing wp90). Usage: python3 abcd_ratio.py results_abcd"""
import pickle, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mplhep as hep
plt.style.use(hep.style.CMS)
base = sys.argv[1]
d = pickle.load(open(f'{base}/abcd_merged.pkl', 'rb'))
def get(det, truth):
    v = None
    for (a, c, dd, p, t), (vals, var, x, y) in d.items():
        if a != 'mvaBDT' or c != 'P' or dd != det or t != truth: continue
        v = vals.copy() if v is None else v + vals; xe = x
    return v, xe
G = {'EB': [-0.05, 0.3, 0.6, 0.8, 0.9, 1.0], 'EE': [-0.3, 0.2, 0.5, 0.8, 1.0]}
R = [(r'BDT $<0.33$', slice(0, 11), '#999999'), ('BDT 0.33–0.67', slice(11, 15), '#3399ff'),
     (r'BDT $>0.67$', slice(15, 20), '#ff9900'), (r'BDT $>0.88$', slice(18, 20), '#ff0000')]
fig, axs = plt.subplots(1, 2, figsize=(20, 8))
for ax, (det, g) in zip(axs, G.items()):
    D, xe = get(det, 'data'); P, _ = get(det, 'prompt'); F, _ = get(det, 'fake')
    reb = lambda v, sl: np.array([v[:, sl].sum(1)[(xe[:-1] >= lo - 1e-6) & (xe[:-1] < hi - 1e-6)].sum() for lo, hi in zip(g[:-1], g[1:])])
    e = np.array(g); c = 0.5*(e[1:] + e[:-1]); w = np.diff(e)
    for k, (lab, sl, col) in enumerate(R):
        dd, mc = reb(D, sl), reb(P, sl) + reb(F, sl)
        ax.errorbar(c + (k - 1.5)*0.012, dd/mc, yerr=np.sqrt(dd)/mc, xerr=w/2, fmt='o', color=col, ms=9, lw=2, label=f'{lab}  (total {dd.sum()/mc.sum():.2f})')
    ax.axhline(1, color='gray', lw=1); ax.set_ylim(0.6, 3.0)
    ax.set_xlabel('Photon MVA ID score'); ax.set_ylabel('Data / MC (pre-fit, incl. VZ$\\gamma$ $\\mu$=1)')
    ax.legend(fontsize=16, loc='upper right', title='Barrel' if det == 'EB' else 'Endcap', title_fontsize=18)
    hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=18)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(f'{base}/plots/ABCD_mvaRatio.{ext}')
