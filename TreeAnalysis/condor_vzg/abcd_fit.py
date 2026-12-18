"""Photon-MVA template fit (prompt + fake MC shapes, free normalisations) per barrel/endcap and BDT range.
Usage: python3 abcd_fit.py results_abcd [--cal]   (needs results_abcd/abcd_merged.pkl from abcd_load.py)
--cal: before fitting, multiply both MC templates by the per-bin shape correction c_k = (data/MC)_k / (data/MC)_total
       measured in the same SR selection at BDT < 0.33 (card bins 0-10), where there is no excess."""
import pickle, sys, os, numpy as np
from scipy.optimize import minimize
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mplhep as hep
plt.style.use(hep.style.CMS)
base = sys.argv[1]
CAL = '--cal' in sys.argv
TAG = '_cal' if CAL else ''
d = pickle.load(open(f'{base}/abcd_merged.pkl', 'rb'))
os.makedirs(f'{base}/plots', exist_ok=True)
GROUPS = {'EB': [-0.05, 0.3, 0.6, 0.8, 0.9, 1.0], 'EE': [-0.3, 0.2, 0.5, 0.8, 1.0]}
RANGES = {'hi': (15, r'BDT $>0.67$'), 'top': (18, r'BDT $>0.88$')}
def get(det, truth):
    v = e = None
    for (a, c, dd, p, t), (vals, var, x, y) in d.items():
        if a != 'mvaBDT' or c != 'P' or dd != det or t != truth: continue
        v = vals.copy() if v is None else v + vals; e = var.copy() if e is None else e + var; xe = x
    return v, e, xe
def reb(det, truth, sl):
    edges = GROUPS[det]; v, e, xe = get(det, truth)
    idx = lambda lo, hi: (xe[:-1] >= lo - 1e-6) & (xe[:-1] < hi - 1e-6)
    vv, ee = v[:, sl].sum(1), e[:, sl].sum(1)
    return (np.array([vv[idx(lo, hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]),
            np.array([ee[idx(lo, hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]))
def calib(det):
    lo = slice(0, 11)
    D = reb(det, 'data', lo)[0]; M = reb(det, 'prompt', lo)[0] + reb(det, 'fake', lo)[0]
    return (D/M)/(D.sum()/M.sum())
def fit(det, b0):
    edges = GROUPS[det]
    out = {}
    for t in ('data', 'prompt', 'fake'):
        out[t], out[t + '_e'] = reb(det, t, slice(b0, None))
    c = calib(det) if CAL else np.ones(len(edges) - 1)
    D, P, F = out['data'], out['prompt']*c, np.clip(out['fake'], 1e-3, None)*c
    nll = lambda p: (np.clip(p[0]*P + p[1]*F, 1e-9, None) - D*np.log(np.clip(p[0]*P + p[1]*F, 1e-9, None))).sum()
    r = minimize(nll, [1, 1], method='Nelder-Mead', options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 5000})
    h = 1e-3; H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            def sh(si, sj): q = r.x.copy(); q[i] += si*h; q[j] += sj*h; return nll(q)
            H[i, j] = (sh(1, 1) - sh(1, -1) - sh(-1, 1) + sh(-1, -1))/(4*h*h)
    C = np.linalg.inv(H)
    chi2 = ((D - r.x[0]*P - r.x[1]*F)**2/np.maximum(D, 1)).sum()
    return dict(chi2=chi2, ndf=len(D) - 2, cal=c, edges=np.array(edges), D=D, P=P, F=F, Pe=out['prompt_e'], Fe=out['fake_e'], a=r.x[0], b=r.x[1],
                ea=C[0, 0]**.5, eb=C[1, 1]**.5, rho=C[0, 1]/np.sqrt(C[0, 0]*C[1, 1]))
rows = []
for rk, (b0, rlab) in RANGES.items():
    fig, axs = plt.subplots(2, 2, figsize=(20, 10), gridspec_kw={'height_ratios': [3, 1]}, sharex='col')
    for col, det in enumerate(('EB', 'EE')):
        f = fit(det, b0); e = f['edges']; c = 0.5*(e[1:] + e[:-1])
        rows.append((rk, det, f))
        ax, rax = axs[0, col], axs[1, col]
        ax.stairs(f['P'], e, color='black', lw=0.8, fill=True, facecolor='#ffcc00', label=r'prompt $\gamma$ (MC' + (', calibrated' if CAL else '') + ', pre-fit)')
        ax.stairs(f['P'] + f['F'], e, baseline=f['P'], color='black', lw=0.8, fill=True, facecolor='#3399ff', label=r'non-prompt $\gamma$ (MC' + (', calibrated' if CAL else '') + ', pre-fit)')
        post = f['a']*f['P'] + f['b']*f['F']
        ax.stairs(post, e, color='red', lw=2.5, ls='--', label=f"post-fit: prompt$\\times${f['a']:.2f}, non-prompt$\\times${f['b']:.2f}$\\pm${f['eb']:.2f} ($\\chi^2$/ndf {f['chi2']:.0f}/{f['ndf']})")
        ax.errorbar(c, f['D'], yerr=np.sqrt(f['D']), fmt='ko', label='Data')
        ax.set_ylabel('Events / bin'); ax.set_ylim(0, 1.6*max(f['D'].max(), (f['P'] + f['F']).max()))
        ax.legend(fontsize=15, loc='upper left', title=f"{'Barrel' if det == 'EB' else 'Endcap'}, {rlab}", title_fontsize=16)
        hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=18)
        pre = f['P'] + f['F']
        rax.errorbar(c, f['D']/pre, yerr=np.sqrt(f['D'])/pre, fmt='ko')
        rax.stairs(post/pre, e, color='red', lw=2.5, ls='--')
        rax.axhline(1, color='gray', lw=1); rax.set_ylim(0.6, 1.8)
        rax.set_ylabel('Data / pre-fit'); rax.set_xlabel('Photon MVA ID score')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(f'{base}/plots/ABCD_mvafit_{rk}{TAG}.{ext}')
    plt.close(fig)
with open(f'{base}/plots/mvafit_summary{TAG}.txt', 'w') as fo:
    for rk, det, f in rows:
        fo.write(f"{rk} {det}: data {f['D'].sum():.0f} prompt {f['P'].sum():.1f} fake {f['F'].sum():.1f} -> prompt x{f['a']:.3f}+-{f['ea']:.3f} "
                 f"fake x{f['b']:.3f}+-{f['eb']:.3f} (fake {f['b']*f['F'].sum():.1f}+-{f['eb']*f['F'].sum():.1f}) rho {f['rho']:+.2f} chi2 {f['chi2']:.1f}/{f['ndf']} cal {np.round(f['cal'],3)}\n")
print(open(f'{base}/plots/mvafit_summary{TAG}.txt').read())
