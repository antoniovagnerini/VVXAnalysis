#!/usr/bin/env python3
"""Closure per score in background-quantile groups (defined on the wp80 SR prediction, ΔR>0.05, v4 weights):
groups = SR background fractions 0-50%, 50-80%, 80-95%, 95-99%, top 1% (highest score).
Shape-normalised data/pred per region with stat. error; and a stat-only Poisson fit in the SR
(20 equal-signal bins, free background norm k and mu) -> mu_hat, Z_obs, Z_exp.
usage: eval_rwtree2.py   (reads rwtree_scores.npz from eval_rwtree.py)"""
import sys, os, numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rwt_inputs as R
ANA = R.T + '/results_rwt/analysis/'
W = np.load(ANA + 'weights6cut_dr005_sbmerge_dyC.npz'); SC = dict(np.load(ANA + 'bdt/rwtree_scores.npz'))
keep = SC.pop('keep')
a = R.load(); isd = a['proc'] == 'data'
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
wn = a['w'].astype(float).copy(); wn[dy] *= W['wdy'][ix[dy]]; wn[zg] *= W['wzg'][ix[zg]]
SR = R.REG['SR'](a) & keep; bkg = ~isd & ~sig
QF = [0.5, 0.8, 0.95, 0.99]


def wq(x, w, qs):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(qs, c, x[o])


def nll(par, d, b, s):
    k, mu = par; lam = np.clip(k * b + mu * s, 1e-9, None); return np.sum(lam - d * np.log(lam))


def fit(d, b, s):
    r = minimize(nll, [1, 1], args=(d, b, s), method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-6))
    r0 = minimize(lambda p: nll([p[0], 0], d, b, s), [1], method='Nelder-Mead')
    z = np.sqrt(max(0, 2 * (r0.fun - r.fun))) * np.sign(r.x[1])
    # expected: Asimov with mu=1, k=1
    A = b + s; ra = minimize(nll, [1, 1], args=(A, b, s), method='Nelder-Mead'); ra0 = minimize(lambda p: nll([p[0], 0], A, b, s), [1], method='Nelder-Mead')
    # mu error from curvature (profile k)
    mus = r.x[1] + np.linspace(-2, 2, 81)
    prof = [minimize(lambda p: nll([p[0], m], d, b, s), [r.x[0]], method='Nelder-Mead').fun for m in mus]
    prof = np.array(prof) - r.fun; inside = mus[prof < 0.5]
    return r.x[1], inside.min() - r.x[1], inside.max() - r.x[1], z, np.sqrt(max(0, 2 * (ra0.fun - ra.fun)))


print("Closure: shape-normalised data/pred in SR-background-quantile groups [0-50, 50-80, 80-95, 95-99, 99-100%]")
for n, s in SC.items():
    cut = wq(s[SR & bkg], wn[SR & bkg], QF); E = np.concatenate([[-2], cut, [2]])
    line = [f"{n:10s}"]
    for reg in ('SBlo', 'SBhi', 'VR', 'SR'):
        sel = R.REG[reg](a) & keep
        g = np.clip(np.digitize(s, E) - 1, 0, 4)
        d = np.bincount(g[sel & isd], minlength=5).astype(float); p = np.bincount(g[sel & ~isd], wn[sel & ~isd], 5)
        sh = p * d.sum() / p.sum(); r = d / sh; e = np.sqrt(d) / sh
        line.append(f"{reg}: " + ' '.join(f"{r[i]:.2f}±{e[i]:.2f}" for i in range(2, 5)))
    print(' | '.join(line))
print("\n(top three groups shown: 80-95%, 95-99%, top 1% of SR background)")
print("\nSR stat-only fit (20 equal-signal bins, free bkg norm): mu_hat  -err +err  Z_obs  Z_exp ; and with card bins for 'deployed'")
for n, s in SC.items():
    m = SR & sig; o = np.argsort(s[m]); c = np.cumsum(wn[m][o]); c /= c[-1]
    E = np.concatenate([[-2], np.interp(np.linspace(0, 1, 21)[1:-1], c, s[m][o]), [2]])
    for lab, EE in ((n, E),) + (((n + '/card', np.array(R.EDGES)),) if n == 'deployed' else ()):
        b_ = np.clip(np.digitize(s, EE) - 1, 0, 19)
        d = np.bincount(b_[SR & isd], minlength=20).astype(float)
        B = np.bincount(b_[SR & bkg], wn[SR & bkg], 20); S = np.bincount(b_[SR & sig], wn[SR & sig], 20)
        mu, lo, hi, zo, ze = fit(d, B, S)
        print(f"  {lab:14s} mu {mu:5.2f} {lo:+.2f}/{hi:+.2f}  Z_obs {zo:4.2f}  Z_exp {ze:4.2f}")
