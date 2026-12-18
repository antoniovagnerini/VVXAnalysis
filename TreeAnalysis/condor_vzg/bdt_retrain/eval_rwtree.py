#!/usr/bin/env python3
"""Data/MC closure of deployed vs retrained (2-fold) BDT scores in the wp80 regions with ΔR(l,γ)>0.05,
using the v4 weights (4 regions, DY grouping C; BDT-independent). Binning: 20 bins with equal expected
signal in the wp80 SR for each score (fair comparison), plus the card binning for the deployed score.
usage: eval_rwtree.py tag1 [tag2 ...]   -> prints table, saves results_rwt/analysis/bdt/rwtree_scores.npz
"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import rwt_inputs as R
import train_cv as CV
ANA = R.T + '/results_rwt/analysis/'
W = np.load(ANA + 'weights6cut_dr005_sbmerge_dyC.npz')
a = R.load(); isd = a['proc'] == 'data'; keep = a['dRlg_min'] > 0.05
X = np.stack(a['in']) if a['in'].dtype == object else a['in']
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
wn = a['w'].astype(float).copy(); wn[dy] *= W['wdy'][ix[dy]]; wn[zg] *= W['wzg'][ix[zg]]
fold = CV.fold_of(X[:, 2])
scores = {'deployed': a['bdt'].astype(float)}
for t in sys.argv[1:]:
    scores[t] = CV.score_cv(CV.load_models(t), X.astype(np.float64), fold)
np.savez_compressed(ANA + 'bdt/rwtree_scores.npz', **scores, keep=keep)
SR = R.REG['SR'](a) & keep
G = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]


def edges_for(s):
    m = SR & sig
    return np.array([-1.0001] + list(np.unique(np.quantile(s[m], np.linspace(0, 1, 21)[1:-1], method='inverted_cdf',
                                                             weights=wn[m]) if False else
                                              np.interp(np.linspace(0, 1, 21)[1:-1], np.cumsum(wn[m][np.argsort(s[m])]) / wn[m].sum(), np.sort(s[m])))) + [1.0001])


def asimov(s, b):
    b = np.clip(b, 1e-9, None); s = np.clip(s, 0, None)
    return np.sqrt(np.sum(2 * ((s + b) * np.log1p(s / b) - s)))


print(f"{'score':12s} {'region':5s} {'data':>6s} {'d/p':>6s} | shape d/p in signal-quantile groups 0-5 6-10 11-14 15-19 | chi2/19 | top-2 bins: S  B  (d-B)/S | Z_exp")
for n, s in scores.items():
    for binning in (['flat'] + (['card'] if n == 'deployed' else [])):
        E = edges_for(s) if binning == 'flat' else R.EDGES
        if len(E) != 21: print(n, 'edge problem', len(E)); continue
        b = np.clip(np.digitize(s, E) - 1, 0, 19)
        for reg in ('SBlo', 'SBhi', 'VR', 'SR'):
            sel = R.REG[reg](a) & keep
            d = np.bincount(b[sel & isd], minlength=20).astype(float)
            p = np.bincount(b[sel & ~isd], wn[sel & ~isd], 20); p2 = np.bincount(b[sel & ~isd], wn[sel & ~isd]**2, 20)
            S = np.bincount(b[sel & sig], wn[sel & sig], 20)
            k = d.sum() / p.sum(); sh = p * k
            chi = np.sum((d - sh)**2 / (np.maximum(d, 1) + k * k * p2))
            grp = ' '.join(f'{d[g].sum() / sh[g].sum():5.2f}' for g in G)
            top = slice(18, 20); B = p[top].sum() - S[top].sum()
            ex = (d[top].sum() - B) / S[top].sum() if S[top].sum() > 0 else np.nan
            z = asimov(S, p - S) if reg == 'SR' else np.nan
            print(f"{n + ('/card' if binning == 'card' else ''):12s} {reg:5s} {d.sum():6.0f} {1/k:6.3f} | {grp} | {chi:6.1f} | {S[top].sum():6.1f} {B:7.1f} {ex:6.2f} | {z:.3f}")
        print()
