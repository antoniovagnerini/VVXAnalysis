#!/usr/bin/env python3
"""Spread of the SR result across equivalent 2-fold trainings (different fold hash + seed).
usage: VZG_FOLD_SCALE=<k> seed_scan.py <trainsel> <hyper> <seed>
prints AUC (new SR), stat-only SR fit (20 equal-signal bins), top-group closure in SR/SBhi/VR."""
import sys, os, numpy as np, xgboost as xgb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import eval_rwtree2 as E2
import train_xgb as T, train_cv as CV
from sklearn.metrics import roc_auc_score
trainsel, hyper, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
d, X, wp90, wp80, dr, wana = T.load(os.environ.get('VZG_FEAT')); y = d['isSig'].astype(int); w = d['weight']
fold = CV.fold_of(d['ptGamma'])
# optional input ablation: VZG_DROP=comma-separated feature names to remove
DROP = [x for x in os.environ.get('VZG_DROP', '').split(',') if x]
KEEP = [i for i, n in enumerate(T.FEATS) if n not in DROP]; FN = [T.FEATS[i] for i in KEEP]
assert len(KEEP) == len(T.FEATS) - len(DROP), f"unknown feature in {DROP}"
X = X[:, KEEP]
sel = T.trainsel_mask(trainsel, d, wp90, wp80, dr)
isval = np.random.default_rng(seed).random(len(y)) < 0.3
a = E2.a; Xr = (np.stack(a['in']) if a['in'].dtype == object else a['in']).astype(np.float64); fr = CV.fold_of(Xr[:, 2]); Xr = Xr[:, KEEP]
s_r = np.empty(len(Xr)); s_f = np.empty(len(X))
for k in (0, 1):
    tr = (fold != k) & ~isval & sel & (w > 0); va = (fold != k) & isval & sel & (w > 0); wt = w.copy()
    for m in (tr, va):
        for c in (0, 1):
            mc = m & (y == c); wt[mc] = w[mc] / w[mc].sum() * m.sum() / 2
    p, nt, es = CV.params_for(hyper, tr.sum()); p['seed'] = seed
    b = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=FN), nt,
                  evals=[(xgb.DMatrix(X[va], label=y[va], weight=wt[va], feature_names=FN), 'val')], early_stopping_rounds=es, verbose_eval=False)
    it = (0, b.best_iteration + 1) if es else (0, nt)
    if os.environ.get('VZG_SAVE'):   # model trained on fold != k, applied to events with fold == k
        b.save_model(f"{T.ANA}/models/{os.environ['VZG_SAVE']}_f{k}.json")
    s_r[fr == k] = 2 * b.predict(xgb.DMatrix(Xr[fr == k], feature_names=FN), iteration_range=it) - 1
    s_f[fold == k] = 2 * b.predict(xgb.DMatrix(X[fold == k], feature_names=FN), iteration_range=it) - 1
m = wp80 & (dr > 0.05)
auc = roc_auc_score(y[m], s_f[m], sample_weight=np.clip(wana[m], 0, None))
SR, isd, sig, bkg, wn = E2.SR, E2.isd, E2.sig, E2.bkg, E2.wn
mm = SR & sig; o = np.argsort(s_r[mm]); c = np.cumsum(wn[mm][o]); c /= c[-1]
EE = np.concatenate([[-2], np.interp(np.linspace(0, 1, 21)[1:-1], c, s_r[mm][o]), [2]]); bb = np.clip(np.digitize(s_r, EE) - 1, 0, 19)
dd = np.bincount(bb[SR & isd], minlength=20).astype(float); B = np.bincount(bb[SR & bkg], wn[SR & bkg], 20); S = np.bincount(bb[SR & sig], wn[SR & sig], 20)
mu, lo, hi, zo, ze = E2.fit(dd, B, S)
cut = E2.wq(s_r[SR & bkg], wn[SR & bkg], [0.95]); clo = []
for reg in ('SR', 'SBhi', 'VR'):
    sl = E2.R.REG[reg](a) & E2.keep; hiS = s_r > cut[0]
    dt = (sl & isd).sum(); pt = wn[sl & ~isd].sum()
    r = (sl & isd & hiS).sum() / (wn[sl & ~isd & hiS].sum() * dt / pt); clo.append(f"{reg} {r:.2f}±{np.sqrt((sl & isd & hiS).sum()) / (wn[sl & ~isd & hiS].sum() * dt / pt):.2f}")
# full-shape closure: 10 bins of equal SR background, shape chi2 per region
qe = np.concatenate([[-2], E2.wq(s_r[SR & bkg], wn[SR & bkg], np.linspace(0, 1, 11)[1:-1]), [2]]); qb = np.clip(np.digitize(s_r, qe) - 1, 0, 9)
chis = []
for reg in ('SBlo', 'SBhi', 'VR', 'SR'):
    sl = E2.R.REG[reg](a) & E2.keep
    dq = np.bincount(qb[sl & isd], minlength=10).astype(float); pq = np.bincount(qb[sl & ~isd], wn[sl & ~isd], 10); p2 = np.bincount(qb[sl & ~isd], wn[sl & ~isd]**2, 10)
    kk = dq.sum() / pq.sum(); chis.append(f"{reg} {np.sum((dq - kk * pq)**2 / (np.maximum(dq, 1) + kk * kk * p2)):5.1f}")
tag_s = os.environ.get('VZG_TAG', '')
np.save(f"{T.ANA}/models/scan_{os.environ.get('VZG_TAG', '').strip()}{trainsel}_{hyper}_{int(CV.FOLD_SCALE)}_{seed}.npy", s_r.astype(np.float32))
print(f"{tag_s}drop[{','.join(DROP) or '-'}] {trainsel:6s} {hyper:8s} fold×{int(CV.FOLD_SCALE):5d} seed {seed}: AUC {auc:.4f}  mu {mu:5.2f} {lo:+.2f}/{hi:+.2f}  Z_obs {zo:4.2f} Z_exp {ze:4.2f} | top-5% SR bkg, shape d/p: " + '  '.join(clo) + ' | shape chi2/9: ' + ' '.join(chis))
