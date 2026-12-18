#!/usr/bin/env python3
"""Does applying an overtrained BDT to its own training MC fake a high-score data excess?
Train on fold 0 only (feature tree, AN sample, no ΔR cut), config 'tmva' (depth 3, 100 trees, eta 1,
20 cut bins) and 'an30' (30 trees) and 'std' (eta 0.1, early stop). Score rwTree with that one model and
fit the wp80 SR (ΔR>0.05, v4 weights, stat-only, free bkg norm, 20 equal-signal bins) using
  (a) all MC (fold-0 events were in the training: as the analysis does)
  (b) fold-1 MC only, x2 (unbiased).
Also prints the train-vs-test separation for the fold-0 model on the feature tree."""
import sys, os, numpy as np, xgboost as xgb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import train_xgb as T, train_cv as CV, rwt_inputs as R
import eval_rwtree2 as E2   # reuses loaded rwTree, weights, fit()
d, X, wp90, wp80, dr, wana = T.load(); y = d['isSig'].astype(int); w = d['weight']
fold = CV.fold_of(d['ptGamma']); rng = np.random.default_rng(7); isval = rng.random(len(y)) < 0.3
tr = (fold == 0) & ~isval & (w > 0); va = (fold == 0) & isval & (w > 0)
wt = w.copy()
for m in (tr, va):
    for c in (0, 1):
        mc = m & (y == c); wt[mc] = w[mc] / w[mc].sum() * m.sum() / 2
a = E2.a; Xr = (np.stack(a['in']) if a['in'].dtype == object else a['in']).astype(np.float64)
fr = CV.fold_of(Xr[:, 2]); SR = E2.SR; isd = E2.isd; sig = E2.sig; bkg = E2.bkg; wn = E2.wn
CFG = {'tmva': (dict(max_depth=3, eta=1.0, tree_method='hist', max_bin=20, min_child_weight=0.05 * tr.sum() * 0.25 * 0.2, reg_lambda=0.0), 100, None),
       'an30': (dict(max_depth=3, eta=1.0, tree_method='hist', max_bin=20, min_child_weight=0.05 * tr.sum() * 0.25 * 0.2, reg_lambda=0.0), 30, None),
       'std': (dict(max_depth=3, eta=0.1, tree_method='hist', max_bin=256, min_child_weight=1e-3 * tr.sum(), subsample=0.8, reg_lambda=1.0), 1000, 30)}
for name, (p, nt, es) in CFG.items():
    p = dict(p, objective='binary:logistic', eval_metric='logloss', nthread=8, seed=1)
    b = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=T.FEATS), nt,
                  evals=[(xgb.DMatrix(X[va], label=y[va], weight=wt[va], feature_names=T.FEATS), 'val')], early_stopping_rounds=es, verbose_eval=False)
    n_ = b.best_iteration + 1 if es else nt
    s = 2 * b.predict(xgb.DMatrix(Xr, feature_names=T.FEATS), iteration_range=(0, n_)) - 1
    sf = 2 * b.predict(xgb.DMatrix(X, feature_names=T.FEATS), iteration_range=(0, n_)) - 1
    from sklearn.metrics import roc_auc_score
    auc_tr = roc_auc_score(y[tr], sf[tr], sample_weight=w[tr]); te = (fold == 1) & (w > 0)
    auc_te = roc_auc_score(y[te], sf[te], sample_weight=w[te])
    print(f"== {name}: trees {n_}  feature-tree AUC train {auc_tr:.4f} test {auc_te:.4f}")
    m = SR & sig & (fr == 1); o = np.argsort(s[m]); c = np.cumsum(wn[m][o]); c /= c[-1]
    EE = np.concatenate([[-2], np.interp(np.linspace(0, 1, 21)[1:-1], c, s[m][o]), [2]])
    bb = np.clip(np.digitize(s, EE) - 1, 0, 19)
    dd = np.bincount(bb[SR & isd], minlength=20).astype(float)
    for lab, mm, f in (('(a) all MC, incl. training events', np.ones(len(s), bool), 1.0), ('(b) unseen fold only, x2', fr == 1, 2.0)):
        B = np.bincount(bb[SR & bkg & mm], f * wn[SR & bkg & mm], 20); S = np.bincount(bb[SR & sig & mm], f * wn[SR & sig & mm], 20)
        mu, lo, hi, zo, ze = E2.fit(dd, B, S)
        top = slice(17, 20); r = dd[top].sum() / (B[top].sum() * dd.sum() / (B + S).sum() + S[top].sum() * dd.sum() / (B + S).sum())
        print(f"   {lab:36s} mu {mu:5.2f} {lo:+.2f}/{hi:+.2f}  Z_obs {zo:4.2f}  Z_exp {ze:4.2f}  S_top3 {S[top].sum():5.1f} B_top3 {B[top].sum():6.1f} data_top3 {dd[top].sum():4.0f}")
