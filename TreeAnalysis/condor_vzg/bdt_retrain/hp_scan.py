#!/usr/bin/env python3
"""Learning-rate (and node-size) scan for the TMVA-like (depth 3, 100 trees) and AN-like (depth 3, 30 trees)
strategies, 2-fold, out-of-fold metrics in the new SR (wp80 & dR>0.05):
AUC, binned Asimov Z (20 equal-signal bins), and train/test overfit (AUC_train - AUC_test, KS on signal).
usage: hp_scan.py <trainsel> [features npz]"""
import sys, os, numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_xgb as T, train_cv as CV
trainsel = sys.argv[1]
d, X, wp90, wp80, dr, wana = T.load(*(sys.argv[2:3]))
y = d['isSig'].astype(int); w = d['weight']; fold = CV.fold_of(d['ptGamma'])
sel = T.trainsel_mask(trainsel, d, wp90, wp80, dr)
newsr = wp80 & (dr > 0.05)
isval = np.random.default_rng(7).random(len(y)) < 0.3
print(f"trainsel {trainsel}: training events (fold avg) {int((sel & (w > 0) & ~isval).sum() / 2)}")
print(f"{'strategy':9s} {'eta':>5s} {'mcw%':>5s} {'trees':>5s} | {'AUC newSR':>9s} {'Z_flat20':>8s} | {'AUC tr-te':>9s} {'KS sig':>6s}")
for strat, ntree in (('AN-like', 30), ('TMVA-like', 100)):
    for eta in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        for mcw in (0.05, 0.01):
            s = np.empty(len(y)); s_tr = []; s_te = []; auc_tr = []
            for k in (0, 1):
                tr = (fold != k) & ~isval & sel & (w > 0); wt = w.copy()
                for c in (0, 1):
                    mc = tr & (y == c); wt[mc] = w[mc] / w[mc].sum() * tr.sum() / 2
                p = dict(objective='binary:logistic', max_depth=3, eta=eta, tree_method='hist', max_bin=20 if strat == 'TMVA-like' else 256,
                         min_child_weight=mcw * tr.sum() * 0.25 * 0.2, reg_lambda=0.0, nthread=8, seed=1)
                b = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=T.FEATS), ntree)
                s[fold == k] = 2 * b.predict(xgb.DMatrix(X[fold == k], feature_names=T.FEATS)) - 1
                pt = 2 * b.predict(xgb.DMatrix(X[tr], feature_names=T.FEATS)) - 1
                auc_tr.append(roc_auc_score(y[tr], pt, sample_weight=w[tr])); s_tr.append(pt[y[tr] == 1])
            te = sel & (w > 0)
            auc_te = roc_auc_score(y[te], s[te], sample_weight=w[te])
            ks = ks_2samp(np.concatenate(s_tr), s[te & (y == 1)]).pvalue
            e = T.evaluate(s, y, wana, newsr, 'newSR')
            print(f"{strat:9s} {eta:5.2f} {100*mcw:5.1f} {ntree:5d} | {e['auc']:9.4f} {e['Z_flat20']:8.3f} | {np.mean(auc_tr) - auc_te:9.4f} {ks:6.3f}")
