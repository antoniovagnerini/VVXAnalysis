#!/usr/bin/env python3
"""2-fold cross-trained XGBoost VZγ BDT (so every MC event can be scored by a model that did not see it).

fold = floor(100*float32(ptGamma)) % 2  (computable identically in featureTree and rwTree).
Model k is trained on events with fold != k (70/30 train/validation inside, early stopping), applied to fold k.
usage: train_cv.py <tag> <trainsel> <hyper>   (trainsel/hyper as in train_xgb.py)
Outputs models/<tag>_f0.json, _f1.json, <tag>_cv_summary.json
"""
import sys, os, json
import numpy as np
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_xgb as T


FOLD_SCALE = float(os.environ.get("VZG_FOLD_SCALE", "100"))


def fold_of(ptg):
    return (np.floor(FOLD_SCALE * np.asarray(ptg, dtype=np.float32).astype(np.float64)) % 2).astype(int)


def params_for(hyper, ntr):
    if hyper == "reg":
        return dict(objective="binary:logistic", max_depth=3, eta=0.03, tree_method="hist", max_bin=256,
                    min_child_weight=5e-3 * ntr, subsample=0.7, colsample_bytree=0.8, reg_lambda=5.0,
                    gamma=1.0, eval_metric="logloss", nthread=8, seed=1), 3000, 100
    if hyper == "std":
        return dict(objective="binary:logistic", max_depth=3, eta=0.1, tree_method="hist", max_bin=256,
                    min_child_weight=1e-3 * ntr, subsample=0.8, reg_lambda=1.0, eval_metric="logloss",
                    nthread=8, seed=1), 1000, 30
    if hyper in ("an_opt", "tmva_opt"):   # optimised learning rate (hp_scan.py), min node 5% as TMVA
        nt, eta, mb = (30, 0.3, 256) if hyper == "an_opt" else (100, 0.1, 20)
        return dict(objective="binary:logistic", max_depth=3, eta=eta, tree_method="hist", max_bin=mb,
                    min_child_weight=0.05 * ntr * 0.25 * 0.2, reg_lambda=0.0, eval_metric="logloss",
                    nthread=8, seed=1), nt, None
    if hyper in ("tmva", "an30"):
        return dict(objective="binary:logistic", max_depth=3, eta=1.0, tree_method="hist", max_bin=20,
                    min_child_weight=0.05 * ntr * 0.25 * 0.2, reg_lambda=0.0, eval_metric="logloss",
                    nthread=8, seed=1), (100 if hyper == "tmva" else 30), None
    raise SystemExit("hyper must be reg, std, tmva or an30")


def score_cv(models, X, fold):
    s = np.empty(len(X))
    for k, b in enumerate(models):
        m = fold == k
        if m.any():
            s[m] = 2 * b.predict(xgb.DMatrix(X[m], feature_names=T.FEATS), iteration_range=(0, b.best_iteration + 1)) - 1
    return s


def load_models(tag):
    ms = []
    for k in (0, 1):
        b = xgb.Booster(); b.load_model(f"{T.ANA}/models/{tag}_f{k}.json")
        b.best_iteration = int(b.attr("best_iteration")); ms.append(b)
    return ms


def main():
    tag, trainsel, hyper = sys.argv[1:4]
    d, X, wp90, wp80, dr, wana = T.load()
    y = d["isSig"].astype(int); w = d["weight"]
    fold = fold_of(d["ptGamma"])
    sel = {"orig": np.ones(len(y), bool), "kindr": dr > 0.05, "new": wp80 & (dr > 0.05),
           "wp90dr": wp90 & (dr > 0.05)}[trainsel]
    rng = np.random.default_rng(7)
    isval = rng.random(len(y)) < 0.3
    models = []
    for k in (0, 1):
        tr = (fold != k) & ~isval & sel & (w > 0); va = (fold != k) & isval & sel & (w > 0)
        wt = w.copy()
        for m in (tr, va):
            for c in (0, 1):
                mc = m & (y == c); wt[mc] = w[mc] / w[mc].sum() * m.sum() / 2
        p, nt, es = params_for(hyper, tr.sum())
        b = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=T.FEATS), nt,
                      evals=[(xgb.DMatrix(X[va], label=y[va], weight=wt[va], feature_names=T.FEATS), "val")],
                      early_stopping_rounds=es, verbose_eval=False)
        b.set_attr(best_iteration=str(b.best_iteration))
        b.save_model(f"{T.ANA}/models/{tag}_f{k}.json"); models.append(b)
        print(f"fold {k}: ntrain {tr.sum()} trees {b.best_iteration + 1}")
    score = score_cv(models, X, fold)
    tmva = np.load(f"{T.ANA}/models/tmva_score.npy")
    wtest = wana  # every event is out-of-fold now
    out = dict(tag=tag, trainsel=trainsel, hyper=hyper, res={})
    for name, m in {"newSR(wp80,dR>0.05)": wp80 & (dr > 0.05), "oldSR(wp90)": wp90}.items():
        out["res"][name] = {"xgb": T.evaluate(score, y, wtest, m, name), "tmva": T.evaluate(tmva, y, wtest, m, name)}
        for k in ("tmva", "xgb"):
            e = out["res"][name][k]
            print(f"  {name:22s} {k:4s} AUC {e['auc']:.4f} Z_flat20 {e['Z_flat20']:.3f} Z_card {e['Z_card']:.3f}")
    json.dump(out, open(f"{T.ANA}/models/{tag}_cv_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
