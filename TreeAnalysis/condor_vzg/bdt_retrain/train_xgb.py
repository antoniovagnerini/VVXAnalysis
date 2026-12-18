#!/usr/bin/env python3
"""Reproduce / retrain the VZγ BDT with XGBoost on the featureTree (rwt round).

usage: train_xgb.py <tag> <trainsel> <hyper>
  trainsel: orig  = AN recipe (kinematic photon, no ΔR(l,γ) requirement)
            kindr = kinematic photon + ΔR(l,γ)>0.05
            new   = photon passes wp80 + ΔR(l,γ)>0.05 (new SR phase space)
            wp90dr = photon passes wp90 + ΔR(l,γ)>0.05
  hyper:    tmva  = deployed config (depth 3, 100 trees, shrinkage 1, 20 cut bins)
            an30  = AN text config (depth 3, 30 trees, shrinkage 1)
            std   = depth 3, eta 0.1, up to 1000 trees, early stopping on validation
            reg   = depth 3, eta 0.03, larger min node weight, subsample 0.7, colsample 0.8, λ 5
AN §6.4 recipe: MC randomly half-split (first half train+validation 70/30, second half
= test/application), negative-weight events excluded from training, signal = WZγ+ZZγ in
the signal definition, background = DY (non-prompt γ) + Zγ + tt̄. Classes balanced.
Score = 2*sigmoid(margin)-1 = tanh(F) as TMVA BDTG.
Evaluation: test half (weights ×2) in the new SR (wp80 & ΔR>0.05) and the old SR (wp90).
"""
import sys, os, json
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmva_numpy import TMVABDTG

ANA = "/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt/analysis/bdt"
XML = "/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/bdtModels/postQvG_VLRetunedAlt__BDT_Xgrad_d3_N100.weights.xml"
FEATS = ["ptJ1", "ptjj", "ptGamma", "mllPh", "dRJ0G", "dRJ1G", "dPhiZG", "mjj", "dRLG",
         "PhMVAId", "J0Girth", "J1Girth", "HT", "qgJ0", "qgJ1"]


def load(path=None):
    d = dict(np.load(path or (ANA + "/features_mc.npz")))
    qg0 = d["J0DeepProb_uds"] / (d["J0DeepProb_uds"] + d["J0DeepProb_g"])
    qg1 = d["J1DeepProb_uds"] / (d["J1DeepProb_uds"] + d["J1DeepProb_g"])
    X = np.stack([d["ptJ1"], d["ptjj"], d["ptGamma"], d["mllPh"], d["deltaR_J0Gamma"],
                  d["deltaR_J1Gamma"], d["dPhiZG"], d["recoVMass"], d["dRLG"], d["PhMVAId"],
                  d["J0Girth"], d["J1Girth"], d["HT"], qg0.astype(np.float32), qg1.astype(np.float32)], axis=1)
    aeta = np.abs(d["etaG"])
    mva = d["PhMVAId"]
    eb = aeta < 1.4442
    wp90 = np.where(eb, mva > -0.02, mva > -0.26)
    wp80 = np.where(eb, mva > 0.42, mva > 0.14)
    dr = np.minimum(d["deltaR_L0Gamma"], d["deltaR_L1Gamma"])
    # analysis weight as in the card (Z-pT rewgt, q/g SF); photon SF not stored (~1)
    wana = d["weight"] * d["ZXrw"] * d["J0qvgSF"] * d["J1qvgSF"]
    if "promptPhExists" in d:   # card overlap removal: DY without prompt γ, Zγ with prompt γ
        pe = d["promptPhExists"]
        wana = np.where(((d["proc"] == 2) & (pe == 1)) | ((d["proc"] == 3) & (pe == 0)), 0.0, wana)
    return d, X, wp90, wp80, dr, wana


def trainsel_mask(trainsel, d, wp90, wp80, dr):
    """training phase space; if the npz has the feat2 promptPhExists flag, apply the card's
    overlap removal (DY: no prompt photon, Zγ: prompt photon)."""
    m = {"orig": np.ones(len(dr), bool), "kindr": dr > 0.05, "new": wp80 & (dr > 0.05),
         "wp90dr": wp90 & (dr > 0.05)}[trainsel]
    if "promptPhExists" in d:
        pe = d["promptPhExists"]
        m = m & ~((d["proc"] == 2) & (pe == 1)) & ~((d["proc"] == 3) & (pe == 0))
    return m


def asimov(s, b):
    s = np.clip(s, 0, None); b = np.clip(b, 1e-9, None)
    return np.sqrt(np.sum(2 * ((s + b) * np.log1p(s / b) - s)))


def binned_Z(score, y, w, edges):
    s, _ = np.histogram(score[y == 1], edges, weights=w[y == 1])
    b, _ = np.histogram(score[y == 0], edges, weights=w[y == 0])
    return asimov(s, b), s, b


CARD = np.array([-1, -0.85, -0.7, -0.56, -0.43, -0.31, -0.19, -0.07, 0.04, 0.14, 0.24, 0.33,
                 0.42, 0.51, 0.59, 0.67, 0.74, 0.81, 0.88, 0.94, 1.])


def flat_sig_edges(score, w, n=20):
    o = np.argsort(score); c = np.cumsum(w[o]); c /= c[-1]
    e = np.interp(np.linspace(0, 1, n + 1)[1:-1], c, score[o])
    return np.concatenate([[-1.0001], np.unique(e), [1.0001]])


def evaluate(score, y, w, mask, label):
    m = mask
    auc = roc_auc_score(y[m], score[m], sample_weight=np.clip(w[m], 0, None))
    zc, s, b = binned_Z(score[m], y[m], w[m], CARD)
    ef = flat_sig_edges(score[m][y[m] == 1], w[m][y[m] == 1])
    zf, _, _ = binned_Z(score[m], y[m], w[m], ef)
    S = w[m][y[m] == 1].sum(); B = w[m][y[m] == 0].sum()
    top = score[m] > 0.67
    st = w[m][(y[m] == 1) & top].sum(); bt = w[m][(y[m] == 0) & top].sum()
    return dict(region=label, auc=auc, Z_card=zc, Z_flat20=zf, S=S, B=B, S_top=st, B_top=bt,
                s_card=s.tolist(), b_card=b.tolist())


def main():
    tag, trainsel, hyper = sys.argv[1], sys.argv[2], sys.argv[3]
    d, X, wp90, wp80, dr, wana = load()
    y = d["isSig"].astype(int)
    w = d["weight"]
    rng = np.random.default_rng(20261215)
    half = rng.random(len(y)) < 0.5            # True = training half
    isval = rng.random(len(y)) < 0.3           # within training half
    sel = {"orig": np.ones(len(y), bool), "kindr": dr > 0.05, "new": wp80 & (dr > 0.05),
           "wp90dr": wp90 & (dr > 0.05)}[trainsel]
    tr = half & ~isval & sel & (w > 0)
    va = half & isval & sel & (w > 0)
    te = ~half
    # class balance: sum of weights equal per class, mean weight 1
    wt = w.copy()
    for m in (tr, va):
        for c in (0, 1):
            mc = m & (y == c)
            wt[mc] = w[mc] / w[mc].sum() * m.sum() / 2
    if hyper in ("tmva", "an30"):
        ntree = 100 if hyper == "tmva" else 30
        params = dict(objective="binary:logistic", max_depth=3, eta=1.0, tree_method="hist",
                      max_bin=20, min_child_weight=0.05 * tr.sum() * 0.25 * 0.2, reg_lambda=0.0,
                      eval_metric="logloss", nthread=8, seed=1)
        es = None
    elif hyper == "reg":
        ntree = 3000
        params = dict(objective="binary:logistic", max_depth=3, eta=0.03, tree_method="hist",
                      max_bin=256, min_child_weight=5e-3 * tr.sum(), subsample=0.7,
                      colsample_bytree=0.8, reg_lambda=5.0, gamma=1.0, eval_metric="logloss",
                      nthread=8, seed=1)
        es = 100
    else:
        ntree = 1000
        params = dict(objective="binary:logistic", max_depth=3, eta=0.1, tree_method="hist",
                      max_bin=256, min_child_weight=1e-3 * tr.sum(), subsample=0.8,
                      colsample_bytree=1.0, reg_lambda=1.0, eval_metric="logloss", nthread=8, seed=1)
        es = 30
    dtr = xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=FEATS)
    dva = xgb.DMatrix(X[va], label=y[va], weight=wt[va], feature_names=FEATS)
    bst = xgb.train(params, dtr, ntree, evals=[(dtr, "train"), (dva, "val")],
                    early_stopping_rounds=es, verbose_eval=False)
    nbest = bst.best_iteration + 1 if es else ntree
    os.makedirs(ANA + "/models", exist_ok=True)
    bst.save_model(f"{ANA}/models/{tag}.json")
    dall = xgb.DMatrix(X, feature_names=FEATS)
    score = 2 * bst.predict(dall, iteration_range=(0, nbest)) - 1
    tmva = TMVABDTG(XML)(X)
    np.save(f"{ANA}/models/{tag}_score.npy", score.astype(np.float32))
    if not os.path.exists(f"{ANA}/models/tmva_score.npy"):
        np.save(f"{ANA}/models/tmva_score.npy", tmva.astype(np.float32))
        np.save(f"{ANA}/models/split.npy", np.stack([half, isval]))
    wtest = 2 * wana
    regions = {"newSR(wp80,dR>0.05)": te & wp80 & (dr > 0.05), "oldSR(wp90)": te & wp90,
               "kin(all)": te}
    out = dict(tag=tag, trainsel=trainsel, hyper=hyper, ntrees=nbest, ntrain=int(tr.sum()),
               nval=int(va.sum()), res={})
    imp = bst.get_score(importance_type="gain"); tot = sum(imp.values())
    out["importance"] = {k: imp.get(k, 0) / tot for k in FEATS}
    # overtraining: train vs test score shape (signal/background), KS on unweighted
    from scipy.stats import ks_2samp
    for c in (0, 1):
        a = score[tr & (y == c)]; b = score[te & sel & (y == c) & (w > 0)]
        out[f"ks_{'sig' if c else 'bkg'}"] = float(ks_2samp(a, b).pvalue)
    for name, m in regions.items():
        out["res"][name] = {"xgb": evaluate(score, y, wtest, m, name),
                            "tmva": evaluate(tmva, y, wtest, m, name)}
        if name.startswith("kin"):
            out["res"][name]["corr_xgb_tmva"] = float(np.corrcoef(score[m], tmva[m])[0, 1])
    with open(f"{ANA}/models/{tag}_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] trainsel={trainsel} hyper={hyper} ntrees={nbest} ntrain={tr.sum()} "
          f"KS sig {out['ks_sig']:.3f} bkg {out['ks_bkg']:.3f}")
    for name, r in out["res"].items():
        for k in ("tmva", "xgb"):
            e = r[k]
            print(f"  {name:22s} {k:4s} AUC {e['auc']:.4f}  Z_card {e['Z_card']:.3f}  Z_flat20 {e['Z_flat20']:.3f}"
                  f"  S {e['S']:7.1f} B {e['B']:9.1f}  >0.67: S {e['S_top']:6.1f} B {e['B_top']:8.1f}")
        if "corr_xgb_tmva" in r: print(f"  corr(xgb,tmva) on all test events: {r['corr_xgb_tmva']:.4f}")
    print("  importance(gain):", ", ".join(f"{k} {v:.3f}" for k, v in sorted(out["importance"].items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main()
