#!/usr/bin/env python3
"""Export a 2-fold XGBoost model (binary:logistic) to a plain-text tree list for the C++ analyzer.
usage: export_xgb.py <model tag, e.g. v5_noHT> <out.txt>
format: line 1 'nfold nfeat'; per fold: 'fold k base_margin ntrees', then per tree 'tree nnodes' and
nnodes lines 'left right feature threshold leafvalue' (left=-1 -> leaf). Go left if x < threshold.
Score = 2*sigmoid(base_margin + sum leaves) - 1."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import train_xgb as T
tag, out = sys.argv[1], sys.argv[2]
L = []
for k in (0, 1):
    m = json.load(open(f"{T.ANA}/models/{tag}_f{k}.json"))
    lr = m['learner']; bs = float(lr['learner_model_param']['base_score'])
    assert lr['objective']['name'] == 'binary:logistic'
    trees = lr['gradient_booster']['model']['trees']
    nfeat = int(lr['learner_model_param']['num_feature'])
    if k == 0: L.append(f"2 {nfeat}")
    L.append(f"fold {k} {np.log(bs / (1 - bs)):.9g} {len(trees)}")
    for t in trees:
        lc, rc = t['left_children'], t['right_children']
        L.append(f"tree {len(lc)}")
        for i in range(len(lc)):
            L.append(f"{lc[i]} {rc[i]} {t['split_indices'][i]} {t['split_conditions'][i]:.9g} {t['base_weights'][i]:.9g}")
    print('fold', k, 'feature names', lr.get('feature_names'))
open(out, 'w').write('\n'.join(L) + '\n'); print('wrote', out)
