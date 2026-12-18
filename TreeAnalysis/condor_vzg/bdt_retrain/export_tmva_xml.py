#!/usr/bin/env python3
"""Write a 2-fold XGBoost model (binary:logistic) as two TMVA BDTG weight files readable by TMVA::Reader.
TMVA BDTG output = 2/(1+exp(-2*sum(res)))-1 and a node goes right if x >= Cut (cType=1); XGBoost goes left if x < thr and
gives 2*sigmoid(margin)-1 on our score scale => same trees with res = leaf/2 (base margin added to the first tree's leaves).
usage: export_tmva_xml.py <model tag, e.g. v5_noHT> <out prefix>   -> <prefix>_fold0.weights.xml, <prefix>_fold1.weights.xml
Model k was trained on fold != k: apply <prefix>_fold<k> to events with fold k = floor(100*ptGamma) % 2."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_xgb as T
tag, prefix = sys.argv[1], sys.argv[2]
# TMVA variable expressions as in the deployed weights file (same AddVariable strings in the reader), HT removed
EXPR = {'ptJ1': ('ptJ1', 'ptJ1', 'D'), 'ptjj': ('ptjj', 'ptjj', 'D'), 'ptGamma': ('ptGamma', 'ptGamma', 'D'), 'mllPh': ('mllPh', 'mllPh', 'D'),
        'dRJ0G': ('deltaR_J0Gamma', 'deltaR_J0Gamma', 'D'), 'dRJ1G': ('deltaR_J1Gamma', 'deltaR_J1Gamma', 'D'), 'dPhiZG': ('dPhiZG', 'dPhiZG', 'D'),
        'mjj': ('recoVMass', 'recoVMass', 'D'), 'dRLG': ('dRLG', 'dRLG', 'D'), 'PhMVAId': ('PhMVAId', 'PhMVAId', 'D'),
        'J0Girth': ('J0Girth', 'J0Girth', 'D'), 'J1Girth': ('J1Girth', 'J1Girth', 'D'),
        'qgJ0': ('J0DeepProb_uds/(J0DeepProb_uds+J0DeepProb_g)', 'j0_btagDeepFlavQG', 'F'),
        'qgJ1': ('J1DeepProb_uds/(J1DeepProb_uds+J1DeepProb_g)', 'j1_btagDeepFlavQG', 'F')}
d, X, *_ = T.load(os.environ.get('VZG_FEAT', T.ANA + '/features_mc_feat2.npz'))
f32 = lambda x: float(np.float32(x))
for k in (0, 1):
    m = json.load(open(f"{T.ANA}/models/{tag}_f{k}.json")); lr = m['learner']
    names = lr['feature_names']; assert lr['objective']['name'] == 'binary:logistic'
    bs = float(lr['learner_model_param']['base_score']); base = np.log(bs / (1 - bs))
    trees = lr['gradient_booster']['model']['trees']
    cols = [T.FEATS.index(n) for n in names]
    L = ['<?xml version="1.0"?>', '<MethodSetup Method="BDT::BDT">', '  <GeneralInfo>',
         '    <Info name="TMVA Release" value="4.2.1 [262657]"/>', '    <Info name="ROOT Release" value="6.40/00 [403456]"/>',
         f'    <Info name="Creator" value="export_tmva_xml.py from XGBoost model {tag}_f{k} (trained on fold {1 - k}, apply to fold {k})"/>',
         '    <Info name="AnalysisType" value="Classification"/>', '  </GeneralInfo>', '  <Options>',
         '    <Option name="VarTransform" modified="No">None</Option>',
         f'    <Option name="NTrees" modified="Yes">{len(trees)}</Option>', '    <Option name="MaxDepth" modified="Yes">3</Option>',
         '    <Option name="BoostType" modified="Yes">Grad</Option>', '    <Option name="UseYesNoLeaf" modified="No">True</Option>',
         '    <Option name="NodePurityLimit" modified="No">5.000000e-01</Option>', '  </Options>', f'  <Variables NVar="{len(names)}">']
    for i, (n, c) in enumerate(zip(names, cols)):
        ex, lab, ty = EXPR[n]; x = X[:, c]
        L.append(f'    <Variable VarIndex="{i}" Expression="{ex}" Label="{lab}" Title="{lab}" Unit="" Internal="{lab}" Type="{ty}" Min="{x.min():.8e}" Max="{x.max():.8e}"/>')
    L += ['  </Variables>', '  <Spectators NSpec="0"/>', '  <Classes NClass="2">', '    <Class Name="Signal" Index="0"/>',
          '    <Class Name="Background" Index="1"/>', '  </Classes>', '  <Transformations NTransformations="0"/>', '  <MVAPdfs/>',
          f'  <Weights NTrees="{len(trees)}" AnalysisType="1">']
    for it, t in enumerate(trees):
        lc, rc, si, sc, bw = t['left_children'], t['right_children'], t['split_indices'], t['split_conditions'], t['base_weights']
        add = base if it == 0 else 0.
        L.append(f'    <BinaryTree type="DecisionTree" boostWeight="1.0000000000000000e+00" itree="{it}">')
        def node(i, pos, depth, ind):
            sp = '  ' * ind
            if lc[i] < 0:
                L.append(f'{sp}<Node pos="{pos}" depth="{depth}" NCoef="0" IVar="-1" Cut="0.0000000000000000e+00" cType="1" '
                         f'res="{(bw[i] + add) / 2:.16e}" rms="0.0000000000000000e+00" purity="5.0000000000000000e-01" nType="-99"/>')
                return
            L.append(f'{sp}<Node pos="{pos}" depth="{depth}" NCoef="0" IVar="{si[i]}" Cut="{f32(sc[i]):.17e}" cType="1" '
                     f'res="0.0000000000000000e+00" rms="0.0000000000000000e+00" purity="5.0000000000000000e-01" nType="0">')
            node(lc[i], 'l', depth + 1, ind + 1); node(rc[i], 'r', depth + 1, ind + 1)
            L.append(f'{sp}</Node>')
        node(0, 's', 0, 3)
        L.append('    </BinaryTree>')
    L += ['  </Weights>', '</MethodSetup>']
    fn = f'{prefix}_fold{k}.weights.xml'; open(fn, 'w').write('\n'.join(L) + '\n'); print('wrote', fn, len(trees), 'trees, vars', names)
