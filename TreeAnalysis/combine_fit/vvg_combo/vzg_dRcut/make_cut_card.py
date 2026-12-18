"""Main VZgamma card (6-region weights, card_dysmooth_thso_rwm) with the lepton-photon cleaning cut min dR(l,gamma) > cut.
Every template of a process (nominal and all systematics) is scaled per BDT bin by R_p = (yield with cut and refitted weights) /
(yield without cut, 6-region weights), from the per-event tree; data_obs is replaced by the data with the cut.
usage: python3 make_cut_card.py <tag>   (tag: dr005, dr03; inputs results_rwt/analysis/weights6cut_<tag>.npz)"""
import uproot, numpy as np, sys, re
from uproot.writing.identify import to_TH1x, to_TAxis
TAG = sys.argv[1]; D = '/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo/'
import os
# VZG_CUT_SRC: full-card dir to start from (v5: vzg_allshape_v5rw6); VZG_RWT_TAG=v5 takes the weights/ratios of the v5 round
SRC = D + os.environ.get('VZG_CUT_SRC', 'vzg_allshape_wp80rw6') + '/'; OUT = D + 'vzg_dRcut/'
WD = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_v5/TreeAnalysis/results_' + os.environ['VZG_RWT_TAG'] + '/analysis/' if os.environ.get('VZG_RWT_TAG', 'rwt') in ('v5', 'v6', 'v7') else '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt/analysis/'
W = np.load(WD + f'weights6cut_{TAG.split("@")[0]}.npz'); TAG = TAG.replace('@', '_')
P = {'VZG': 'VZG', 'TTTo2L2Nu': 'TT', 'ZGToLLG': 'ZG', 'DYJetsToLL_M50': 'DY'}
PX = dict(P, WZG='VZG', ZZG='VZG')   # WZG/ZZG templates (unused by this card) scaled like the signal
fin = uproot.open(SRC + 'SR2P_dysmooth_thso_rwm.root'); edges = fin['BDTScore/data_obs'].axis().edges()
def th1(name, v, w2):
    v = np.concatenate([[0.], v, [0.]]).astype('f4'); w2 = np.concatenate([[0.], w2, [0.]]).astype('f8')
    ax = to_TAxis('xaxis', '', len(edges) - 1, edges[0], edges[-1], edges)
    return to_TH1x(name, name, v, float(v.sum()), float(v.sum()), float(w2.sum()), 0., 0., w2, ax)
rates = {}
with uproot.recreate(OUT + f'SR2P_{TAG}.root') as fo:
    for k in fin['BDTScore'].keys(cycle=False):
        h = fin['BDTScore/' + k]; v, e = h.values(), h.variances()
        if k == 'data_obs':
            d = W['data_SR']; fo['BDTScore/data_obs'] = th1('data_obs', d, d); rates['data_obs'] = d.sum(); continue
        p = next(pp for pp in sorted(PX, key=len, reverse=True) if k == pp or k.startswith(pp + '_'))
        r = W['R_' + PX[p]]
        fo['BDTScore/' + k] = th1(k, v * r, e * r**2)
        if k == p: rates[p] = (v * r).sum()
card = open(SRC + 'card_dysmooth_thso_rwm.txt').read()
card = card.replace('SR2P_dysmooth_thso_rwm.root', f'SR2P_{TAG}.root')
card = re.sub(r'^rate .*$', 'rate   ' + '  '.join(f'{rates[p]:.4f}' for p in P), card, flags=re.M)
open(OUT + f'card_{TAG}.txt', 'w').write(card)
print(TAG, 'yields:', {k: round(float(v), 1) for k, v in rates.items()})
