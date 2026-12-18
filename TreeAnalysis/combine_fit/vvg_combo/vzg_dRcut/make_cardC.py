"""card_drC: card_dr005 (dR(l,gamma) > 0.05, BDT-summed 6-region weights) + Zgamma BDT-shape correction m(BDT) fitted in the
wp80 m_jj sidebands (weights6cutC.npz). All ZGToLLG templates scaled by m; two shape nuisances (p1, p2 at +-1 sigma) on ZGToLLG."""
import uproot, numpy as np, re, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else 'dr005'; CT = 'drC' if TAG == 'dr005' else 'drC_' + TAG.replace('dr005_', '')
from uproot.writing.identify import to_TH1x, to_TAxis
A = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt/analysis/'
C = np.load(A + ('weights6cutC.npz' if TAG == 'dr005' else f'weights6cutC_{TAG}.npz')); EDG = np.array([-1., -0.85, -0.7, -0.56, -0.43, -0.31, -0.19, -0.07, 0.04, 0.14, 0.24, 0.33, 0.42, 0.51, 0.59, 0.67, 0.74, 0.81, 0.88, 0.94, 1.])
X = 0.5*(EDG[1:] + EDG[:-1]); ZG5 = np.load(A + 'weights6cut_dr005.npz')
def mraw(p): return np.clip(1 + p[0]*X + p[1]*0.5*(3*X**2 - 1), 0.05, None)
m = C['m']; norm = mraw(C['p']) / m          # the normalisation used in the fit (constant)
fin = uproot.open(f'SR2P_{TAG}.root')
def th1(name, v, w2):
    v = np.concatenate([[0.], v, [0.]]).astype('f4'); w2 = np.concatenate([[0.], w2, [0.]]).astype('f8')
    ax = to_TAxis('xaxis', '', len(EDG) - 1, EDG[0], EDG[-1], EDG)
    return to_TH1x(name, name, v, float(v.sum()), float(v.sum()), float(w2.sum()), 0., 0., w2, ax)
with uproot.recreate(f'SR2P_{CT}.root') as fo:
    for k in fin['BDTScore'].keys(cycle=False):
        h = fin['BDTScore/' + k]; v, e = h.values(), h.variances()
        if k == 'ZGToLLG' or k.startswith('ZGToLLG_'): v, e = v*m, e*m**2
        fo['BDTScore/' + k] = th1(k, v, e)
        if k == 'ZGToLLG': zg = v; ezg = e
    for i, n in enumerate(('p1', 'p2')):
        for sgn, ud in ((1, 'Up'), (-1, 'Down')):
            p = C['p'].copy(); p[i] += sgn*C['err'][i]; f = (mraw(p)/norm) / m
            fo[f'BDTScore/ZGToLLG_CMS_VZG_zgBDTshape_{n}{ud}'] = th1(f'ZGToLLG_CMS_VZG_zgBDTshape_{n}{ud}', zg*f, ezg*f**2)
card = open(f'card_{TAG}.txt').read().replace(f'SR2P_{TAG}.root', f'SR2P_{CT}.root')
rl = re.search(r'^rate .*$', card, flags=re.M).group(0).split(); rl[3] = f'{zg.sum():.4f}'
card = re.sub(r'^rate .*$', '   '.join(rl), card, flags=re.M)
rows = ''.join(f'{"CMS_VZG_zgBDTshape_" + n:32s} shape  - - 1 -\n' for n in ('p1', 'p2'))
card = card.replace('BDTScore autoMCStats', rows + 'BDTScore autoMCStats', 1)
open(f'card_{CT}.txt', 'w').write(card); print('ZG yield', round(float(zg.sum()), 1), '| rate line:', ' '.join(rl))
