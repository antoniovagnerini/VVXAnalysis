"""card_drHT[g]: card_dr005 (dR(l,gamma) > 0.05, v3 weights) + Zgamma HT correction fitted in the wp80 m_jj sidebands
(rw6cutHT.py; weightsHT.npz = normalised per Z-pT x n_jets weight bin, weightsHTglob.npz = global normalisation, arg 'glob').
ZGToLLG templates (and their syst. variations) scaled by the SR Zgamma BDT ratio; shape nuisances: zgHT_sb (up = SBhi-only fit,
down = SBlo-only fit) and the eigenvariations of the HT-factor fit covariance."""
import uproot, numpy as np, re, sys
from uproot.writing.identify import to_TH1x, to_TAxis
G = len(sys.argv) > 1 and sys.argv[1] == 'glob'; TAG = 'drHTg' if G else 'drHT'
A = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt/analysis/'
H = np.load(A + ('weightsHTglob.npz' if G else 'weightsHT.npz'))
EDG = np.array([-1., -0.85, -0.7, -0.56, -0.43, -0.31, -0.19, -0.07, 0.04, 0.14, 0.24, 0.33, 0.42, 0.51, 0.59, 0.67, 0.74, 0.81, 0.88, 0.94, 1.])
m = H['ratio']; fin = uproot.open('SR2P_dr005.root')
def th1(name, v, w2):
    v = np.concatenate([[0.], v, [0.]]).astype('f4'); w2 = np.concatenate([[0.], w2, [0.]]).astype('f8')
    ax = to_TAxis('xaxis', '', len(EDG) - 1, EDG[0], EDG[-1], EDG)
    return to_TH1x(name, name, v, float(v.sum()), float(v.sum()), float(w2.sum()), 0., 0., w2, ax)
var = {'sb': (H['ratio_hi'], H['ratio_lo'])}
for i in range(len(H['eig_up'])): var[f'eig{i}'] = (H['eig_up'][i], H['eig_dn'][i])
with uproot.recreate(f'SR2P_{TAG}.root') as fo:
    for k in fin['BDTScore'].keys(cycle=False):
        h = fin['BDTScore/' + k]; v, e = h.values(), h.variances()
        if k == 'ZGToLLG' or k.startswith('ZGToLLG_'): v, e = v*m, e*m**2
        fo['BDTScore/' + k] = th1(k, v, e)
        if k == 'ZGToLLG': zg, ezg = v, e
    for n, (up, dn) in var.items():
        for r, ud in ((up, 'Up'), (dn, 'Down')):
            f = r / m; fo[f'BDTScore/ZGToLLG_CMS_VZG_zgHT_{n}{ud}'] = th1(f'ZGToLLG_CMS_VZG_zgHT_{n}{ud}', zg*f, ezg*f**2)
card = open('card_dr005.txt').read().replace('SR2P_dr005.root', f'SR2P_{TAG}.root')
rl = re.search(r'^rate .*$', card, flags=re.M).group(0).split(); rl[3] = f'{zg.sum():.4f}'
card = re.sub(r'^rate .*$', '   '.join(rl), card, flags=re.M)
rows = ''.join(f'{"CMS_VZG_zgHT_" + n:32s} shape  - - 1 -\n' for n in var)
card = card.replace('BDTScore autoMCStats', rows + 'BDTScore autoMCStats', 1)
open(f'card_{TAG}.txt', 'w').write(card); print(TAG, 'ZG yield', round(float(zg.sum()), 1), '| rate line:', ' '.join(rl))
