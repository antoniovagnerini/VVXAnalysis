"""Variant C: weights from the BDT-summed 6-region fit with min dR(l,gamma) > 0.05 (weights6cut_dr005.npz) kept fixed;
fit only a Zgamma BDT-shape modifier m(x) = (1 + p1 x + p2 (3x^2-1)/2) / <m>_Zg  (shape only: Zgamma yield per region kept)
to the BDT shape of the four wp80 sideband regions (Poisson, MC normalised per region). SR and VR not used; closure printed."""
import numpy as np
from scipy.optimize import minimize
import rwt_inputs as R
import sys
OUT = R.T + '/results_rwt/analysis/'; NX = 20; CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05; TAG = sys.argv[2] if len(sys.argv) > 2 else 'dr005'
MERGE = len(sys.argv) > 3 and sys.argv[3] == 'merge'   # SBlo + SBhi summed (m_ll split kept)
W = np.load(OUT + f'weights6cut_{TAG}.npz')
a = R.load(); isd = a['proc'] == 'data'; wraw = a['w'].astype(float)
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = np.where(a['mll'] < 80, 'off', 'on')
bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, NX - 1); keep = a['dRlg_min'] > CUT
X = 0.5*(R.EDGES[1:] + R.EDGES[:-1]); dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
w = wraw.copy(); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
def hist(sel, ww): return np.bincount(bx[sel], ww[sel], NX)
REG = []
for r in ([(0, 2)] if MERGE else (0, 2)):
    for z in ('on', 'off'):
        s = (a['cat'] == 0) & np.isin(a['reg'], r) & (zc == z) & keep
        REG.append((hist(s & isd, wraw), hist(s & zg, w), hist(s & ~isd & ~zg & ~sig, w)))
ZGALL = sum(r[1] for r in REG)
def m_of(p): m = np.clip(1 + p[0]*X + p[1]*0.5*(3*X**2 - 1), 0.05, None); return m / (np.sum(m*ZGALL)/ZGALL.sum())
def nll(p):
    m = m_of(p); t = 0.
    for d, z, o in REG:
        mu = m*z + o; mu = mu * d.sum()/mu.sum(); t += np.sum(mu - d*np.log(np.maximum(mu, 1e-9)))
    return t
r = minimize(nll, [0., 0.], method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-6}); p = r.x
h = 1e-3; Hs = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        e_i, e_j = np.eye(2)[i]*h, np.eye(2)[j]*h
        Hs[i, j] = (nll(p + e_i + e_j) - nll(p + e_i - e_j) - nll(p - e_i + e_j) + nll(p - e_i - e_j))/(4*h*h)
err = np.sqrt(np.diag(np.linalg.inv(Hs))); m = m_of(p)
print(f'Zgamma shape modifier: p1 {p[0]:+.3f}+-{err[0]:.3f}  p2 {p[1]:+.3f}+-{err[1]:.3f}   m(BDT bin) = ' + ' '.join(f'{v:.2f}' for v in m))
wc = w.copy(); wc[zg] *= m[bx[zg]]
print('closure with dR > 0.05: shape chi2/19, data/MC (MC normalised) in BDT 0-5 / 6-10 / 11-14 / 15-19   [absolute]')
for lab, ww in (('BDT-summed weights', w), ('+ Zg shape modifier (C)', wc)):
    print(' ' + lab)
    for rn, rf in R.REG.items():
        ss = rf(a) & keep; ch, g = R.bdt_shape(a, ss, ww)
        print(f'    {rn:5s} {ch:6.1f}   ' + ' '.join(f'{x:.3f}' for x in g) + f'   [{ss[isd].sum()/ww[ss & ~isd].sum():.3f}]')
    s = R.REG['SR'](a) & keep; t = bx >= 15
    d = (s & isd & t).sum(); b = ww[s & ~isd & ~sig & t].sum(); sg = ww[s & sig & t].sum()
    print(f'    SR bins 15-19: data {d}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(d-b)/sg:.2f}')
np.savez(OUT + ('weights6cutC.npz' if TAG == 'dr005' else f'weights6cutC_{TAG}.npz'), m=m, p=p, err=err)
