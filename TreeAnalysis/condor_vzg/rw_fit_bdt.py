"""Variant of rw_fit.py that also uses the BDT-score shape of each control region (idea 1).
Same parameters: wDY, wZG per (reco Z pT x n_jets) bin (Zgamma >=4 jets in 3 Z-pT groups), a_B, a_F.
Residuals per (region, BDT group, bin) with BDT groups 0-5 / 6-10 / 11-14 / 15-19, Pearson chi2 with
variance = max(pred, 0.5) + MC stat. Fit regions: all except T_SR (closure).
Output: results_rw/rwfit/weights_bdt.npz"""
import numpy as np
from scipy.optimize import least_squares
import rw_load as L
import os
# Signal (VZG) in the CR model: excluded by default from round 2 on (contamination <= 0.6%, avoids any dependence on mu).
# VZG_RW_SIG=1 reproduces the round-1 weights (weights.npz, used on the slides).
INCLUDE_SIG = os.environ.get('VZG_RW_SIG', '0') == '1'
SUFFIX = '' if INCLUDE_SIG else '_nosig'
H = L.load()
OUT = L.BASE.replace('Run2/VZGAnalyzer_SR2P/', 'rwfit/')
def merge(a):
    a = a.reshape(a.shape[:-1] + (11, 4))
    a = np.concatenate([a[..., :9, :], a[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return a.reshape(a.shape[:-2] + (40,))
GRP = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]
def grp(a): return np.stack([a[s].sum(axis=0) for s in GRP])          # [4, 40]
NB, NG = 40, len(GRP)
regs = [(c, r, z) for c in 'TBF' for r in ('SBlo', 'SR', 'SBhi') for z in ('on', 'off') if (c, r) != ('T', 'SR')]
def get(k, p):
    v, e = H[k + ('w0',)][p]
    return grp(merge(v)), grp(merge(e))
D, DY, ZG, OT, VAR = {}, {}, {}, {}, {}
for k in regs:
    D[k] = get(k, 'data')[0]
    DY[k], vdy = get(k, 'DY'); ZG[k], vzg = get(k, 'ZG')
    tt, vtt = get(k, 'TT'); vz, vvz = get(k, 'VZG')
    OT[k] = tt + (vz if INCLUDE_SIG else 0.*vz); VAR[k] = (vdy, vzg, vtt + (vvz if INCLUDE_SIG else 0.*vvz))
cats = {'B': 0, 'F': 1}
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4)
    GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
NZ = 23
def wzg_of(par): return par[NB:NB+NZ][GZ]
def pred(par, k):
    a = 1. if k[0] == 'T' else par[NB+NZ+cats[k[0]]]
    return a*par[:NB]*DY[k] + wzg_of(par)*ZG[k] + OT[k], a
def resid(par):
    out = []
    for k in regs:
        pr, a = pred(par, k)
        vdy, vzg, vot = VAR[k]
        var = np.maximum(pr, 0.5) + (a*par[:NB])**2*vdy + wzg_of(par)**2*vzg + vot
        out.append(((D[k] - pr)/np.sqrt(var)).ravel())
    return np.concatenate(out)
p0 = np.concatenate([np.full(NB, 0.85), np.ones(NZ), [1., 1.]])
res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ), [0.1, 0.1]]), np.concatenate([np.full(NB+NZ, 5.), [5., 5.]])))
par = res.x
J = res.jac; cov = np.linalg.pinv(J.T @ J); err = np.sqrt(np.clip(np.diag(cov), 0, None))
chi2 = (res.fun**2).sum(); ndf = int((np.concatenate([D[k].ravel() for k in regs]) > 0).sum()) - par.size
print(f'fit (BDT shape): chi2/ndf(non-empty cells) = {chi2:.1f}/{ndf}   a_B = {par[NB+NZ]:.3f} +- {err[NB+NZ]:.3f}   a_F = {par[NB+NZ+1]:.3f} +- {err[NB+NZ+1]:.3f}')
WZG, EZG = wzg_of(par), err[NB:NB+NZ][GZ]
zl = ['0-25','25-50','50-75','75-100','100-125','125-150','150-200','200-250','250-300','300-650']
for name, w, e in (('wDY', par[:NB], err[:NB]), ('wZG', WZG, EZG)):
    print(f'\n{name}  (rows Z pT, cols n_jets 2 / 3 / 4 / >=5)')
    for i in range(10):
        print(f'  {zl[i]:>8s} ' + '  '.join(f'{w[i*4+j]:5.2f}+-{e[i*4+j]:4.2f}' for j in range(4)))
print('\nper region: chi2 (cells)  and data/fit per BDT group')
r = res.fun.reshape(len(regs), NG*NB)
for k, rr in zip(regs, r):
    pr, a = pred(par, k)
    print(f'  {k[0]} {k[1]:4s} {k[2]:3s} chi2 {np.sum(rr**2):7.1f}   ' + '  '.join(f'{D[k][g].sum()/max(pr[g].sum(),1e-9):5.2f}' for g in range(NG)))
np.savez(OUT + 'weights_bdt' + SUFFIX + '.npz', wdy=par[:NB], wzg=WZG, edy=err[:NB], ezg=EZG, a=par[NB+NZ:], chi2=chi2, ndf=ndf)
