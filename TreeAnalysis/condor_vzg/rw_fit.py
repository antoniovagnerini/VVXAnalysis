"""Simultaneous fit of DY and Zgamma weights per (reco Z pT x n_jets) bin over the reweighting regions.
Model per region r (cat c, m_jj region, m_ll class) and bin b:
    data = a_c * wDY_b * DY + wZG_b * ZG + TT + VZG      (MC without Z-pT weights, 'w0'; a_T = 1, a_B, a_F free)
Fit regions: every (cat, reg, zc) except T_SR (the SR, kept for closure). Z-pT bins 300-400 and 400-650 merged.
Output: results_rw/rwfit/weights.npz + printout."""
import numpy as np, sys, json
from scipy.optimize import least_squares
import rw_load as L
import os
# Signal (VZG) in the CR model: excluded by default from round 2 on (contamination <= 0.6%, avoids any dependence on mu).
# VZG_RW_SIG=1 reproduces the round-1 weights (weights.npz, used on the slides).
INCLUDE_SIG = os.environ.get('VZG_RW_SIG', '0') == '1'
SUFFIX = '' if INCLUDE_SIG else '_nosig'
H = L.load()
OUT = L.BASE.replace('Run2/VZGAnalyzer_SR2P/', 'rwfit/')
# merged binning: 10 Z-pT bins x 4 nJ
def merge(a):                      # a[..., 44] -> a[..., 40]
    a = a.reshape(a.shape[:-1] + (11, 4))
    a = np.concatenate([a[..., :9, :], a[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return a.reshape(a.shape[:-2] + (40,))
NB = 40
regs = [(c, r, z) for c in 'TBF' for r in ('SBlo', 'SR', 'SBhi') for z in ('on', 'off') if (c, r) != ('T', 'SR')]
def proj(key, p, w='w0'):
    v, e = H[key + (w,)][p]
    return merge(v.sum(axis=0)), merge(e.sum(axis=0))
D, DY, ZG, OT, VAR = {}, {}, {}, {}, {}
for k in regs:
    D[k] = proj(k, 'data')[0]
    DY[k], vdy = proj(k, 'DY'); ZG[k], vzg = proj(k, 'ZG')
    tt, vtt = proj(k, 'TT'); vz, vvz = proj(k, 'VZG')
    OT[k] = tt + (vz if INCLUDE_SIG else 0.*vz)
    VAR[k] = (vdy, vzg, vtt + (vvz if INCLUDE_SIG else 0.*vvz))
cats = {'B': 0, 'F': 1}
# Zgamma parameters: free per bin for 2 and 3 jets; for >=4 jets one weight per Z-pT group 0-75 / 75-150 / 150-650
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4)
    GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
NZ = 23
def wzg_of(par): return par[NB:NB+NZ][GZ]
def pred(par, k):
    wdy, wzg = par[:NB], wzg_of(par)
    a = 1. if k[0] == 'T' else par[NB+NZ + cats[k[0]]]
    return a*wdy*DY[k] + wzg*ZG[k] + OT[k], a
def resid(par):
    out = []
    for k in regs:
        pr, a = pred(par, k)
        vdy, vzg, vot = VAR[k]
        var = np.maximum(D[k], 1.) + (a*par[:NB])**2*vdy + wzg_of(par)**2*vzg + vot
        out.append((D[k] - pr)/np.sqrt(var))
    return np.concatenate(out)
p0 = np.concatenate([np.full(NB, 0.85), np.ones(NZ), [1., 1.]])
res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ), [0.1, 0.1]]), np.concatenate([np.full(NB+NZ, 5.), [5., 5.]])))
par = res.x
J = res.jac; cov = np.linalg.pinv(J.T @ J); err = np.sqrt(np.clip(np.diag(cov), 0, None))
chi2 = (res.fun**2).sum(); ndf = res.fun.size - par.size
print(f'fit: chi2/ndf = {chi2:.1f}/{ndf}   a_B = {par[NB+NZ]:.3f} +- {err[NB+NZ]:.3f}   a_F = {par[NB+NZ+1]:.3f} +- {err[NB+NZ+1]:.3f}')
WZG, EZG = wzg_of(par), err[NB:NB+NZ][GZ]
zl = ['0-25','25-50','50-75','75-100','100-125','125-150','150-200','200-250','250-300','300-650']
for name, w, e in (('wDY', par[:NB], err[:NB]), ('wZG', WZG, EZG)):
    print(f'\n{name}  (rows Z pT [GeV], cols n_jets 2 / 3 / 4 / >=5; Zgamma >=4 jets shared in 3 Z-pT groups)')
    for i in range(10):
        print(f'  {zl[i]:>8s} ' + '  '.join(f'{w[i*4+j]:5.2f}+-{e[i*4+j]:4.2f}' for j in range(4)))
print('\nchi2 per region (ndf = 40 bins):')
r = res.fun.reshape(len(regs), NB)
for k, rr in zip(regs, r):
    pr, a = pred(par, k)
    print(f'  {k[0]} {k[1]:4s} {k[2]:3s} chi2 {np.sum(rr**2):7.1f}   data {D[k].sum():9.0f}  fit {pr.sum():10.1f}  w0-MC {(DY[k]+ZG[k]+OT[k]).sum():10.1f}')
np.savez(OUT + 'weights' + SUFFIX + '.npz', wdy=par[:NB], wzg=WZG, edy=err[:NB], ezg=EZG, a=par[NB+NZ:], chi2=chi2, ndf=ndf)
