"""6-region DY/Zgamma weight fit with an extra Delta R(l,gamma) correction c_k for all MC (k: <0.2, 0.2-0.5, >=0.5 fixed to 1).
wp80 sideband regions (T SBlo/SBhi, on/off-Z) are built from the per-event rwTree (round rwt) split in Delta R;
the CR2P_1F regions (F SR on/off) come from the round-rw fills (photons there are ~98% far from the leptons: c = 1).
Writes results_rwt/analysis/weights6dR.npz (+ SR per-process, per-BDT-bin template factors for the card) and prints closure."""
import numpy as np, sys
from scipy.optimize import least_squares
import rw_load as L, rwt_inputs as R
OUT = R.T + '/results_rwt/analysis/'
DRE = np.array([0., 0.2, 0.5, 99.]); NK = 3; NB = 40
W6 = np.load(R.T + '/results_rw/rwfit/weights6_nosig.npz')
a = R.load(); isd = a['proc'] == 'data'
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); kd = np.clip(np.digitize(a['dRlg_min'], DRE) - 1, 0, NK - 1)
zc = np.where(a['mll'] < 80, 'off', 'on')
def h2(sel, w):  # [idx 40, dR 3]
    v = np.zeros((NB, NK)); e = np.zeros((NB, NK))
    np.add.at(v, (ix[sel], kd[sel]), w[sel]); np.add.at(e, (ix[sel], kd[sel]), w[sel]**2); return v, e
TREG = [(r, z) for r in (0, 2) for z in ('on', 'off')]
D, M, V = {}, {}, {}
for r, z in TREG:
    s = (a['cat'] == 0) & (a['reg'] == r) & (zc == z)
    D[(r, z)] = h2(s & isd, a['w'].astype(float))[0]
    for p in ('DY', 'ZG', 'TT'):
        M[(r, z, p)], V[(r, z, p)] = h2(s & (a['proc'] == p), a['w'].astype(float))
H = L.load()
def merge(x):
    x = x.reshape(x.shape[:-1] + (11, 4)); x = np.concatenate([x[..., :9, :], x[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return x.reshape(x.shape[:-2] + (40,))
FD, FM, FV = {}, {}, {}
for z in ('on', 'off'):
    k = ('F', 'SR', z, 'w0'); FD[z] = merge(H[k]['data'][0].sum(0))
    for p in ('DY', 'ZG', 'TT'): FM[(z, p)] = merge(H[k][p][0].sum(0)); FV[(z, p)] = merge(H[k][p][1].sum(0))
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4); GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
NZ = 23
def unpack(par, fixc):
    wdy, wzg, aF = par[:NB], par[NB:NB+NZ][GZ], par[NB+NZ]
    c = np.array([1., 1., 1.]) if fixc else np.array([par[NB+NZ+1], par[NB+NZ+2], 1.])
    return wdy, wzg, aF, c
def resid(par, fixc):
    wdy, wzg, aF, c = unpack(par, fixc); out = []
    for r, z in TREG:
        pr = c*(wdy[:, None]*M[(r, z, 'DY')] + wzg[:, None]*M[(r, z, 'ZG')] + M[(r, z, 'TT')])
        var = np.maximum(D[(r, z)], 1.) + c**2*(wdy[:, None]**2*V[(r, z, 'DY')] + wzg[:, None]**2*V[(r, z, 'ZG')] + V[(r, z, 'TT')])
        out.append(((D[(r, z)] - pr)/np.sqrt(var)).ravel())
    for z in ('on', 'off'):
        pr = aF*wdy*FM[(z, 'DY')] + wzg*FM[(z, 'ZG')] + FM[(z, 'TT')]
        var = np.maximum(FD[z], 1.) + (aF*wdy)**2*FV[(z, 'DY')] + wzg**2*FV[(z, 'ZG')] + FV[(z, 'TT')]
        out.append((FD[z] - pr)/np.sqrt(var))
    return np.concatenate(out)
def fit(fixc):
    p0 = np.concatenate([np.full(NB, 0.85), np.ones(NZ), [1.2, 1., 1.]])
    lo = np.concatenate([np.zeros(NB+NZ), [0.1, 0.2, 0.2]]); hi = np.concatenate([np.full(NB+NZ, 5.), [5., 3., 3.]])
    r = least_squares(resid, p0, bounds=(lo, hi), args=(fixc,))
    J = r.jac; keep = np.abs(J).sum(0) > 0
    cov = np.zeros((len(p0), len(p0))); cov[np.ix_(keep, keep)] = np.linalg.pinv(J[:, keep].T @ J[:, keep])
    return r.x, np.sqrt(np.clip(np.diag(cov), 0, None)), (r.fun**2).sum(), r.fun.size - keep.sum()
p1, e1, c1, n1 = fit(True); p2, e2, c2, n2 = fit(False)
w1dy, w1zg, aF1, _ = unpack(p1, True); wdy, wzg, aF, c = unpack(p2, False)
print(f'check (no dR correction, tree-based sidebands): chi2/ndf {c1:.1f}/{n1}  a_F {aF1:.3f}   max|wDY-w6| {np.max(np.abs(w1dy-W6["wdy"])):.3f}  max|wZG-w6| {np.max(np.abs(w1zg-W6["wzg"])):.3f}')
print(f'with dR correction: chi2/ndf {c2:.1f}/{n2}  a_F {aF:.3f}+-{e2[NB+NZ]:.3f}   c(<0.2) {c[0]:.3f}+-{e2[NB+NZ+1]:.3f}   c(0.2-0.5) {c[1]:.3f}+-{e2[NB+NZ+2]:.3f}   c(>=0.5) = 1')
tw = lambda W, x: (W['wdy'] if isinstance(W, dict) else W[0], W['wzg'] if isinstance(W, dict) else W[1])
for nm, (wd, wz) in (('6-region', (W6['wdy'], W6['wzg'])), ('6-region + dR', (wdy, wzg))):
    print(f'{nm:14s} SR-weighted mean wDY/wZG by nJ: ' + ' '.join(f'{(wd.reshape(10,4)[:, j]).mean():.2f}/{(wz.reshape(10,4)[:, j]).mean():.2f}' for j in range(4)))
def evw(wd, wz, cc):
    w = a['w'].astype(float).copy(); dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'
    w[dy] *= wd[ix[dy]]; w[zg] *= wz[ix[zg]]; w[~isd] *= cc[kd[~isd]]; return w
w_old = evw(W6['wdy'], W6['wzg'], np.ones(3)); w_new = evw(wdy, wzg, c)
print('\nclosure: shape chi2/19 and data/MC (MC normalised) in BDT 0-5 / 6-10 / 11-14 / 15-19;  [absolute data/MC]')
for rn, rf in R.REG.items():
    s = rf(a); row = []
    for w in (w_old, w_new):
        ch, g = R.bdt_shape(a, s, w); ab = s[isd].sum() / w[s & ~isd].sum()
        row.append(f'{ch:5.1f}  ' + ' '.join(f'{x:.3f}' for x in g) + f'  [{ab:.3f}]')
    print(f'{rn:5s} old: {row[0]}   new: {row[1]}')
# SR (wp80, all m_ll) top-bin excess with the new model
s = R.REG['SR'](a); sig = s & (a['proc'] == 'VZG'); bins = np.digitize(a['bdt'], R.EDGES) - 1
for lab, w in (('old', w_old), ('new', w_new)):
    t = bins >= 15; d = (s & isd & t).sum(); b = w[s & ~isd & ~(a['proc'] == 'VZG') & t].sum(); sg = w[sig & t].sum()
    print(f'SR bins 15-19 {lab}: data {d}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(d-b)/sg:.2f}')
# card template factors: per process, per BDT bin, new/old weighted yield in the SR
Rf = {}
for p in ('VZG', 'TT', 'ZG', 'DY'):
    sp = s & (a['proc'] == p)
    o = np.histogram(a['bdt'][sp], R.EDGES, weights=w_old[sp])[0]; n = np.histogram(a['bdt'][sp], R.EDGES, weights=w_new[sp])[0]
    Rf[p] = np.where(o > 0, n / np.where(o > 0, o, 1), 1.)
    print(f'card factor {p:3s}: total {n.sum()/o.sum():.3f}  bins 0-5 {n[:6].sum()/o[:6].sum():.3f}  6-14 {n[6:15].sum()/o[6:15].sum():.3f}  15-19 {n[15:].sum()/o[15:].sum():.3f}')
np.savez(OUT + 'weights6dR.npz', wdy=wdy, wzg=wzg, a=np.array([aF]), c=c, err=e2, chi2=c2, ndf=n2,
         R_VZG=Rf['VZG'], R_TT=Rf['TT'], R_ZG=Rf['ZG'], R_DY=Rf['DY'])
