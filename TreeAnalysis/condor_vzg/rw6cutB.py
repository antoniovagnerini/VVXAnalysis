"""Weight fit with the lepton-photon cleaning cut min dR(l,gamma) > 0.05, using the BDT shape of the 6 control regions.
Poisson likelihood over (20 BDT bins x 40 idx) per region; regions: wp80 m_jj sidebands (on/off-Z, from the rwTree, cut applied)
and CR2P_1F (on/off-Z, round-rw fills, cut neglected there). SR and VR are not used.
CR2P_1F enters summed over BDT. Variant A: DY/Zgamma weights per idx + DY scale a_F.  Variant B: A + Zgamma BDT-shape modifier 1 + p1*x + p2*(3x^2-1)/2.
usage: python3 rw6cutB.py [cut]"""
import numpy as np, sys
from scipy.optimize import minimize
import rw_load as L, rwt_inputs as R
CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
OUT = R.T + '/results_rwt/analysis/'; NB = 40; NX = 20
W6 = np.load(R.T + '/results_rw/rwfit/weights6_nosig.npz')
a = R.load(); isd = a['proc'] == 'data'; wraw = a['w'].astype(float)
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = np.where(a['mll'] < 80, 'off', 'on')
bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, NX - 1); keep = a['dRlg_min'] > CUT
X = 0.5*(R.EDGES[1:] + R.EDGES[:-1])
def h2(sel, w):
    v = np.zeros((NX, NB)); np.add.at(v, (bx[sel], ix[sel]), w[sel]); return v
REGS = []
for r in (0, 2):
    for z in ('on', 'off'):
        s = (a['cat'] == 0) & (a['reg'] == r) & (zc == z) & keep
        REGS.append({'data': h2(s & isd, wraw), 'F': False, **{p: h2(s & (a['proc'] == p), wraw) for p in ('DY', 'ZG', 'TT')}})
H = L.load()
def merge(x):
    x = x.reshape(x.shape[:-1] + (11, 4)); x = np.concatenate([x[..., :9, :], x[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return x.reshape(x.shape[:-2] + (40,))
for z in ('on', 'off'):
    # CR2P_1F summed over BDT (its BDT shape is driven by the fake-photon MVA modelling): one row, applied with m = 1
    k = ('F', 'SR', z, 'w0'); REGS.append({'data': merge(H[k]['data'][0]).sum(0, keepdims=True), 'F': True, **{p: merge(H[k][p][0]).sum(0, keepdims=True) for p in ('DY', 'ZG', 'TT')}})
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4); GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
NZ = 23
def mod(p1, p2): return np.clip(1 + p1*X + p2*0.5*(3*X**2 - 1), 0.05, None)
def unpack(par, B):
    wdy, wzg, aF = par[:NB], par[NB:NB+NZ][GZ], par[NB+NZ]
    m = mod(par[NB+NZ+1], par[NB+NZ+2]) if B else np.ones(NX)
    return wdy, wzg, aF, m
def nll(par, B):
    wdy, wzg, aF, m = unpack(par, B); t = 0.
    for d in REGS:
        mm = 1. if d['F'] else m[:, None]
        mu = (aF if d['F'] else 1.)*wdy*d['DY'] + mm*wzg*d['ZG'] + d['TT']; mu = np.maximum(mu, 1e-9)
        t += np.sum(mu - d['data']*np.log(mu))
    return t
def fit(B):
    p0 = np.concatenate([W6['wdy'], W6['wzg'][np.unique(GZ, return_index=True)[1]], [1.]] + ([[0., 0.]] if B else []))
    bnd = [(0.01, 8.)]*(NB + NZ) + [(0.1, 5.)] + ([(-0.9, 0.9), (-0.9, 0.9)] if B else [])
    r = minimize(nll, p0, args=(B,), method='L-BFGS-B', bounds=bnd, options={'maxiter': 20000, 'maxfun': 2000000})
    # uncertainties from the numerical Hessian of the NLL
    n = len(r.x); h = 1e-4*np.maximum(np.abs(r.x), 1e-2); Hs = np.zeros((n, n)); f0 = nll(r.x, B)
    g = lambda x: np.array([(nll(x + np.eye(n)[i]*h[i], B) - nll(x - np.eye(n)[i]*h[i], B))/(2*h[i]) for i in range(n)])
    for i in range(n):
        Hs[i] = (g(r.x + np.eye(n)[i]*h[i]) - g(r.x - np.eye(n)[i]*h[i]))/(2*h[i])
    cov = np.linalg.pinv(0.5*(Hs + Hs.T)); return r.x, np.sqrt(np.clip(np.diag(cov), 0, None)), r.fun, r.success
def dev(par, B):   # Poisson deviance and number of non-empty bins
    wdy, wzg, aF, m = unpack(par, B); t = 0.; nb = 0
    for d in REGS:
        mm = 1. if d['F'] else m[:, None]
        mu = np.maximum((aF if d['F'] else 1.)*wdy*d['DY'] + mm*wzg*d['ZG'] + d['TT'], 1e-9); n = d['data']
        t += 2*np.sum(mu - n + np.where(n > 0, n*np.log(np.where(n > 0, n, 1)/mu), 0.)); nb += int((mu > 1e-6).sum())
    return t, nb
def evw(wd, wz, m):
    w = wraw.copy(); dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'; w[dy] *= wd[ix[dy]]; w[zg] *= wz[ix[zg]]*m[bx[zg]]; return w
W5 = np.load(OUT + 'weights6cut_dr005.npz')
res = {'cut, BDT-summed (previous)': (W5['wdy'], W5['wzg'], np.ones(NX), W5['a'][0])}
for B, lab in ((False, 'cut, BDT shape (A)'), (True, 'cut, BDT shape + Zg modifier (B)')):
    par, err, f, ok = fit(B); wdy, wzg, aF, m = unpack(par, B); dv, nb = dev(par, B)
    print(f'{lab}: converged {ok}  deviance {dv:.0f} / {nb - len(par)} dof   a_F {aF:.3f}+-{err[NB+NZ]:.3f}' +
          (f'   Zg modifier p1 {par[NB+NZ+1]:+.3f}+-{err[NB+NZ+1]:.3f}  p2 {par[NB+NZ+2]:+.3f}+-{err[NB+NZ+2]:.3f}  -> m(BDT) at -0.9/0/0.5/0.9: ' +
             ' '.join(f'{v:.2f}' for v in mod(par[NB+NZ+1], par[NB+NZ+2])[[0, 8, 13, 19]]) if B else ''))
    print('   mean weights by n_jets: DY ' + ' '.join(f'{wdy.reshape(10,4)[:, j].mean():.2f}' for j in range(4)) + '   Zgamma ' + ' '.join(f'{wzg.reshape(10,4)[:, j].mean():.2f}' for j in range(4)))
    res[lab] = (wdy, wzg, m, aF)
    np.savez(OUT + ('weights6cutB.npz' if B else 'weights6cutA.npz'), wdy=wdy, wzg=wzg, m=m, a=np.array([aF]), par=par, err=err)
print('\nclosure: shape chi2/19, data/MC (MC normalised) in BDT 0-5 / 6-10 / 11-14 / 15-19  [absolute data/MC]   -- all with dR > %.2f' % CUT)
s = R.REG['SR'](a) & keep; sig = a['proc'] == 'VZG'
for lab, (wd, wz, m, aF) in res.items():
    w = evw(wd, wz, m); print(f' {lab}')
    for rn, rf in R.REG.items():
        ss = rf(a) & keep; ch, g = R.bdt_shape(a, ss, w)
        print(f'    {rn:5s} {ch:6.1f}   ' + ' '.join(f'{x:.3f}' for x in g) + f'   [{ss[isd].sum()/w[ss & ~isd].sum():.3f}]')
    t = bx >= 15; d = (s & isd & t).sum(); b = w[s & ~isd & ~sig & t].sum(); sg = w[s & sig & t].sum()
    print(f'    SR bins 15-19: data {d}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(d-b)/sg:.2f}')
