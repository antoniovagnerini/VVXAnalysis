"""Joint 6-region weight fit with min dR(l,gamma) > 0.05, comparing parametrisations of the DY / Zgamma weights:
  v3      : w(Z-pT x n_jets)  [DY 40, Zg 23 params]           (as rw6cut, re-fitted in this likelihood)
  pt      : w(Z-pT) only      [DY 10, Zg 10]
  ptHT    : w(Z-pT) x f(HT)   [DY 10+5, Zg 10+5]  -- n_jets dependence replaced by HT = pT(llJJgamma)
  ptHTzg  : w(Z-pT) for DY and Zg, f(HT) on Zg only
  v3HT    : w(Z-pT x n_jets) x f(HT) for DY and Zg
Observables: 4 wp80 sidebands (SBlo/SBhi x m_ll on/off Z) binned in (Z-pT x n_jets) x HT (40 x 6), and CR2P_1F (fills; no HT in
the fills -> the HT factor enters there averaged per (Z-pT x n_jets) bin with the wp80-sideband MC HT distribution, per process).
Poisson deviance with Barlow-Beeston-lite MC stat (bins without MC dropped); tt fixed, signal excluded; a_F scales DY in CR2P_1F.
Closure: BDT shape in SBhi/SBlo/VR/SR, n_jets and HT data/MC; card inputs saved as weights6cut_<model>.npz (make_cut_card.py)."""
import numpy as np, sys
from scipy.optimize import least_squares
import rw_load as L, rwt_inputs as R
CUT = 0.05; OUT = R.T + '/results_rwt/analysis/'; NB = 40
HTE = np.array([0., 15., 30., 50., 80., 130., 1e5]); NH = 6
W6 = np.load(R.T + '/results_rw/rwfit/weights6_nosig.npz')
a = R.load(); isd = a['proc'] == 'data'; wraw = a['w'].astype(float); keep = a['dRlg_min'] > CUT
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = a['mll'] < 80
ht = a['in'][:, R.NAMES.index('HT')]; hb = np.clip(np.digitize(ht, HTE) - 1, 0, NH - 1)
dy, zg, tt, sig = (a['proc'] == p for p in ('DY', 'ZG', 'TT', 'VZG'))
bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19)
def h2(sel, w):
    v = np.zeros((NB, NH)); e = np.zeros((NB, NH)); np.add.at(v, (ix[sel], hb[sel]), w[sel]); np.add.at(e, (ix[sel], hb[sel]), w[sel]**2); return v, e
T = []
for r in (0, 2):
    for z in (True, False):
        s = (a['cat'] == 0) & (a['reg'] == r) & (zc == z) & keep
        d = {'data': h2(s & isd, wraw)[0]}
        for p, m in (('DY', dy), ('ZG', zg), ('TT', tt)): d[p], d['v' + p] = h2(s & m, wraw)
        T.append(d)
HTsh = {p: sum(d[p] for d in T) for p in ('DY', 'ZG')}            # MC HT distribution per (Z-pT x n_jets) bin, sidebands
H = L.load()
def merge(x):
    x = x.reshape(x.shape[:-1] + (11, 4)); x = np.concatenate([x[..., :9, :], x[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return x.reshape(x.shape[:-2] + (40,))
F = []
for z in ('on', 'off'):
    k = ('F', 'SR', z, 'w0'); d = {'data': merge(H[k]['data'][0].sum(0))}
    for p in ('DY', 'ZG', 'TT'): d[p], d['v' + p] = merge(H[k][p][0].sum(0)), merge(H[k][p][1].sum(0))
    F.append(d)
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4); GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
MODELS = {'v3': (np.arange(NB), GZ, False, False), 'pt': (np.arange(NB)//4, np.arange(NB)//4, False, False),
          'ptHT': (np.arange(NB)//4, np.arange(NB)//4, True, True), 'ptHTzg': (np.arange(NB)//4, np.arange(NB)//4, False, True),
          'v3HT': (np.arange(NB), GZ, True, True)}
def dev(d, mu, v2):
    """Poisson deviance with Barlow-Beeston-lite: per-bin MC scale beta ~ Gauss(1, s), s^2 = v2/mu^2, profiled analytically"""
    mu = np.maximum(mu, 1e-9); s2 = np.maximum(v2, 1e-12)/mu**2; q = mu*s2 - 1.
    beta = 0.5*(-q + np.sqrt(q*q + 4*d*s2)); bm = np.maximum(beta*mu, 1e-9)
    t = 2*(bm - d + np.where(d > 0, d*np.log(np.maximum(d, 1e-300)/bm), 0.)) + (beta - 1)**2/s2
    return np.sign(d - mu)*np.sqrt(np.maximum(t, 0.))
def setup(name):
    gd, gz, hd, hz = MODELS[name]; nd, nz = gd.max() + 1, gz.max() + 1; nhd, nhz = (NH - 1)*hd, (NH - 1)*hz
    def unpack(p):
        wd, wz = p[:nd][gd], p[nd:nd+nz][gz]; o = nd + nz
        fd = np.concatenate([[1.], p[o:o+nhd]]) if hd else np.ones(NH); o += nhd
        fz = np.concatenate([[1.], p[o:o+nhz]]) if hz else np.ones(NH); o += nhz
        return wd, wz, fd, fz, p[o]
    def resid(p):
        wd, wz, fd, fz, aF = unpack(p); out = []
        for d in T:
            md, mz = wd[:, None]*fd[None, :], wz[:, None]*fz[None, :]
            pr = md*d['DY'] + mz*d['ZG'] + d['TT']; v2 = md**2*d['vDY'] + mz**2*d['vZG'] + d['vTT']
            m = d['DY'] + d['ZG'] + d['TT'] > 0; out.append(dev(d['data'][m], pr[m], v2[m]))
        avd = np.where(HTsh['DY'].sum(1) > 0, HTsh['DY'] @ fd / np.maximum(HTsh['DY'].sum(1), 1e-12), 1.)
        avz = np.where(HTsh['ZG'].sum(1) > 0, HTsh['ZG'] @ fz / np.maximum(HTsh['ZG'].sum(1), 1e-12), 1.)
        for d in F:
            md, mz = aF*wd*avd, wz*avz
            pr = md*d['DY'] + mz*d['ZG'] + d['TT']; v2 = md**2*d['vDY'] + mz**2*d['vZG'] + d['vTT']
            m = d['DY'] + d['ZG'] + d['TT'] > 0; out.append(dev(d['data'][m], pr[m], v2[m]))
        return np.concatenate(out)
    n = nd + nz + nhd + nhz + 1; return unpack, resid, n
def evw(wd, wz, fd, fz):
    w = wraw.copy(); w[dy] *= wd[ix[dy]]*fd[hb[dy]]; w[zg] *= wz[ix[zg]]*fz[hb[zg]]; return w
w_old = wraw.copy(); w_old[dy] *= W6['wdy'][ix[dy]]; w_old[zg] *= W6['wzg'][ix[zg]]
def shape_groups(s, w, var, edges):
    d = np.histogram(var[s & isd], edges)[0].astype(float); m = np.histogram(var[s & ~isd], edges, weights=w[s & ~isd])[0]
    m2 = np.histogram(var[s & ~isd], edges, weights=w[s & ~isd]**2)[0]; sc = d.sum()/m.sum()
    return np.sum((d - sc*m)**2/(d + sc*sc*m2)), d/(sc*np.maximum(m, 1e-12))
models = sys.argv[1:] or list(MODELS)
for name in models:
    unpack, resid, n = setup(name)
    p0 = np.ones(n); res = least_squares(resid, p0, bounds=(np.full(n, 0.02), np.full(n, 8.)), x_scale='jac')
    wd, wz, fd, fz, aF = unpack(res.x); chi2 = (res.fun**2).sum(); ndf = res.fun.size - n
    J = res.jac; cov = np.linalg.pinv(J.T @ J); err = np.sqrt(np.clip(np.diag(cov), 0, None))
    w = evw(wd, wz, fd, fz)
    print(f'\n===== {name}: chi2/ndf {chi2:.1f}/{ndf} ({n} params)   a_F {aF:.3f}+-{err[-1]:.3f}')
    for p, f, m in (('DY', fd, dy), ('Zg', fz, zg)):
        if not np.allclose(f, 1):
            sb = np.any([(a['cat'] == 0) & (a['reg'] == r) for r in (0, 2)], axis=0) & keep & m
            ff = f/np.average(f[hb[sb]], weights=w[sb]/f[hb[sb]])
            print(f'   f_{p}(HT) bins ' + ' '.join(f'{HTE[i]:.0f}-{HTE[i+1]:.0f}' for i in range(NH - 1)) + '+: ' + ' '.join(f'{v:.2f}' for v in ff))
    print('   region  BDT chi2/19  low/mid/midhi/top     [abs]    nJ chi2/3  data/MC nJ=2/3/4/>=5     HT chi2/5')
    for rn, rf in R.REG.items():
        s = rf(a) & keep; ch, g = R.bdt_shape(a, s, w)
        cj, rj = shape_groups(s, w, np.minimum(a['nJ'], 5).astype(float), np.array([1.5, 2.5, 3.5, 4.5, 5.5]))
        ch_ht, _ = shape_groups(s, w, ht, HTE)
        print(f'   {rn:5s}   {ch:6.1f}   ' + ' '.join(f'{x:.3f}' for x in g) + f'  [{s[isd].sum()/w[s & ~isd].sum():.3f}]   {cj:6.1f}   '
              + ' '.join(f'{x:.2f}' for x in rj) + f'   {ch_ht:6.1f}')
    s = R.REG['SR'](a) & keep; t = bx >= 15
    dd = (s & isd & t).sum(); b = w[s & ~isd & ~sig & t].sum(); sg = w[s & sig & t].sum()
    print(f'   SR bins 15-19: data {dd}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(dd-b)/sg:.2f}   all bins: data {(s & isd).sum()}  B {w[s & ~isd & ~sig].sum():.1f}')
    s0 = R.REG['SR'](a); out = {'wdy': wd, 'wzg': wz, 'fdy': fd, 'fzg': fz, 'a': np.array([aF]), 'chi2': chi2, 'ndf': ndf, 'HTE': HTE}
    out['data_SR'] = np.histogram(a['bdt'][s0 & keep & isd], R.EDGES)[0].astype(float)
    for p in ('VZG', 'TT', 'ZG', 'DY'):
        sp = s0 & (a['proc'] == p)
        o = np.histogram(a['bdt'][sp], R.EDGES, weights=w_old[sp])[0]; nn = np.histogram(a['bdt'][sp & keep], R.EDGES, weights=w[sp & keep])[0]
        out['R_' + p] = np.where(o > 0, nn/np.where(o > 0, o, 1), 1.); out['old_' + p] = o
    np.savez(OUT + f'weights6cut_{name}.npz', **out)
