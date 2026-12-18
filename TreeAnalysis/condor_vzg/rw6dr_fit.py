"""6-region weight fit with a separate DY scale for photons close to a lepton (min dR(l,gamma) < 0.4):
  data = a_cat * w_b^DY * (c_close * DY_close + DY_far) + w_b^Zg * Zg + tt
c_close: one global factor (mode 'global') or one per n_jets (mode 'nj'). DY_close from the round-2 fills (RWD_d0).
Prints chi2, c_close, closure in the wp80 SR and in the VR (band, m_jj window) per BDT group; saves rwfit/weights6dr_<mode>.npz.
usage: python3 rw6dr_fit.py <global|nj>"""
import numpy as np, sys, io, contextlib
from scipy.optimize import least_squares
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L, rw2_load as L2
    from rw_fit import merge, GZ, NZ, NB, OUT
mode = sys.argv[1]
H = L.load(); S = L2.load()
REG = [(c, r, z) for c, r in (('F', 'SR'), ('T', 'SBlo'), ('T', 'SBhi')) for z in ('on', 'off')]
def proj(k, p): v, e = H[k + ('w0',)][p]; return merge(v.sum(0)), merge(e.sum(0))
def projc(k, p): v, e = S[('RWD', 'd0') + k + ('w0',)][p]; return merge(v.sum(0)), merge(e.sum(0))
R = {k: [proj(k, p) for p in ('data', 'DY', 'ZG', 'TT')] + [projc(k, 'DY')] for k in REG}
NC = 1 if mode == 'global' else 4
cvec = lambda par: np.tile(par[NB+NZ:NB+NZ+NC], 40 // NC) if NC == 4 else np.full(NB, par[NB+NZ])
wzg = lambda par: par[NB:NB+NZ][GZ]
def comp(par, k):
    (d, _), (dy, vdy), (zg, vzg), (tt, vtt), (dyc, vdyc) = R[k]; a = par[-1] if k[0] == 'F' else 1.
    c = cvec(par); dyeff = c*dyc + (dy - dyc); vdyeff = c**2*vdyc + (vdy - vdyc)
    pr = a*par[:NB]*dyeff + wzg(par)*zg + tt
    return d, pr, np.maximum(d, 1.) + (a*par[:NB])**2*vdyeff + wzg(par)**2*vzg + vtt
resid = lambda par: np.concatenate([(lambda d, p, v: (d - p)/np.sqrt(v))(*comp(par, k)) for k in REG])
p0 = np.concatenate([np.full(NB, .85), np.ones(NZ), np.ones(NC), [1.]])
res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ+NC), [.1]]), np.full(NB+NZ+NC+1, 5.)))
par = res.x; cov = np.linalg.pinv(res.jac.T @ res.jac); err = np.sqrt(np.clip(np.diag(cov), 0, None))
chi2 = (res.fun**2).sum(); ndf = res.fun.size - par.size
print(f'[{mode}] chi2/ndf {chi2:.1f}/{ndf}  a_F {par[-1]:.3f}+-{err[-1]:.3f}  c_close ' + ' '.join(f'{x:.3f}+-{e:.3f}' for x, e in zip(par[NB+NZ:NB+NZ+NC], err[NB+NZ:NB+NZ+NC])))
for k in REG:
    d, pr, v = comp(par, k); print(f'   {k}  chi2 {np.sum((d-pr)**2/v):6.1f}/40')
WDY, WZG = par[:NB], wzg(par); C = cvec(par)
print('   DY weights avg by nJ:', np.round(WDY.reshape(10, 4).mean(0), 3), ' Zg:', np.round(WZG.reshape(10, 4).mean(0), 3))
np.savez(OUT + f'weights6dr_{mode}.npz', wdy=WDY, wzg=WZG, edy=err[:NB], ezg=err[NB:NB+NZ][GZ], c=par[NB+NZ:NB+NZ+NC],
         ec=err[NB+NZ:NB+NZ+NC], a=par[-1:], chi2=chi2, ndf=ndf, cov=cov, mode=mode)
# closure (BDT groups) in the wp80 SR and in the VR (band), with and without the close-photon scale
W6 = np.load(OUT + 'weights6_nosig.npz')
G = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]
def pred(cat, w):
    t = lambda p: sum(merge(H[(cat, 'SR', z, 'w0')][p][0]) for z in ('on', 'off'))
    tc = sum(merge(S[('RWD', 'd0', cat, 'SR', z, 'w0')]['DY'][0]) for z in ('on', 'off'))
    dy, zg = t('DY'), t('ZG')
    c = cvec(par) if w is None else np.ones(NB)
    ww = W6 if w is not None else {'wdy': WDY, 'wzg': WZG}
    dyw = (ww['wdy']*(c*tc + dy - tc)).sum(1)
    return t('data').sum(1), dyw + (zg*ww['wzg']).sum(1) + t('TT').sum(1) + t('VZG').sum(1), t('VZG').sum(1)
for cat, nm in (('T', 'wp80 SR '), ('B', 'VR      ')):
    for lab, w in (('6-region       ', W6), ('6-region + dR  ', None)):
        d, p, s = pred(cat, w); sh = p*d.sum()/p.sum(); x = slice(18, 20)
        print(f'   {nm} {lab} norm {d.sum()/p.sum():.3f} | groups ' + ' '.join(f'{d[g].sum()/p[g].sum():.3f}' for g in G) +
              f' | shape ' + ' '.join(f'{d[g].sum()/sh[g].sum():.3f}' for g in G) + f' | shape chi2 {np.sum((d-sh)**2/np.maximum(d,1)):.0f}/19' +
              (f' | (d-B)/S 18-19 {(d[x].sum()-(p[x].sum()-s[x].sum()))/s[x].sum():.2f}' if cat == 'T' else ''))
