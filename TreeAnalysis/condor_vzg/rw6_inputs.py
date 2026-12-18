"""6-region weight fit (CR2P_1F + wp80 SBlo/SBhi, each split at m_ll=80; signal excluded, tt fixed) -> card inputs:
ratios.npz (new/published per BDT bin, for apply_rw.py), rwunc_eig.npz (stat. eigenmodes), rwmethod.npz
(alternatives: 16-region nominal fit, and tt normalisation free in the 6-region fit)."""
import numpy as np, sys, io, contextlib
sys.path.insert(0, '/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg')
from scipy.optimize import least_squares
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, GZ, NZ, NB, OUT
H = L.load(); outdir = sys.argv[1]
def proj(c, r, z, p): return merge(H[(c, r, z, 'w0')][p][0].sum(axis=0)), merge(H[(c, r, z, 'w0')][p][1].sum(axis=0))
def fit(regs, ttfree=False):
    R = {k: tuple(proj(*k, p) for p in ('data', 'DY', 'ZG', 'TT')) for k in regs}
    cats = sorted({c for c, _, _ in regs if c != 'T'}); ci = {c: i for i, c in enumerate(cats)}
    nA = len(cats); n = NB+NZ+nA+(1 if ttfree else 0)
    wzg = lambda par: par[NB:NB+NZ][GZ]
    def resid(par):
        out = []; t = par[-1] if ttfree else 1.
        for k, ((d, _), (dy, vdy), (zg, vzg), (tt, vtt)) in R.items():
            a = 1. if k[0] == 'T' else par[NB+NZ+ci[k[0]]]
            pr = a*par[:NB]*dy + wzg(par)*zg + t*tt
            out.append((d - pr)/np.sqrt(np.maximum(d, 1.) + (a*par[:NB])**2*vdy + wzg(par)**2*vzg + t*t*vtt))
        return np.concatenate(out)
    p0 = np.concatenate([np.full(NB, .85), np.ones(NZ), np.ones(nA + (1 if ttfree else 0))])
    res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ), np.full(n-NB-NZ, .1)]), np.full(n, 5.)))
    cov = np.linalg.pinv(res.jac.T @ res.jac)
    return res.x, cov, wzg, (res.fun**2).sum(), res.fun.size - n
SIX = [(c, r, z) for c, r in (('F', 'SR'), ('T', 'SBlo'), ('T', 'SBhi')) for z in ('on', 'off')]
par, cov, wzg, chi2, ndf = fit(SIX)
print(f'6-region fit chi2/ndf {chi2:.1f}/{ndf}, a_F {par[NB+NZ]:.3f}')
X = {p: sum(merge(H[('T', 'SR', z, 'w0')][p][0]) for z in ('on', 'off')) for p in ('DY', 'ZG')}
P = {p: sum(merge(H[('T', 'SR', z, 'w1')][p][0]) for z in ('on', 'off')).sum(1) for p in ('DY', 'ZG')}
wdy, wz = par[:NB], wzg(par)
yd, yz = X['DY'] @ wdy, X['ZG'] @ wz
def sdiv(n, d):   # bins with no (or negative) MC yield: ratio 1
    return np.where(d > 0, n / np.where(d > 0, d, 1.), 1.)
np.savez(outdir + '/ratios.npz', DY=sdiv(yd, P['DY']), ZG=sdiv(yz, P['ZG']))
print('SR yields DY', round(yd.sum(), 1), 'ZG', round(yz.sum(), 1), '| ZG bins 15-19', round(yz[15:].sum(), 1))
# stat eigenmodes
NP = par.size; A = np.zeros((40, NP))
for b in range(20):
    A[b, :NB] = X['DY'][b]/yd[b] if yd[b] > 0 else 0.
    g = X['ZG'][b]/yz[b] if yz[b] > 0 else np.zeros(NB)
    for i in range(NB): A[20+b, NB+GZ[i]] += g[i]
C = A @ cov @ A.T
for nm, y, s in (('DY', yd, slice(0, 20)), ('ZG', yz, slice(20, 40))):
    print(f'  {nm} stat: total {100*np.sqrt(y @ C[s, s] @ y)/y.sum():.2f}%  bins15-19 {100*np.sqrt(y[15:] @ C[s, s][15:, 15:] @ y[15:])/y[15:].sum():.2f}%')
print('  DY-ZG corr %+.2f' % ((yd @ C[:20, 20:] @ yz)/np.sqrt((yd @ C[:20, :20] @ yd)*(yz @ C[20:, 20:] @ yz))))
ev, V = np.linalg.eigh(C); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
n = int(np.searchsorted(np.cumsum(ev)/ev.sum(), 0.995) + 1)
np.savez(outdir + '/rwunc_eig.npz', vec=(V[:, :n]*np.sqrt(np.clip(ev[:n], 0, None))).T)
print(f'  {n} eigenmodes')
# method alternatives
N16 = np.load(OUT + 'weights_nosig.npz')
pt, _, wzt, c2t, ndft = fit(SIX, ttfree=True)
print(f'  tt-free 6-region: tt scale {pt[-1]:.3f}, chi2 {c2t:.1f}/{ndft}')
alts = {'nominal16': (N16['wdy'], N16['wzg']), 'ttfree': (pt[:NB], wzt(pt))}
out = {}
for k, (a, z) in alts.items():
    rd, rz = sdiv(X['DY'] @ a, yd), sdiv(X['ZG'] @ z, yz); out[k] = np.stack([rd, rz])
    print(f'  {k:9s} DY total {100*((yd*rd).sum()/yd.sum()-1):+.2f}% (bins15-19 {100*((yd*rd)[15:].sum()/yd[15:].sum()-1):+.2f}%)  ZG total {100*((yz*rz).sum()/yz.sum()-1):+.2f}% (bins15-19 {100*((yz*rz)[15:].sum()/yz[15:].sum()-1):+.2f}%)')
np.savez(outdir + '/rwmethod.npz', **out)
