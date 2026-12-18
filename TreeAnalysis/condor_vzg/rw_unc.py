"""Statistical uncertainty of the round-1 weight fit (weights.npz, the weights in the card) propagated to the
DY and Zgamma templates of the wp80 SR, per BDT bin, as eigen-variations.
Relative shift of the card yield in BDT bin b:  dY_b/Y_b = sum_i X[b,i] dw_i / sum_i X[b,i] w_i
(X = unweighted MC per (BDT bin, weight bin) in the SR; same ratio as used by apply_rw.py).
Covariance of the fit parameters: pinv(J^T J) from rw_fit.py. Output rwfit/rwunc_eig.npz:
vec[k, 0:20] = DY relative shift, vec[k, 20:40] = Zgamma relative shift, for the eigenmodes covering 99.5 % of the variance."""
import numpy as np, io, contextlib, os
os.environ['VZG_RW_SIG'] = '1'
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    import rw_fit as F
par, cov, NB, NZ, GZ = F.res.x, F.cov, F.NB, F.NZ, F.GZ
W = np.load(F.OUT + 'weights.npz')
assert np.allclose(par[:NB], W['wdy']) and np.allclose(F.wzg_of(par), W['wzg'])
X = {p: sum(F.merge(F.H[('T', 'SR', z, 'w0')][p][0]) for z in ('on', 'off')) for p in ('DY', 'ZG')}   # [20, 40]
NP = par.size
A = np.zeros((40, NP))                                  # d(relative yield)/d(param)
for b in range(20):
    A[b, :NB] = X['DY'][b] / (X['DY'][b] @ par[:NB])
    wz = F.wzg_of(par); g = X['ZG'][b] / (X['ZG'][b] @ wz)
    for i in range(NB): A[20 + b, NB + GZ[i]] += g[i]
C = A @ cov @ A.T
err = np.sqrt(np.diag(C))
print('relative stat. uncertainty per BDT bin [%]:')
print('  DY :', ' '.join(f'{100*x:4.1f}' for x in err[:20]))
print('  ZG :', ' '.join(f'{100*x:4.1f}' for x in err[20:]))
for p, s in (('DY', slice(0, 20)), ('ZG', slice(20, 40))):
    Y = X[p].sum(1) if p == 'DY' else X[p].sum(1)
yd = (X['DY'] @ par[:NB]); yz = (X['ZG'] @ F.wzg_of(par))
for nm, y, s in (('DY', yd, slice(0, 20)), ('ZG', yz, slice(20, 40))):
    tot = np.sqrt(y @ C[s, s] @ y) / y.sum(); top = np.sqrt(y[15:] @ C[s, s][15:, 15:] @ y[15:]) / y[15:].sum()
    print(f'  {nm} total-yield uncertainty {100*tot:.2f}%   bins 15-19 {100*top:.2f}%')
yb = np.concatenate([yd, yz]); corr = (yd @ C[:20, 20:] @ yz)/np.sqrt((yd @ C[:20, :20] @ yd)*(yz @ C[20:, 20:] @ yz))
print(f'  DY-ZG total-yield correlation {corr:+.2f}')
ev, V = np.linalg.eigh(C); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
frac = np.cumsum(ev)/ev.sum(); n = int(np.searchsorted(frac, 0.995) + 1)
print(f'{n} eigenmodes cover {100*frac[n-1]:.2f}% of the variance; leading fractions:', ' '.join(f'{100*x:.1f}' for x in ev[:6]/ev.sum()))
vec = (V[:, :n] * np.sqrt(ev[:n])).T
np.savez(F.OUT + 'rwunc_eig.npz', vec=vec, err=err)
