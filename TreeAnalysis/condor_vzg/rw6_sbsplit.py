"""Compatibility of the DY/Zgamma weights between the low and high m_jj sidebands:
the 6-region model fitted with CR2P_1F + SBlo (on/off) only, and with CR2P_1F + SBhi (on/off) only.
Prints per-bin pulls (wA - wB)/sqrt(eA^2 + eB^2) (CR2P_1F shared: quadrature errors are conservative),
chi2 compatibility, n_jets averages; saves rwfit/weights6_sb{lo,hi}.npz.
usage: python3 rw6_sbsplit.py"""
import numpy as np, io, contextlib
from scipy.optimize import least_squares
from scipy.stats import chi2 as C2
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, GZ, NZ, NB, OUT
H = L.load()
def proj(k, p): v, e = H[k + ('w0',)][p]; return merge(v.sum(0)), merge(e.sum(0))
def fit(sb):
    REG = [('F', 'SR', z) for z in ('on', 'off')] + [('T', sb, z) for z in ('on', 'off')]
    R = {k: [proj(k, p) for p in ('data', 'DY', 'ZG', 'TT')] for k in REG}
    wzg = lambda par: par[NB:NB+NZ][GZ]
    def comp(par, k):
        (d, _), (dy, vdy), (zg, vzg), (tt, vtt) = R[k]; a = par[-1] if k[0] == 'F' else 1.
        return d, a*par[:NB]*dy + wzg(par)*zg + tt, np.maximum(d, 1.) + (a*par[:NB])**2*vdy + wzg(par)**2*vzg + vtt
    resid = lambda par: np.concatenate([(lambda d, p, v: (d - p)/np.sqrt(v))(*comp(par, k)) for k in REG])
    p0 = np.concatenate([np.full(NB, .85), np.ones(NZ), [1.]])
    res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ), [.1]]), np.full(NB+NZ+1, 8.)))
    par = res.x; cov = np.linalg.pinv(res.jac.T @ res.jac); err = np.sqrt(np.clip(np.diag(cov), 0, None))
    ch = (res.fun**2).sum(); ndf = res.fun.size - par.size
    zgi = np.unique(GZ, return_index=True)[1]          # one entry per Zgamma parameter
    out = dict(wdy=par[:NB], edy=err[:NB], zg=par[NB:NB+NZ], ezg=err[NB:NB+NZ], wzg=wzg(par), a=par[-1], ea=err[-1], chi2=ch, ndf=ndf,
               data=sum(R[k][0][0].sum() for k in REG if k[0] == 'T'))
    np.savez(OUT + f'weights6_{sb.lower()}.npz', **out)
    print(f'{sb}: chi2/ndf {ch:.1f}/{ndf}  a_F {par[-1]:.3f}+-{err[-1]:.3f}  wp80 data {out["data"]:.0f}')
    return out
A, B = fit('SBlo'), fit('SBhi')
for nm, ka, ke in (('DY', 'wdy', 'edy'), ('Zgamma', 'zg', 'ezg')):
    pull = (A[ka] - B[ka]) / np.sqrt(A[ke]**2 + B[ke]**2)
    ok = np.isfinite(pull) & (np.sqrt(A[ke]**2 + B[ke]**2) < 5)
    c = np.sum(pull[ok]**2); n = ok.sum()
    print(f'\n{nm}: per-parameter pulls SBlo vs SBhi: chi2 {c:.1f}/{n}  p = {C2.sf(c, n):.3f}   |pull|>2: {np.sum(np.abs(pull[ok])>2)}  mean pull {pull[ok].mean():+.2f}')
    if nm == 'DY':
        print('   pT(Z) \\ nJ        2                 3                 4                 >=5')
        for i in range(10):
            print(f'   bin {i}  ' + '  '.join(f'{A[ka][i*4+j]:.2f}|{B[ka][i*4+j]:.2f} ({pull[i*4+j]:+.1f})' for j in range(4)))
    else:
        GZu = np.unique(GZ, return_index=True)[1]
        lab = [(i // 4, i % 4) for i in GZu]
        for (ip, j), q in zip(lab, range(NZ)):
            print(f'   pT bin {ip} nJ {["2","3","4",">=5"][j]:3s}  SBlo {A["zg"][q]:.2f}+-{A["ezg"][q]:.2f}  SBhi {B["zg"][q]:.2f}+-{B["ezg"][q]:.2f}  pull {pull[q]:+.1f}')
print('\nyield-weighted averages per n_jets (SR wp80 MC as weights):')
X = {p: sum(merge(H[('T', 'SR', z, 'w0')][p][0]).sum(0) for z in ('on', 'off')) for p in ('DY', 'ZG')}
for nm, p, k in (('DY', 'DY', 'wdy'), ('Zg', 'ZG', 'wzg')):
    for j, n in enumerate(('2', '3', '4', '>=5')):
        s = slice(j, None, 4); x = X[p][s]
        print(f'   {nm:2s} nJ {n:3s}  SBlo {(x*A[k][s]).sum()/x.sum():.3f}   SBhi {(x*B[k][s]).sum()/x.sum():.3f}')
    x = X[p]; print(f'   {nm:2s} all     SBlo {(x*A[k]).sum()/x.sum():.3f}   SBhi {(x*B[k]).sum()/x.sum():.3f}')
