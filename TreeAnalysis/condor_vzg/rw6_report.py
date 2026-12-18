"""6-region weight fit (CR2P_1F + wp80 SBlo/SBhi, each split at m_ll = 80 GeV; signal excluded, tt fixed):
weights table, per-region chi2, SR comparison with the published weights, closure numbers and plot.
Saves rwfit/weights6_nosig.npz. Usage: python3 rw6_report.py <plot basename>"""
import numpy as np, sys, io, contextlib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, GZ, NZ, NB, OUT
H = L.load()
REG = [(c, r, z) for c, r in (('F', 'SR'), ('T', 'SBlo'), ('T', 'SBhi')) for z in ('on', 'off')]
def proj(k, p): v, e = H[k + ('w0',)][p]; return merge(v.sum(0)), merge(e.sum(0))
R = {k: [proj(k, p) for p in ('data', 'DY', 'ZG', 'TT')] for k in REG}
wzg = lambda par: par[NB:NB+NZ][GZ]
def comp(par, k):
    (d, _), (dy, vdy), (zg, vzg), (tt, vtt) = R[k]; a = par[-1] if k[0] == 'F' else 1.
    pr = a*par[:NB]*dy + wzg(par)*zg + tt
    return d, pr, np.maximum(d, 1.) + (a*par[:NB])**2*vdy + wzg(par)**2*vzg + vtt
resid = lambda par: np.concatenate([(lambda d, p, v: (d - p)/np.sqrt(v))(*comp(par, k)) for k in REG])
p0 = np.concatenate([np.full(NB, .85), np.ones(NZ), [1.]])
res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(NB+NZ), [.1]]), np.full(NB+NZ+1, 5.)))
par = res.x; cov = np.linalg.pinv(res.jac.T @ res.jac); err = np.sqrt(np.clip(np.diag(cov), 0, None))
chi2 = (res.fun**2).sum(); ndf = res.fun.size - par.size
print(f'chi2/ndf {chi2:.1f}/{ndf}  a_F {par[-1]:.3f} +- {err[-1]:.3f}')
WDY, WZG, EDY, EZG = par[:NB], wzg(par), err[:NB], err[NB:NB+NZ][GZ]
np.savez(OUT + 'weights6_nosig.npz', wdy=WDY, wzg=WZG, edy=EDY, ezg=EZG, a=par[-1:], chi2=chi2, ndf=ndf)
zl = ['0--25','25--50','50--75','75--100','100--125','125--150','150--200','200--250','250--300','300--650']
print('\nLATEX weights table rows:')
for i in range(10):
    dy = ' & '.join(f'{WDY[i*4+j]:.2f}({int(round(100*EDY[i*4+j]))})' for j in range(4))
    if i in (0, 3, 6): zg4 = f'\\multicolumn{{2}}{{c}}{{{WZG[i*4+2]:.2f}({int(round(100*EZG[i*4+2]))})}}'
    else: zg4 = '\\multicolumn{2}{c}{$\\uparrow$}'
    zg = ' & '.join(f'{WZG[i*4+j]:.2f}({int(round(100*EZG[i*4+j]))})' for j in range(2))
    print(f'    {zl[i]:9s} & {dy} & {zg} & {zg4} \\\\')
print('\nper-region chi2 (40 bins):')
for k in REG:
    d, pr, v = comp(par, k); print(f'  {k}  chi2 {np.sum((d-pr)**2/v):6.1f}  data {d.sum():8.0f}  fit {pr.sum():9.1f}')
def sr(p, w='w0'): return sum(merge(H[('T', 'SR', z, w)][p][0]) for z in ('on', 'off'))
X = {p: sr(p) for p in ('DY', 'ZG')}; P = {p: sr(p, 'w1') for p in ('DY', 'ZG')}
print('\nSR effective weights (share, published, new, new/pub):')
for p, W in (('DY', WDY), ('ZG', WZG)):
    x0, x1 = X[p].sum(0), P[p].sum(0)
    print(f'  {p} average: pub {x1.sum()/x0.sum():.2f} new {(x0*W).sum()/x0.sum():.2f} ratio {(x0*W).sum()/x1.sum():.2f} | yields pub {x1.sum():.0f} new {(x0*W).sum():.0f} | bins15-19 pub {P[p][15:].sum():.0f} new {(X[p][15:]*W).sum():.0f}')
    for j, n in enumerate(('2', '3', '4', '>=5')):
        s = slice(j, None, 4)
        print(f'    {n:3s} share {100*x0[s].sum()/x0.sum():4.0f}%  pub {x1[s].sum()/x0[s].sum():.2f}  new {(x0[s]*W[s]).sum()/x0[s].sum():.2f}  ratio {(x0[s]*W[s]).sum()/x1[s].sum():.2f}')
data = sr('data').sum(1); oth = (sr('TT') + sr('VZG')).sum(1); sig = sr('VZG').sum(1)
W16 = np.load(OUT + 'weights.npz')
PR = {'no Z-$p_T$ weights': (X['DY'] + X['ZG']).sum(1) + oth,
      'published weights': (P['DY'] + P['ZG']).sum(1) + oth,
      'new weights, 16 regions (backup)': (X['DY']*W16['wdy'] + X['ZG']*W16['wzg']).sum(1) + oth,
      'new weights, 6 regions': (X['DY']*WDY + X['ZG']*WZG).sum(1) + oth}
print('\nclosure data/(B+S): 0-10 11-14 15-19 18-19 | (d-B)/S 18-19 | shape chi2/19')
for n, p in PR.items():
    x = slice(18, 20); sh = p*data.sum()/p.sum()
    print(f'  {n:34s} ' + ' '.join(f'{data[s].sum()/p[s].sum():.3f}' for s in (slice(0, 11), slice(11, 15), slice(15, 20), x)) +
          f' | {(data[x].sum()-(p[x].sum()-sig[x].sum()))/sig[x].sum():.1f} | {np.sum((data-sh)**2/np.maximum(data, 1)):.0f}')
print('  per bin (6 regions):', ' '.join(f'{a/b:.2f}' for a, b in zip(data, PR['new weights, 6 regions'])))
E = np.array(L.BDT); c = 0.5*(E[1:] + E[:-1])
fig, ax = plt.subplots(figsize=(7, 4.2))
for (n, p), col, off in zip([(k, v) for k, v in PR.items() if '16' not in k], ('#999999', '#e07b00', '#0052a0'), (-0.012, 0, 0.012)):
    ax.errorbar(c + off, data/p, yerr=np.sqrt(data)/p, fmt='o', ms=4, color=col, label=n)
ax.axhline(1, color='k', lw=0.8); ax.axvspan(0.67, 1.0, color='0.9', zorder=0)
ax.set_xlabel('BDT score'); ax.set_ylabel('data / (B+S)'); ax.set_ylim(0.7, 1.45); ax.set_xlim(-1, 1)
ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, va='bottom')
ax.text(1.0, 1.01, r'138 fb$^{-1}$ (13 TeV), wp80 SR, pre-fit', transform=ax.transAxes, ha='right', va='bottom')
ax.legend(loc='upper left', frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1] + '.pdf'); fig.savefig(sys.argv[1] + '.png', dpi=110)
