"""Which BDT input drives the Zgamma high-BDT shortfall once min dR(l,gamma) > 0.05 and the refitted weights are used?
(a) shape chi2/ndf of each input per BDT slice in SBhi and SR; (b) single-input correction derived in SBhi (1D data/MC ratio of
that input, 15 quantile bins), applied either to all MC or to Zgamma only; effect on the BDT shape in all regions and on the
SR top-bin excess. Compare with the BDT-score correction (variant C)."""
import numpy as np, rwt_inputs as R
A = R.T + '/results_rwt/analysis/'; CUT = 0.05
W = np.load(A + 'weights6cut_dr005.npz'); C = np.load(A + 'weights6cutC.npz')
a = R.load(); isd = a['proc'] == 'data'; keep = a['dRlg_min'] > CUT
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19)
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
w = a['w'].astype(float); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
REG = {k: (lambda f: (lambda: f(a) & keep))(f) for k, f in R.REG.items()}
SL = list(R.SL.values())
print('== (a) shape chi2/ndf per input (10 quantile bins), dR > 0.05, refitted weights')
print(f'{"input":9s} ' + ' '.join(f'{r + " " + s:>14s}' for r in ('SBhi', 'SR') for s in ('all', 'top15-19')))
for k, n in enumerate(R.NAMES):
    x = a['in'][:, k]; row = []
    for rn in ('SBhi', 'SR'):
        sel = REG[rn](); e = R.qedges(x[sel & isd])
        for lo, hi in ((0, 20), (15, 20)):
            s2 = sel & (bx >= lo) & (bx < hi); c, _, _ = R.shape_chi2(x[s2 & isd], x[s2 & ~isd], w[s2 & ~isd], e); row.append(c/(len(e) - 2))
    print(f'{n:9s} ' + ' '.join(f'{v:14.2f}' for v in row))
ref = REG['SBhi']()
def fix(ww, k, zg_only, nb=15):
    xx = a['in'][:, k]; ee = R.qedges(xx[ref & isd], nb)
    d = np.histogram(xx[ref & isd], ee)[0].astype(float); m = np.histogram(xx[ref & ~isd], ee, weights=ww[ref & ~isd])[0]
    f = np.where(m > 0, d/m*m.sum()/d.sum(), 1.); ib = np.clip(np.digitize(xx, ee) - 1, 0, len(f) - 1)
    sel = zg if zg_only else ~isd
    if zg_only:
        mz = np.histogram(xx[ref & zg], ee, weights=ww[ref & zg])[0]; f = np.clip(np.where(mz > 0, 1 + (f - 1)*m/np.maximum(mz, 1e-9), 1.), 0.2, 3.)
    wc = ww.copy(); wc[sel] *= f[ib[sel]]; return wc
def row(ww):
    out = []
    for rn in REG:
        ch, g = R.bdt_shape(a, REG[rn](), ww); out.append(f'{ch:5.1f} {g[0]:.2f}/{g[1]:.2f}/{g[3]:.2f}')
    s = REG['SR'](); t = bx >= 15; ex = ((s & isd & t).sum() - ww[s & ~isd & ~sig & t].sum())/ww[s & sig & t].sum()
    return ' | '.join(out) + f' | {ex:5.2f}'
print('\n== (b) correction derived in SBhi; per region: shape chi2/19  low/mid/top groups;  last column: SR (data-B)/S in bins 15-19')
print(f'{"":26s} ' + ' | '.join(f'{r:^20s}' for r in REG) + ' | excess')
wC = w.copy(); wC[zg] *= C['m'][bx[zg]]
print(f'{"none":26s} ' + row(w)); print(f'{"BDT-score corr. (C)":26s} ' + row(wC))
for zo in (False, True):
    for k, n in enumerate(R.NAMES):
        print(f'{n + (" (Zg only)" if zo else " (all MC)"):26s} ' + row(fix(w, k, zo)))
