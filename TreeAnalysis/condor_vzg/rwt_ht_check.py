"""Follow-up of rwt_inputs_cut: HT (= pT of the llJJgamma system) as the culprit of the high-BDT shortfall (dR > 0.05, refitted weights).
(1) data/MC ratio of HT per region (MC normalised); (2) correlation of HT with the BDT score (mean HT per BDT group, Zgamma);
(3) HT correction (Zgamma only) derived in SBhi, SBlo, both sidebands, and SBhi applied with 2-step iteration with ptJ1."""
import numpy as np, rwt_inputs as R, sys
_src = open('rwt_inputs_cut.py').read(); exec(_src.split("print('== (a)")[0]); ref = REG['SBhi']()
exec('def row' + _src.split('def row')[1].split("print('\\n== (b)")[0]); wC = w.copy(); wC[zg] *= C['m'][bx[zg]]
K = R.NAMES.index('HT'); x = a['in'][:, K]
e = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 1e4])
print('== (1) HT data/MC (MC normalised per region); last column: absolute data/MC')
print(f'{"HT bin":10s} ' + ' '.join(f'{r:>8s}' for r in REG))
rat = {}
for rn in REG:
    s = REG[rn](); d = np.histogram(x[s & isd], e)[0].astype(float); m = np.histogram(x[s & ~isd], e, weights=w[s & ~isd])[0]
    rat[rn] = (d / m * m.sum() / d.sum(), d.sum() / m.sum(), d)
for i in range(len(e) - 1):
    print(f'{e[i]:4.0f}-{e[i+1]:<5.0f} ' + ' '.join(f'{rat[r][0][i]:8.3f}' for r in REG) + '   n_data ' + ' '.join(f'{int(rat[r][2][i]):6d}' for r in REG))
print('\n== (2) Zgamma MC: mean HT and fraction HT>50 per BDT group, SBhi | SR')
for rn in ('SBhi', 'SR'):
    s = REG[rn]() & zg
    print(rn, ' '.join(f'{nm}: <HT> {np.average(x[s & (bx >= lo) & (bx < hi)], weights=w[s & (bx >= lo) & (bx < hi)]):5.1f} f50 {w[s & (bx >= lo) & (bx < hi) & (x > 50)].sum() / w[s & (bx >= lo) & (bx < hi)].sum():.2f}' for nm, (lo, hi) in R.SL.items()))
def fixreg(ww, k, refsel, nb=15):
    xx = a['in'][:, k]; ee = R.qedges(xx[refsel & isd], nb)
    d = np.histogram(xx[refsel & isd], ee)[0].astype(float); m = np.histogram(xx[refsel & ~isd], ee, weights=ww[refsel & ~isd])[0]
    mz = np.histogram(xx[refsel & zg], ee, weights=ww[refsel & zg])[0]
    f = d / m * m.sum() / d.sum(); f = np.clip(np.where(mz > 0, 1 + (f - 1) * m / np.maximum(mz, 1e-9), 1.), 0.2, 3.)
    ib = np.clip(np.digitize(xx, ee) - 1, 0, len(f) - 1); wc = ww.copy(); wc[zg] *= f[ib[zg]]; return wc, f
print('\n== (3) HT correction on Zgamma; per region: shape chi2/19  low/mid/top groups | SR (data-B)/S bins 15-19')
print(f'{"":26s} ' + ' | '.join(f'{r:^20s}' for r in REG) + ' | excess')
print(f'{"none":26s} ' + row(w)); print(f'{"BDT-score corr. (C)":26s} ' + row(wC))
for lab, rs in (('HT from SBhi', REG['SBhi']()), ('HT from SBlo', REG['SBlo']()), ('HT from SBlo+SBhi', REG['SBhi']() | REG['SBlo']())):
    wh, f = fixreg(w, K, rs); print(f'{lab:26s} ' + row(wh)); print(f'{"   factors":26s} ' + ' '.join(f'{v:.2f}' for v in f))
wh, _ = fixreg(w, K, REG['SBhi']()); wh2, _ = fixreg(wh, R.NAMES.index('ptJ1'), REG['SBhi']()); print(f'{"HT then ptJ1 (SBhi)":26s} ' + row(wh2))
wh3, _ = fixreg(wC, K, REG['SBhi']()); print(f'{"C then HT (SBhi)":26s} ' + row(wh3))
