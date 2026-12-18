"""Which BDT input drives the low/middle-BDT non-closure?
Reads the per-event rwTree (results_rwt pieces), applies the 6-region weights (v2), and for each region:
  (a) data/MC shape chi2 of each BDT input, per BDT slice;
  (b) 'single-variable fix': reweight MC in one input (1D, derived in the reference region) and see how much
      of the BDT-shape non-closure disappears in every region.
usage: python3 rwt_inputs.py [outdir]"""
import uproot, glob, re, sys, numpy as np
T = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis'
OUT = sys.argv[1] if len(sys.argv) > 1 else T + '/results_rwt/analysis'
W = np.load(T + '/results_rw/rwfit/weights6_nosig.npz')
NAMES = ['ptJ1','ptjj','ptGamma','mllPh','dRJ0G','dRJ1G','dPhiZG','mjj','dRLG','PhMVAId','J0Girth','J1Girth','HT','qgJ0','qgJ1']
EDGES = np.array([-1., -0.85, -0.7, -0.56, -0.43, -0.31, -0.19, -0.07, 0.04, 0.14, 0.24, 0.33, 0.42, 0.51, 0.59, 0.67, 0.74, 0.81, 0.88, 0.94, 1.])
def proc(fn):
    b = fn.split('/')[-1]
    if re.match(r'(DoubleMu|DoubleEG|EGamma|SingleMuon|SingleEle|MuonEG)', b): return 'data'
    for k, p in (('DY', 'DY'), ('ZGToLLG', 'ZG'), ('TT', 'TT'), ('WZGTo2L2jG', 'VZG'), ('ZZGTo2L2jG', 'VZG')):
        if b.startswith(k): return p
    return None
def load(tag=None):
    # VZG_RWT_TAG: per-event rwTree round (v5: 'v5', results in wt_v5)
    import os
    tag = tag or os.environ.get('VZG_RWT_TAG', 'rwt'); base = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_v5/TreeAnalysis' if tag in ('v5', 'v6', 'v7') else T
    D = {}
    for fn in sorted(glob.glob(f'{base}/results_{tag}/*/VZGAnalyzer_SR2P/pieces/*.root')):
        p = proc(fn)
        if p is None: continue
        f = uproot.open(fn)
        if 'rwTree' not in f: continue
        a = f['rwTree'].arrays(library='np')
        a['proc'] = np.full(len(a['w']), p)
        for k, v in a.items(): D.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in D.items()}
def weights(a, ver='v2'):
    w = a['w'].astype(float).copy()
    ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])   # Z-pT bins 300-400 and 400-650 merged in the fit
    dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'
    if ver == 'v2':
        w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
    elif ver == 'v1':
        w[dy | zg] *= a['rw'][dy | zg]
    return w
REG = {'SBhi': lambda a: (a['cat'] == 0) & (a['reg'] == 2), 'SBlo': lambda a: (a['cat'] == 0) & (a['reg'] == 0),
       'VR': lambda a: (a['cat'] == 1) & (a['reg'] == 1), 'SR': lambda a: (a['cat'] == 0) & (a['reg'] == 1)}
SL = {'low (0-5)': (0, 6), 'mid (6-10)': (6, 11), 'midhi (11-14)': (11, 15), 'top (15-19)': (15, 20)}
def qedges(x, n=10):
    e = np.unique(np.quantile(x, np.linspace(0, 1, n + 1))); e[0] -= 1e-6; e[-1] += 1e-6; return e
def shape_chi2(xd, xm, wm, e):
    d = np.histogram(xd, e)[0].astype(float); m, _ = np.histogram(xm, e, weights=wm); m2, _ = np.histogram(xm, e, weights=wm**2)
    if d.sum() == 0 or m.sum() == 0: return np.nan, d, m
    s = d.sum() / m.sum(); err2 = d + s * s * m2
    ok = err2 > 0
    return float(np.sum((d - s * m)[ok]**2 / err2[ok])), d, m * s
def bdt_shape(a, sel, w):
    isd = a['proc'] == 'data'
    d = np.histogram(a['bdt'][sel & isd], EDGES)[0].astype(float)
    m = np.histogram(a['bdt'][sel & ~isd], EDGES, weights=w[sel & ~isd])[0]
    m2 = np.histogram(a['bdt'][sel & ~isd], EDGES, weights=w[sel & ~isd]**2)[0]
    s = d.sum() / m.sum(); r = d / (s * m)
    chi2 = np.sum((d - s * m)**2 / (d + s * s * m2))
    g = [d[a0:b0].sum() / (s * m[a0:b0].sum()) for a0, b0 in SL.values()]
    return chi2, g
if __name__ == '__main__':
    a = load(); print({p: int((a['proc'] == p).sum()) for p in ('data', 'DY', 'ZG', 'TT', 'VZG')})
    a['x'] = a['in']; isd = a['proc'] == 'data'; w2 = weights(a, 'v2')
    np.savez(OUT + '/rwt_cache.npz', **{k: v for k, v in a.items() if k != 'x'})
    # (0) BDT shape per region with v2
    print('\n== BDT shape data/MC (MC normalised to data), v2 weights; groups ' + ' | '.join(SL))
    for rn, rf in REG.items():
        c, g = bdt_shape(a, rf(a), w2); print(f'{rn:5s} chi2 {c:6.1f}/19   ' + '  '.join(f'{x:.3f}' for x in g))
    # (a) per-input shape chi2 per slice
    for rn in ('SBhi', 'VR', 'SR', 'SBlo'):
        sel = REG[rn](a)
        print(f'\n== {rn}: shape chi2/ndf of each BDT input (10 quantile bins), per BDT slice')
        print(f'{"input":9s} {"all":>8s} ' + ' '.join(f'{s:>14s}' for s in SL))
        bins = np.digitize(a['bdt'], EDGES) - 1
        for k, n in enumerate(NAMES):
            x = a['x'][:, k]; e = qedges(x[sel & isd]); row = []
            for lo, hi in [(0, 20)] + list(SL.values()):
                s2 = sel & (bins >= lo) & (bins < hi)
                c, _, _ = shape_chi2(x[s2 & isd], x[s2 & ~isd], w2[s2 & ~isd], e); row.append(c / (len(e) - 2))
            print(f'{n:9s} {row[0]:8.2f} ' + ' '.join(f'{r:14.2f}' for r in row[1:]))
    # (b) single-variable fix derived in SBhi, applied everywhere
    print('\n== single-input correction derived in SBhi (1D data/MC ratio of that input), effect on BDT shape')
    ref = REG['SBhi'](a)
    print(f'{"input":9s} ' + ' '.join(f'{r + " chi2 / mid":>22s}' for r in REG))
    c0 = {rn: bdt_shape(a, rf(a), w2) for rn, rf in REG.items()}
    print(f'{"none":9s} ' + ' '.join(f'{c0[r][0]:12.1f} / {c0[r][1][1]:.3f}' for r in REG))
    for k, n in enumerate(NAMES):
        x = a['x'][:, k]; e = qedges(x[ref & isd], 15)
        d = np.histogram(x[ref & isd], e)[0].astype(float); m = np.histogram(x[ref & ~isd], e, weights=w2[ref & ~isd])[0]
        f = np.where(m > 0, d / m * m.sum() / d.sum(), 1.)
        wc = w2.copy(); ib = np.clip(np.digitize(x, e) - 1, 0, len(f) - 1); wc[~isd] *= f[ib[~isd]]
        res = {rn: bdt_shape(a, rf(a), wc) for rn, rf in REG.items()}
        print(f'{n:9s} ' + ' '.join(f'{res[r][0]:12.1f} / {res[r][1][1]:.3f}' for r in REG))
