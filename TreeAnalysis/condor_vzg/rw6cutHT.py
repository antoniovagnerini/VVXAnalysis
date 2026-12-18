"""Variant HT: v3 weights (weights6cut_dr005.npz, BDT-summed 6-region fit with min dR(l,gamma) > 0.05) kept fixed; fit a Zgamma-only
factor f(HT) in HT bins, HT = pT(llJJgamma), to the HT distribution of the four wp80 sideband regions (SBlo/SBhi x m_ll on/off Z;
Poisson, MC normalised per region). f is normalised in every Z-pT x n_jets weight bin (over the sidebands) so that the Zgamma yield
per weight bin is unchanged: only the HT shape changes. The BDT score is not used in the fit -> BDT shape closure is a genuine test.
Variations: fit SBhi only, SBlo only. Saves weightsHT.npz with per-event factors are recomputable from (HTE, f, norm)."""
import numpy as np, sys
from scipy.optimize import minimize
import rwt_inputs as R
OUT = R.T + '/results_rwt/analysis/'; CUT = 0.05
HTE = np.array([0., 15., 30., 50., 80., 130., 1e5]); NH = len(HTE) - 1
FL = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else set(); WT = sys.argv[2] if len(sys.argv) > 2 else 'dr005'
OFFZ = 'off' in FL     # fit the HT factor only in the Zgamma-enriched off-Z sidebands (m_ll < 80)
W = np.load(OUT + f'weights6cut_{WT}.npz')
a = R.load(); isd = a['proc'] == 'data'; wraw = a['w'].astype(float); keep = a['dRlg_min'] > CUT
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = a['mll'] < 80
bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19); dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
w = wraw.copy(); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
ht = a['in'][:, R.NAMES.index('HT')]; hb = np.clip(np.digitize(ht, HTE) - 1, 0, NH - 1)
NB = ix.max() + 1
def regions(sbs):
    out = []
    for r in sbs:
        for z in ((True,) if OFFZ else (True, False)):
            out.append((a['cat'] == 0) & (a['reg'] == r) & (zc == z) & keep)
    return out
def build(sbs):
    regs = regions(sbs); allsb = np.any(regs, axis=0)
    zsel = allsb & zg
    # Zgamma weight per (weight bin, HT bin) over all used sidebands -> per-bin normalisation
    Zbh = np.zeros((NB, NH)); np.add.at(Zbh, (ix[zsel], hb[zsel]), w[zsel])
    D, Z, O = [], [], []
    for s in regs:
        D.append(np.bincount(hb[s & isd], minlength=NH).astype(float))
        zz = np.zeros((NB, NH)); np.add.at(zz, (ix[s & zg], hb[s & zg]), w[s & zg]); Z.append(zz)
        O.append(np.bincount(hb[s & ~isd & ~zg & ~sig], w[s & ~isd & ~zg & ~sig], NH))
    return Zbh, D, Z, O
def fullf(q): return np.exp(np.concatenate([[0.], q]))          # f in HT bins, bin 0 fixed (overall scale cancels)
GLOBAL = 'global' in FL
def norm(f, Zbh):
    if GLOBAL: return np.full(Zbh.shape[0], (Zbh.sum(0) @ f) / Zbh.sum())
    tot = Zbh.sum(1); return np.where(tot > 0, (Zbh @ f) / np.maximum(tot, 1e-12), 1.)   # <f> per weight bin
def nll_maker(Zbh, D, Z, O):
    def nll(q):
        f = fullf(q); n = norm(f, Zbh); t = 0.
        for d, zz, o in zip(D, Z, O):
            mu = (zz / n[:, None]).sum(0) * f + o; mu = mu * d.sum() / mu.sum(); t += np.sum(mu - d * np.log(np.maximum(mu, 1e-9)))
        return t
    return nll
def fit(sbs):
    Zbh, D, Z, O = build(sbs); nll = nll_maker(Zbh, D, Z, O)
    r = minimize(nll, np.zeros(NH - 1), method='BFGS'); q = r.x; h = 1e-3; k = NH - 1; H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (nll(q + ei + ej) - nll(q + ei - ej) - nll(q - ei + ej) + nll(q - ei - ej)) / (4 * h * h)
    cov = np.linalg.inv(H); return q, cov, Zbh, nll(np.zeros(k)) - nll(q)
def evw(q, Zbh):
    """per-event weights with the HT correction applied to Zgamma"""
    f = fullf(q); n = norm(f, Zbh); ww = w.copy(); ww[zg] *= f[hb[zg]] / n[ix[zg]]; return ww, f / np.average(f, weights=Zbh.sum(0))
res = {}
for lab, sbs in (('both', (0, 2)), ('SBhi', (2,)), ('SBlo', (0,))):
    q, cov, Zbh, dnll = fit(sbs); ww, fn = evw(q, Zbh); res[lab] = (q, cov, Zbh, ww)
    e = np.sqrt(np.diag(cov))
    print(f'fit {lab:4s}: -2dlnL {2*dnll:6.1f} (ndf {NH-1})   f(HT) normalised to <f>_Zg=1: ' + ' '.join(f'{v:.3f}' for v in fn)
          + '   rel. err. bins 1.. ' + ' '.join(f'{x:.3f}' for x in e))
print('HT bins:', ' '.join(f'{HTE[i]:.0f}-{HTE[i+1]:.0f}' for i in range(NH)))
def htchi(s, ww):
    d = np.bincount(hb[s & isd], minlength=NH).astype(float); m = np.bincount(hb[s & ~isd], ww[s & ~isd], NH); m2 = np.bincount(hb[s & ~isd], ww[s & ~isd]**2, NH)
    sc = d.sum() / m.sum(); return np.sum((d - sc * m)**2 / (d + sc * sc * m2))
C = np.load(OUT + ('weights6cutC.npz' if WT == 'dr005' else f'weights6cutC_{WT}.npz')); wC = w.copy(); wC[zg] *= C['m'][bx[zg]]
REGC = dict(R.REG); REGC['SB onZ'] = lambda a: (a['cat'] == 0) & np.isin(a['reg'], (0, 2)) & (a['mll'] >= 80); REGC['SB offZ'] = lambda a: (a['cat'] == 0) & np.isin(a['reg'], (0, 2)) & (a['mll'] < 80)
print('\nclosure: per region  BDT shape chi2/19   low/mid/midhi/top groups   [abs data/MC]   HT chi2/6;   SR (data-B)/S bins 15-19')
for lab, ww in (('v3 (no HT corr.)', w), ('BDT-score corr. C', wC), ('HT corr. (both SB)', res['both'][3]),
                ('HT corr. (SBhi)', res['SBhi'][3]), ('HT corr. (SBlo)', res['SBlo'][3])):
    print(' ' + lab)
    for rn, rf in REGC.items():
        s = rf(a) & keep; ch, g = R.bdt_shape(a, s, ww)
        print(f'    {rn:5s} {ch:6.1f}   ' + ' '.join(f'{x:.3f}' for x in g) + f'   [{s[isd].sum()/ww[s & ~isd].sum():.3f}]   HT {htchi(s, ww):6.1f}')
    s = R.REG['SR'](a) & keep; t = bx >= 15
    d = (s & isd & t).sum(); b = ww[s & ~isd & ~sig & t].sum(); sg = ww[s & sig & t].sum()
    print(f'    SR bins 15-19: data {d}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(d-b)/sg:.2f}')
# Zgamma SR BDT template ratios (corrected / v3), for the card
sr = R.REG['SR'](a) & keep & zg
base = np.bincount(bx[sr], w[sr], 20)
def ratio(ww): return np.bincount(bx[sr], ww[sr], 20) / np.maximum(base, 1e-12)
q0, cov0, Zbh0, w0 = res['both']; rat = ratio(w0)
ev, U = np.linalg.eigh(cov0); eig = []
for i in range(len(ev)):
    dq = U[:, i] * np.sqrt(ev[i]); eig.append((ratio(evw(q0 + dq, Zbh0)[0]), ratio(evw(q0 - dq, Zbh0)[0])))
print('\nSR Zgamma template ratio (HT corr./v3) per BDT bin:', ' '.join(f'{v:.3f}' for v in rat))
print('   SBhi-only:', ' '.join(f'{v:.3f}' for v in ratio(res['SBhi'][3]))); print('   SBlo-only:', ' '.join(f'{v:.3f}' for v in ratio(res['SBlo'][3])))
np.savez(OUT + 'weightsHT' + ('glob' if GLOBAL else '') + ('_off' if OFFZ else '') + ('' if WT == 'dr005' else '_' + WT) + '.npz', HTE=HTE, q=q0, cov=cov0, ratio=rat, ratio_hi=ratio(res['SBhi'][3]), ratio_lo=ratio(res['SBlo'][3]),
         eig_up=np.array([e[0] for e in eig]), eig_dn=np.array([e[1] for e in eig]))
