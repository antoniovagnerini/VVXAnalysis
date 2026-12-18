#!/usr/bin/env python3
"""Same metrics as seed_scan.py for the deployed TMVA score (v4 weights, new SR, dR>0.05)."""
import sys, os, io, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import eval_rwtree2 as E2
a = E2.a; s_r = a['bdt'].astype(float); SR, isd, sig, bkg, wn = E2.SR, E2.isd, E2.sig, E2.bkg, E2.wn
for lab, EE in (('equal-signal 20 bins', None), ('card bins', np.array(E2.R.EDGES))):
    if EE is None:
        mm = SR & sig; o = np.argsort(s_r[mm]); c = np.cumsum(wn[mm][o]); c /= c[-1]
        EE = np.concatenate([[-2], np.interp(np.linspace(0, 1, 21)[1:-1], c, s_r[mm][o]), [2]])
    bb = np.clip(np.digitize(s_r, EE) - 1, 0, 19)
    dd = np.bincount(bb[SR & isd], minlength=20).astype(float); B = np.bincount(bb[SR & bkg], wn[SR & bkg], 20); S = np.bincount(bb[SR & sig], wn[SR & sig], 20)
    mu, lo, hi, zo, ze = E2.fit(dd, B, S); print(f"deployed ({lab}): mu {mu:5.2f} {lo:+.2f}/{hi:+.2f}  Z_obs {zo:4.2f} Z_exp {ze:4.2f}")
cut = E2.wq(s_r[SR & bkg], wn[SR & bkg], [0.95]); clo = []
for reg in ('SR', 'SBhi', 'VR'):
    sl = E2.R.REG[reg](a) & E2.keep; hiS = s_r > cut[0]; dt = (sl & isd).sum(); pt = wn[sl & ~isd].sum()
    r = (sl & isd & hiS).sum() / (wn[sl & ~isd & hiS].sum() * dt / pt); clo.append(f"{reg} {r:.2f}±{np.sqrt((sl & isd & hiS).sum()) / (wn[sl & ~isd & hiS].sum() * dt / pt):.2f}")
qe = np.concatenate([[-2], E2.wq(s_r[SR & bkg], wn[SR & bkg], np.linspace(0, 1, 11)[1:-1]), [2]]); qb = np.clip(np.digitize(s_r, qe) - 1, 0, 9); chis = []
for reg in ('SBlo', 'SBhi', 'VR', 'SR'):
    sl = E2.R.REG[reg](a) & E2.keep
    dq = np.bincount(qb[sl & isd], minlength=10).astype(float); pq = np.bincount(qb[sl & ~isd], wn[sl & ~isd], 10); p2 = np.bincount(qb[sl & ~isd], wn[sl & ~isd]**2, 10)
    kk = dq.sum() / pq.sum(); chis.append(f"{reg} {np.sum((dq - kk * pq)**2 / (np.maximum(dq, 1) + kk * kk * p2)):5.1f}")
print("top-5% SR bkg, shape d/p: " + '  '.join(clo) + ' | shape chi2/9: ' + ' '.join(chis))
