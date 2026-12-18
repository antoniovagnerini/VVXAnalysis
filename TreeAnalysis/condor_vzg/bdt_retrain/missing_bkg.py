#!/usr/bin/env python3
"""Missing-background yields in the deployed-BDT bins (SYS_BDTScore_central, wt_ttg build = wp90, no dR cut).
Sums per tag over years; prints total, bins 13-19, 15-19, 18-19 with stat error."""
import uproot, glob, numpy as np
B = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_ttg/TreeAnalysis/results_'
def get(tag, pat):
    v = e = 0; yrs = []
    for fn in sorted(glob.glob(f'{B}{tag}/20*/VZGAnalyzer_SR2P/{pat}*.root')):
        f = uproot.open(fn)
        if 'SYS_BDTScore_central' not in f: continue
        h = f['SYS_BDTScore_central']; v = v + h.values(); e = e + h.variances(); yrs.append(fn.split('/')[-3])
    return v, e, yrs
rows = [('sig_bckg', 'WZGTo2L2jG'), ('sig_bckg', 'ZZGTo2L2jG'), ('wz_all', 'WZTo2Q2L'), ('wz_nonprompt', 'WZTo2Q2L'),
        ('zz17_all', 'ZZTo2Q2L'), ('zz17_nonprompt', 'ZZTo2Q2L'), ('zz_all', 'ZZTo2Q2L')]
print(f"{'tag':14s} {'sample':11s} {'years':38s} {'total':>7s} {'b13-19':>13s} {'b15-19':>13s} {'b18-19':>13s}")
for t, s in rows:
    v, e, y = get(t, s)
    if not y: print(t, s, 'none'); continue
    f = lambda lo: f"{v[lo:].sum():6.1f}±{np.sqrt(e[lo:].sum()):4.1f}"
    print(f"{t:14s} {s:11s} {','.join(y):38s} {v.sum():7.1f} {f(13):>13s} {f(15):>13s} {f(18):>13s}")
