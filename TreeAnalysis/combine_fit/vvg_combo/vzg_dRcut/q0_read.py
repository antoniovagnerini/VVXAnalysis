"""Observed significance Z = sqrt(2 dNLL(r=0)) from higgsCombine.<tag>q0.MultiDimFit.mH125.root (q0_scan.sh). usage: q0_read.py <tag_bdtK> ..."""
import sys, math, uproot
for t in sys.argv[1:]:
    a = uproot.open(f'higgsCombine.{t}q0.MultiDimFit.mH125.root')['limit'].arrays(['r', 'deltaNLL'], library='np')
    q = 2 * float(a['deltaNLL'].max())
    line = f'Q0 {t:30s} rhat {a["r"][0]:.3f}  q0 {q:.3f}  Z {math.sqrt(max(q, 0)):.3f}'
    print(line); open('q0_scan.txt', 'a').write(line + '\n')
