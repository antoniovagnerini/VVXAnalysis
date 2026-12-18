#!/bin/bash
# Expected significance (Asimov, mu=1), observed significance/mu and all nuisance pulls for the VZgamma card versions v0..v6.
# In container, from combine_fit/vvg_combo:  ../incombine.sh ./versions_fit.sh
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
OUT=$PWD/versions_fit.txt; : > $OUT
while read v d c; do
  ( cd $d
    text2workspace.py $c.txt -o ws_vers_$v.root -m 125 > t2w_vers_$v.log 2>&1
    e=$(combine -M Significance ws_vers_$v.root -m 125 -t -1 --expectSignal 1 -n .vers${v}e 2>&1 | grep ^Significance | cut -d" " -f2)
    me=$(combine -M MultiDimFit ws_vers_$v.root -m 125 --algo singles -t -1 --expectSignal 1 $F -n .vers${v}e 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
    o=$(combine -M Significance ws_vers_$v.root -m 125 -n .vers$v 2>&1 | grep ^Significance | cut -d" " -f2)
    m=$(combine -M MultiDimFit ws_vers_$v.root -m 125 --algo singles $F -n .vers$v 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
    combine -M MultiDimFit ws_vers_$v.root -m 125 $F --saveFitResult -n .vers${v}fr > /dev/null 2>&1
    python3 - multidimfit.vers${v}fr.root "$v" "$c" "$e" "$me" "$o" "$m" >> $OUT <<'EOF'
import sys, ROOT
fn, v, c, e, me, o, m = sys.argv[1:]
fr = ROOT.TFile.Open(fn).Get('fit_mdf'); P = []
for p in fr.floatParsFinal():
    n = p.GetName()
    if n == 'r': continue
    P.append((n, p.getVal(), p.getError()))
named = sorted([x for x in P if not x[0].startswith('prop_bin')], key=lambda x: -abs(x[1]))
mc = [x for x in P if x[0].startswith('prop_bin')]
mmc = max(mc, key=lambda x: abs(x[1])) if mc else None
print(f'{v} | {c} | exp {float(e or "nan"):.2f} sigma (mu_exp {me}) | obs {float(o or "nan"):.2f} sigma, mu {m}')
print(f'   nuisances {len(named)} (+{len(mc)} MC stat) | |pull|>1: {sum(abs(x[1]) > 1 for x in named)}, |pull|>2: {sum(abs(x[1]) > 2 for x in named)}'
      + (f' | largest MC-stat pull {mmc[0]} {mmc[1]:+.2f}' if mmc else ''))
print('   top pulls: ' + ', '.join(f'{n} {t:+.2f} (+-{s:.2f})' for n, t, s in named[:5]))
EOF
  )
done <<'LIST'
v0 vzg_allshape_wp90 card_smooth2
v1 vzg_allshape_wp80 card_smooth2
v2 vzg_allshape_wp80rw6 card_dysmooth_thso_rwm
v3 vzg_dRcut card_dr005
v4 vzg_dRcut card_dr005_sbmerge_dyC
v5 vzg_dRcut card_dr005_sbmerge_dyC_v5
v6 vzg_dRcut card_dr005_sbmerge_dyC_v6
LIST
cat $OUT
