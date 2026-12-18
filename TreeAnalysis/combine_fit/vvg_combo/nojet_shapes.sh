#!/bin/bash
# Reduced shape set: q/g tagging, L1 prefiring and e/mu SFs (negligible in incremental.txt) back to lnN,
# everything else as in card_allshape. usage (in container): ./reduced_shapes.sh <allshape dir> -> <dir>/nojet.txt
set -e
cd $1
python3 - <<'PY'
lnn = {l.split()[0]: l for l in open("card_v6_local.txt").read().splitlines() if len(l.split()) > 2 and l.split()[1] == "lnN"}
back = {"CMS_SMP26006_qgtag", "CMS_l1_prefiring", "CMS_eff_e", "CMS_eff_m"}
import sys
back |= {n for n in lnn if n.startswith("CMS_scale_j_") or n.startswith("CMS_res_j_")}
out = [lnn[l.split()[0]] if (len(l.split()) > 2 and l.split()[1] == "shape" and l.split()[0] in back) else l
       for l in open("card_allshape.txt").read().splitlines()]
open("card_nojet.txt", "w").write("\n".join(out) + "\n")
print("shape rows:", sum(1 for l in out if len(l.split()) > 2 and l.split()[1] == "shape"),
      " lnN rows:", sum(1 for l in out if len(l.split()) > 2 and l.split()[1] == "lnN"))
PY
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
text2workspace.py card_nojet.txt -o ws_nojet.root -m 125 > t2w_nojet.log 2>&1
e=$(combine -M Significance ws_nojet.root -m 125 -t -1 --expectSignal 1 -n .njte 2>&1 | grep ^Significance | cut -d" " -f2)
o=$(combine -M Significance ws_nojet.root -m 125 -n .njt 2>&1 | grep ^Significance | cut -d" " -f2)
m=$(combine -M MultiDimFit ws_nojet.root -m 125 --algo singles $F -n .njt 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
me=$(combine -M MultiDimFit ws_nojet.root -m 125 --algo singles $F -t -1 --expectSignal 1 -n .njte 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
printf "no JES/JER shapes exp %6.3f  obs %6.3f  mu_obs %s  mu_exp %s\n" "$e" "$o" "$m" "$me" | tee nojet.txt
