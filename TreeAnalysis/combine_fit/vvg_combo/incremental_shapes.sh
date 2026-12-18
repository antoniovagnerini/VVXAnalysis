#!/bin/bash
# Switch the VZgamma uncertainties from lnN to shape one group at a time (cumulative), starting from card_v6 (all lnN)
# and ending at card_allshape. usage (in container): ./incremental_shapes.sh <allshape dir>   -> <dir>/incremental.txt
set -e
cd $1
python3 - <<'PY'
import re
lnn = {l.split()[0]: l for l in open("card_v6_local.txt").read().splitlines() if len(l.split()) > 2 and l.split()[1] == "lnN"}
allc = open("card_allshape.txt").read().splitlines()
shape_rows = [l.split()[0] for l in allc if len(l.split()) > 2 and l.split()[1] == "shape"]
groups = [
    ("theory (bkg)", lambda n: n in ("QCDscale_V", "QCDscale_Vgamma", "QCDscale_ttbar", "pdf_gg", "pdf_qqbar", "alphas")),
    ("JES", lambda n: n.startswith("CMS_scale_j_")),
    ("JER", lambda n: n.startswith("CMS_res_j_")),
    ("pileup", lambda n: n == "CMS_pileup"),
    ("photon ID", lambda n: n == "CMS_eff_g_IDMVA"),
    ("q/g tagging", lambda n: n == "CMS_SMP26006_qgtag"),
    ("L1 prefiring", lambda n: n == "CMS_l1_prefiring"),
    ("e/mu SFs", lambda n: n in ("CMS_eff_e", "CMS_eff_m")),
    ("Z+X reweighting", lambda n: n == "CMS_SMP26006_ZXrwgt"),
]
covered = [n for n in shape_rows if any(g(n) for _, g in groups)]
assert set(covered) == set(shape_rows), set(shape_rows) - set(covered)
on = set()
steps = [("all lnN", set())]
for lab, g in groups:
    on |= {n for n in shape_rows if g(n)}
    steps.append(("+ " + lab, set(on)))
with open("steps.txt", "w") as st:
    for i, (lab, s) in enumerate(steps):
        out = [lnn[l.split()[0]] if (len(l.split()) > 2 and l.split()[1] == "shape" and l.split()[0] not in s) else l for l in allc]
        open(f"card_inc{i}.txt", "w").write("\n".join(out) + "\n")
        st.write(f"{i}|{lab}\n")
PY
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
: > incremental.txt
while IFS='|' read i lab; do
  text2workspace.py card_inc$i.txt -o ws_inc$i.root -m 125 > t2w_inc$i.log 2>&1
  e=$(combine -M Significance ws_inc$i.root -m 125 -t -1 --expectSignal 1 -n .inc${i}e 2>&1 | grep ^Significance | cut -d" " -f2)
  o=$(combine -M Significance ws_inc$i.root -m 125 -n .inc$i 2>&1 | grep ^Significance | cut -d" " -f2)
  m=$(combine -M MultiDimFit ws_inc$i.root -m 125 --algo singles $F -n .inc$i 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
  printf "%-2s %-20s exp %6.3f  obs %6.3f  mu %s\n" "$i" "$lab" "$e" "$o" "$m" | tee -a incremental.txt
done < steps.txt
