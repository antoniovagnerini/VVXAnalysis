#!/bin/bash
# Rebuild the VZgamma "all shapes" card (vzg_thshape chain: theory, JES/JER/PU/PhID, QG, L1, e/mu SFs, Z+X as shapes;
# only luminosity lnN) on another shapes file, with the card_v6 rates replaced by that file's integrals.
# usage (in the combine container): ./allshape_variant.sh <shapes file with data_obs> <outdir>
set -e
src=$(readlink -f $1); D=$2
mkdir -p $D; cd $D
cp $src SR2P_input.root
cp SR2P_input.root SR2P_realdata_thshape.root
python3 - <<PY
import uproot
f = uproot.open("SR2P_input.root")
procs = ["VZG", "TTTo2L2Nu", "ZGToLLG", "DYJetsToLL_M50"]
rates = [f["BDTScore/" + p].values().sum() for p in procs]
out = []
for l in open("../vzg_fix/card_v6.txt").read().splitlines():
    if l.startswith("rate"):
        l = "rate   " + "  ".join(f"{r:.4f}" for r in rates)
    out.append(l)
open("card_v6_local.txt", "w").write("\n".join(out) + "\n")
print("rates", [round(r, 3) for r in rates])
PY
for s in make_thshape make_steps make_allshape; do
  sed -e 's#\.\./vzg_inputs/SR2P_original_realdata\.root#SR2P_input.root#' -e 's#\.\./vzg_fix/card_v6\.txt#card_v6_local.txt#' ../vzg_thshape/$s.py > $s.py
done
python3 make_thshape.py && python3 make_steps.py && python3 make_allshape.py
sed -i 's#^shapes .*#shapes * * SR2P_realdata_allshape.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC#' card_allshape.txt
grep "^shapes\|^rate" card_allshape.txt
cp ../vzg_thshape/run_step.sh . && ./run_step.sh card_allshape.txt allshape && cat summary_allshape.txt
