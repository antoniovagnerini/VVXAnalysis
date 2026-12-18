#!/bin/bash
# Build a Run-2 SR2P card with experimental systematics as shapes (theory stays lnN) and fit it.
# Usage (from TreeAnalysis/): condor_vzg/card_shapes.sh <results_tag> <systematics json> <label>
set -euo pipefail
tag=$1; sjson=$2; label=$3
TA=$(pwd); PY=/afs/cern.ch/work/a/avagneri/VZG_standalone/venv/bin/python
export ROOTSYS=$(root-config --prefix) PYTHONPATH=$TA/python
out=combine/cards_step2
cp $sjson data/systematics_Run2.json
$PY python/produceDataCard_VZGamma.py -r SR2P --log error -y Run2 -i histogramsForCombine_$tag combine/SR2P_shapes.json
mv combine/cards/Run2_SR2P_shapes.txt $out/$label.txt
git restore combine/cards/Run2_SR2P.txt 2>/dev/null || true
cd $out
/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/incombine.sh bash -c '
set -e
c='$label'
text2workspace.py $c.txt -o $c.root -m 125 > $c.t2w.log 2>&1
sig_exp=$(combine -M Significance $c.root -t -1 --expectSignal=1 -m 125 -n .$c.exp 2>&1 | grep "^Significance" | cut -d" " -f2)
sig_obs=$(combine -M Significance $c.root -m 125 -n .$c.obs 2>&1 | grep "^Significance" | cut -d" " -f2)
mu_obs=$(combine -M MultiDimFit $c.root -m 125 --algo singles --robustFit 1 --rMin -5 --rMax 20 -n .$c.obs 2>&1 | grep -E "^ *r :" | sed "s/ *r : *//")
mu_exp=$(combine -M MultiDimFit $c.root -t -1 --expectSignal=1 -m 125 --algo singles --robustFit 1 --rMin -5 --rMax 20 -n .$c.exp 2>&1 | grep -E "^ *r :" | sed "s/ *r : *//")
printf "%-28s exp %6.3f sigma  obs %6.3f sigma  mu_obs %s  mu_exp %s\n" "$c" "$sig_exp" "$sig_obs" "$mu_obs" "$mu_exp" | tee $c.fit.txt
'
