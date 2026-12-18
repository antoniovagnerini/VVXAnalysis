#!/bin/bash
# Rebuild the Run-2 SR2P datacard from merged results and fit it.
# Usage (from TreeAnalysis/): condor_vzg/card_and_fit.sh <results_tag> <label>
#   systematics (fresh JSON) -> prepareVZGHistoCombine -> produceDataCard_VZGamma -> combine/cards_step2/<label>.txt
#   then fits in the Combine container: expected and observed significance, observed and expected mu.
set -euo pipefail
tag=$1; label=$2
TA=$(pwd)
PY=/afs/cern.ch/work/a/avagneri/VZG_standalone/venv/bin/python
export ROOTSYS=$(root-config --prefix) PYTHONPATH=$TA/python
hist=histogramsForCombine_$tag
out=combine/cards_step2; mkdir -p $out

rm -f data/systematics_Run2.json
$PY python/VZGsystematics.py -A VZGAnalyzer --log error -r SR2P -y Run2 -i results_$tag
$PY python/prepareVZGHistoCombine.py --log error -r SR2P -y Run2 -i results_$tag -o $hist --cap-rel-stat DYJetsToLL_M50=0.05
$PY python/produceDataCard_VZGamma.py -r SR2P --log error -y Run2 -i $hist combine/SR2P.json
cp combine/cards/Run2_SR2P.txt $out/$label.txt
git restore combine/cards/Run2_SR2P.txt     # the script overwrites a committed card
cp data/systematics_Run2.json $out/$label.systematics.json
# LUMI1718=1: inputs are 2017+2018 only -> lumi lnN of that combination (utils23 per-year values, lumi-weighted)
if [ -n "${LUMI1718:-}" ]; then
  sed -i -E -e 's/^CMS_lumi_Run2( +lnN.*)/CMS_lumi_1718uncorr\1/' $out/$label.txt
  awk '{if($1=="CMS_lumi_1718uncorr"){for(i=3;i<=NF;i++)$i="1.0121"} else if($1=="CMS_lumi_13TeV_correlated"){for(i=3;i<=NF;i++)$i="1.0155"} else if($1=="CMS_lumi_13TeV_1718"){for(i=3;i<=NF;i++)$i="1.0036"} else if($1=="lumi" && $2=="group"){$4="CMS_lumi_1718uncorr"} print}' $out/$label.txt > $out/$label.tmp && mv $out/$label.tmp $out/$label.txt
fi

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
