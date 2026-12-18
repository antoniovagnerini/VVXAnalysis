#!/bin/bash
# y16_chain.sh <tag>: assemble results_<tag> (rerun MC + links to the unchanged wp80 outputs), merge, build the main-result-equivalent
# card (all shapes -> reduced -> JES/JER smoothed pol2) and fit; per-year data/MC in the top BDT bins.
set -eo pipefail
tag=$1
Y=/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_y16/TreeAnalysis; W=/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_wp80/TreeAnalysis/results_wp80
MAIN=/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis; CB=/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit
for y in 2016preVFP 2016postVFP 2017 2018; do
  d=$Y/results_$tag/$y/VZGAnalyzer_SR2P; mkdir -p $d
  for f in $W/$y/VZGAnalyzer_SR2P/*.root; do
    b=$(basename $f)
    case $b in VZG.root|WZG.root|ZZG.root|data_obs.root) continue;; esac
    if [[ $b == DYJetsToLL_M50.root || $b == TTTo2L2Nu.root ]] && ls $W/$y/VZGAnalyzer_SR2P/${b%.root}_part*.root >/dev/null 2>&1; then continue; fi
    [ -e $d/$b ] || ln -s $f $d/$b
  done
done
cd $Y && export ROOTSYS=$(root-config --prefix) && bash $MAIN/condor_vzg/merge_step.sh $tag > merge_$tag.log 2>&1
ln -sfn $Y/results_$tag $MAIN/results_$tag
cd $MAIN && bash condor_vzg/card_and_fit.sh $tag f10_$tag > card_$tag.log 2>&1 || true
cat combine/cards_step2/f10_$tag.fit.txt 2>/dev/null
cd $CB/vvg_combo && ../incombine.sh ./allshape_variant.sh $MAIN/histogramsForCombine_$tag/Run2/SR2P.root vzg_allshape_$tag > allshape_$tag.log 2>&1
../incombine.sh ./reduced_shapes.sh vzg_allshape_$tag > /dev/null 2>&1
../incombine.sh ./smooth_fit.sh vzg_allshape_$tag 2 2>&1 | grep -E "smoothed" || true
if ! grep -q "mu_obs [+-][0-9]" vzg_allshape_$tag/smooth2.txt 2>/dev/null; then sed -i 's/^F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"/F="--cminDefaultMinimizerStrategy 0 --rMin -5 --rMax 20"/' smooth_fit.sh; ../incombine.sh ./smooth_fit.sh vzg_allshape_$tag 2 2>&1 | grep smoothed; fi
python3 - $Y/results_$tag <<'PY'
import sys, uproot
R=sys.argv[1]
for y in ('2016preVFP','2016postVFP','2017','2018'):
    f={p:uproot.open(f'{R}/{y}/VZGAnalyzer_SR2P/{p}.root')['SYS_BDTScore_central'].values() for p in ('data_obs','ZGToLLG','DYJetsToLL_M50','TTTo2L2Nu','VZG')}
    b=f['ZGToLLG']+f['DYJetsToLL_M50']+f['TTTo2L2Nu']; s=f['VZG']; d=f['data_obs']
    out=[]
    for sl in (slice(0,11),slice(15,20),slice(18,20)):
        out.append(f"{d[sl].sum()/(b[sl].sum()+s[sl].sum()):.3f} ({(d[sl].sum()-b[sl].sum())/s[sl].sum():+.1f})")
    print(f'{y:12s} d/(b+s) [(d-b)/s]: bins0-10 {out[0]}  bins15-19 {out[1]}  bins18-19 {out[2]}')
PY
