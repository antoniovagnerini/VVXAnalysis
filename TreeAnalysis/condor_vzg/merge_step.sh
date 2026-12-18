#!/bin/bash
# Merge VZGAnalyzer SR2P outputs of one step, following the branch's scripts
# (hadd_result_parts.sh, hadd_splittedSig_years.txt, hadd_years.txt):
#   per year: parts -> sample; VZG = WZGTo2L2jG + ZZGTo2L2jG (+ WZG/ZZG copies for VZGsystematics);
#             data periods -> data_obs
#   Run2:     hadd of the four years for VZG, WZG, ZZG, DY, ZG, TT, data_obs
# Usage: condor_vzg/merge_step.sh <tag>   (from TreeAnalysis/)
set -euo pipefail
tag=$1
R=results_$tag
# split jobs (run_vzg_split.sh): add the pieces up first, stop if any sample is incomplete
if ls -d $R/*/VZGAnalyzer_SR2P/pieces > /dev/null 2>&1; then bash $(dirname "$0")/merge_pieces.sh $tag; fi
reg=VZGAnalyzer_SR2P
years="2016preVFP 2016postVFP 2017 2018"
H="hadd -f -k"

for y in $years; do
  d=$R/$y/$reg
  echo "=== $y"
  for s in DYJetsToLL_M50 TTTo2L2Nu; do
    parts=$(ls $d/${s}_part*.root 2>/dev/null || true)
    if [ -n "$parts" ]; then $H $d/$s.root $parts > /dev/null; echo "$s <- $(echo $parts | wc -w) parts"; fi
  done
  $H $d/VZG.root $d/WZGTo2L2jG.root $d/ZZGTo2L2jG.root > /dev/null
  cp -f $d/WZGTo2L2jG.root $d/WZG.root
  cp -f $d/ZZGTo2L2jG.root $d/ZZG.root
  data=$(ls $d | grep -E '^(DoubleEG|DoubleMu|MuonEG|SingleEle|SingleMuon|EGamma)20[0-9]{2}' | sed "s|^|$d/|")
  $H $d/data_obs.root $data > /dev/null; echo "data_obs <- $(echo $data | wc -w) files"
done

out=$R/Run2/$reg
mkdir -p $out
for s in VZG WZG ZZG DYJetsToLL_M50 ZGToLLG TTTo2L2Nu data_obs; do
  $H $out/$s.root $(for y in $years; do echo $R/$y/$reg/$s.root; done) > /dev/null
  echo "Run2 $s done"
done
