#!/bin/bash
# wait for cluster 17714856 (v6 analyzer round), check all 263 pieces exist, then run the full card chain
C=/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg
R=/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_v5/TreeAnalysis/results_v6
while true; do
  n=$(timeout 120 condor_q 17714856 -af ProcId 2>/dev/null | wc -l); rc=$?
  [ "$n" = "0" ] && [ $rc = 0 ] && break
  sleep 300
done
np=$(ls $R/*/VZGAnalyzer_SR2P/pieces/*.root 2>/dev/null | wc -l)
echo "jobs done; SR2P pieces: $np / 263"
grep -L "v5xgb: loaded .*v6_noHT_srsel_xgb.txt" $R/../logdir_v6/*/*.log 2>/dev/null | head -3 | sed 's/^/model NOT loaded in: /'
[ "$np" = "263" ] || { echo "missing pieces -> not running the chain"; exit 3; }
bash $C/chain_v5.sh v6 dr005_sbmerge_dyC > $C/chain_v6.log 2>&1; echo "chain rc=$?"; tail -5 $C/chain_v6.log
