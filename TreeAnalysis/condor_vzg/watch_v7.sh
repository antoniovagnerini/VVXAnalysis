#!/bin/bash
# wait for cluster 17732515 (v7 = v6 + UL jet veto maps), check outputs, then run the full card chain
C=/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg
T=/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_jme/TreeAnalysis
while true; do
  n=$(timeout 120 condor_q 17732515 -af ProcId 2>/dev/null | wc -l); rc=${PIPESTATUS[0]}
  [ "$n" = "0" ] && [ "$rc" = "0" ] && break
  sleep 600
done
np=$(ls $T/results_v7/*/VZGAnalyzer_SR2P/pieces/*.root 2>/dev/null | wc -l)
nl=$(grep -l "JME: loaded jet veto map" $T/logdir_v7/*/*.log 2>/dev/null | wc -l)
nm=$(grep -l "v5xgb: loaded .*v6_noHT_srsel_xgb.txt" $T/logdir_v7/*/*.log 2>/dev/null | wc -l)
nf=$(grep -c "(return value 0)" $C/out_v7/condor.log)
echo "jobs done: ok exits $nf/263, SR2P pieces $np/258, veto-map loaded $nl/263, v6 model loaded $nm (258 expected; 5 empty 2016B-ver1 files)"
[ "$np" = "258" ] && [ "$nf" = "263" ] && [ "$nl" = "263" ] || { echo "incomplete -> chain not started"; exit 3; }
cd $C/.. && bash $C/chain_v5.sh v7 dr005_sbmerge_dyC > $C/chain_v7.log 2>&1; echo "chain rc=$?"; tail -6 $C/chain_v7.log
