#!/bin/bash
# HTCondor wrapper: run_vzg2.sh <TreeAnalysis dir> <year> <sample> <lumi/pb> <xsec/pb> <outtag>
# Like run_vzg.sh, but with the build (worktree) to use as first argument.
ta=$1; y=$2; s=$3; lumi=$4; xs=$5; tag=$6
cd "$ta" || exit 2
if [ ! -e /usr/lib64/root/libCore.so.6.40 ]; then echo "NO_SYSTEM_ROOT on $(hostname)"; exit 3; fi
export ROOTSYS=$(root-config --prefix)
mkdir -p results_$tag/$y/VZGAnalyzer_SR2P results_$tag/$y/VZGAnalyzer_SR2P_features logdir_$tag/$y
./bin/eventAnalyzer VZGAnalyzer 'SR2P' samples/$y/$s.root "results_$tag/$y/VZGAnalyzer_%s/$s.root" $y $lumi $xs -1 0 1 0 0 > logdir_$tag/$y/$s.log 2>&1
rc=$?; echo "$y $s exit=$rc host=$(hostname) commit=$(git -C "$ta" rev-parse --short HEAD)"; exit $rc
