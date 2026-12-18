#!/bin/bash
# HTCondor wrapper: run_vzg.sh <year> <sample> <lumi/pb, -1 for data> <xsec/pb, -1 = from tree> <outtag>
y=$1; s=$2; lumi=$3; xs=$4; tag=$5
cd /afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis || exit 2
if [ ! -e /usr/lib64/root/libCore.so.6.40 ]; then echo "NO_SYSTEM_ROOT on $(hostname)"; exit 3; fi
export ROOTSYS=$(root-config --prefix)
out=results_$tag/$y/VZGAnalyzer_%s
mkdir -p results_$tag/$y/VZGAnalyzer_SR2P logdir_$tag/$y
./bin/eventAnalyzer VZGAnalyzer 'SR2P' samples/$y/$s.root "$out/$s.root" $y $lumi $xs -1 0 1 0 0 > logdir_$tag/$y/$s.log 2>&1
rc=$?; echo "$y $s exit=$rc host=$(hostname)"; exit $rc
