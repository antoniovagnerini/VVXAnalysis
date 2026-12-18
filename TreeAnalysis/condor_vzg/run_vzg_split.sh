#!/bin/bash
# HTCondor wrapper for one piece of one input file:
# run_vzg_split.sh <TreeAnalysis dir> <year> <sample> <lumi/pb> <xsec/pb> <outtag> <piece> <npieces> [SYS histoType]
# Needs the VZG_NPIECES/VZG_PIECE patch in EventAnalyzer::loop. Output goes to
# results_<tag>/<year>/VZGAnalyzer_SR2P/pieces/<sample>__p<i>of<N>.root; merge_pieces.sh adds them up.
ta=$1; y=$2; s=$3; lumi=$4; xs=$5; tag=$6; i=$7; n=$8
export VZG_PIECE=$i VZG_NPIECES=$n
[ -n "$9" ] && export VZG_SYS_HISTOTYPE=$9
cd "$ta" || exit 2
if [ ! -e /usr/lib64/root/libCore.so.6.40 ]; then echo "NO_SYSTEM_ROOT on $(hostname)"; exit 3; fi
export ROOTSYS=$(root-config --prefix)
p=${s}__p${i}of${n}
mkdir -p results_$tag/$y/VZGAnalyzer_SR2P/pieces results_$tag/$y/VZGAnalyzer_SR2P_features/pieces logdir_$tag/$y
./bin/eventAnalyzer VZGAnalyzer 'SR2P' samples/$y/$s.root "results_$tag/$y/VZGAnalyzer_%s/pieces/$p.root" $y $lumi $xs -1 0 1 0 0 > logdir_$tag/$y/$p.log 2>&1
rc=$?; echo "$y $p exit=$rc host=$(hostname) commit=$(git -C "$ta" rev-parse --short HEAD)"; exit $rc
