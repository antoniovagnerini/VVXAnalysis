#!/bin/bash
# Full VZgamma card chain (main card + v4 dR>0.05 / 4-region dyC weights) on one analyzer round.
#   chain_v5.sh <tag> <cut-weights tag>
#   tag rwt + cut tag dr005_sbmerge_dyC_chk : closure test, must reproduce vzg_dRcut/card_dr005_sbmerge_dyC (v4)
#   tag v5  + cut tag dr005_sbmerge_dyC     : v5 = v4 with the no-HT XGBoost BDT
# Steps: merge -> VZGsystematics/prepare/produceDataCard (card_and_fit.sh) -> 16- and 6-region weight fits from the
# RW_ fills of this round (ratios, eigenmodes, method alternatives) -> dR-cut 4-region dyC weights from its rwTree ->
# all-shape card, reduced set, JES/JER smoothing -> new weights, DY smoothing, shape-only theory, weight-fit unc. ->
# dR>0.05 card -> fits.
set -euo pipefail
X=$1; CT=$2
TA=/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis
C=$TA/condor_vzg
V=/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo
PY=/afs/cern.ch/work/a/avagneri/VZG_standalone/venv/bin/python
export ROOTSYS=$(root-config --prefix)
RES=$(readlink -f $TA/results_$X)
export VZG_RW_BASE=$RES/Run2/VZGAnalyzer_SR2P/ VZG_RWT_TAG=$X
D6=$V/vzg_allshape_${X}rw6; DA=$V/vzg_allshape_$X

echo "### [1] merge + SR2P shapes ($X)"
cd $TA
[ -e $RES/Run2/VZGAnalyzer_SR2P/data_obs.root ] || bash $C/merge_step.sh $X > $C/chain_${X}_merge.log 2>&1
[ -e histogramsForCombine_$X/Run2/SR2P.root ] || bash $C/card_and_fit.sh $X card_$X > $C/chain_${X}_card.log 2>&1
tail -1 $C/chain_${X}_card.log 2>/dev/null || true

echo "### [2] weight fits on this round"
mkdir -p $RES/rwfit $D6
cd $C
$PY rw_fit.py 2>&1 | grep -E "chi2|a_" | head -3
$PY rw6_inputs.py $D6 2>&1 | grep -v Warning
$PY rw6cut.py 0.05 $CT - merge,dyC 2>&1 | grep -v Warning > $RES/rw6cut_$CT.txt; grep -E "chi2/ndf|bins 15-19" $RES/rw6cut_$CT.txt | head -3

echo "### [3] card chain (combine container)"
cat > $C/chain_${X}_incombine.sh <<EOF
set -e
cd $V
./allshape_variant.sh $TA/histogramsForCombine_$X/Run2/SR2P.root $DA > $DA.allshape.log 2>&1 || { tail $DA.allshape.log; exit 1; }
tail -1 $DA.allshape.log
./reduced_shapes.sh $DA
./smooth_fit.sh $DA 2
cd $D6 && python3 ../apply_rw.py $DA/SR2P_realdata_allshape.root SR2P_realdata_allshape.root ratios.npz $DA/card_smooth2.txt card_smooth2.txt
cd $V && ./variant_fit.sh $D6 dysmooth 'DYJetsToLL_M50:*:smooth' 'ZGToLLG:alphas:smooth' '*:jet:smooth'
cd $V && { ./shape_only_theory.sh $D6 dysmooth dysmooth_thso || true; }
cd $V && ./add_rwunc.sh $D6 dysmooth_thso dysmooth_thso_rwu
cd $V && ./add_rwmethod.sh $D6 dysmooth_thso_rwu dysmooth_thso_rwm
cd $V && ./bdt_range_scan2.sh $D6 dysmooth_thso_rwm 0 13
EOF
/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/incombine.sh bash $C/chain_${X}_incombine.sh 2>&1 | grep -E "rates|exp |normalised|added|k=|rror|Trace" | cut -c1-300

echo "### [4] dR(l,gamma)>0.05 card with the 4-region dyC weights"
cd $V/vzg_dRcut && VZG_CUT_SRC=vzg_allshape_${X}rw6 $PY make_cut_card.py "$CT@$X" 2>&1 | grep -v Warning
cd $V && /afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/incombine.sh bash -c "./bdt_range_scan2.sh vzg_dRcut ${CT}_$X 0 13 15" 2>&1 | grep "k=" | cut -c1-400
