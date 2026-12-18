#!/bin/bash
# Combination ZZgamma (4l) + WZgamma (3l) + VZgamma (2l2j) with the VZgamma signal SPLIT into its
# WZgamma (W->qq) and ZZgamma (Z->qq) parts (vzg_split/, from the main VZgamma card: 6-region weights, full card).
# Models: two POIs r_ZZG (4l + 2l Z->qq) and r_WVG (3l + 2l W->qq); three POIs (r_ZZG 4l, r_WZG 3l, r_VZG 2l);
# common r_VVG. Same ZZgamma/WZgamma inputs and correlations as combo3_unblind.sh. Observed (unblinding approved).
# usage: combine_fit/incombine.sh combine_fit/vvg_combo/combo4.sh
set -e
cd "$(dirname "$0")"
D=combo4; mkdir -p $D/zzg
STRIP='s#^\(shapes[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+\)[[:space:]]\+[^[:space:]]\+[[:space:]]*$#\1#'
TO_WZG=()
for y in 16 17 18; do TO_WZG+=(-e "s/^CMS_scale_j_20$y /jesTotal_$y /" -e "s/^CMS_res_j_20$y /jer_$y /" -e "s/\blumi_20$y\b/lumi_$y/g"); done
TO_WZG+=(-e "s/\blumi_13TeV_correlated\b/lumi_fullrun2/g" -e "s/\blumi_13TeV_1718\b/lumi_1718/g")
for c in ../metcut_fit_tribmet100/cards/*_SR4P_*.txt; do sed "${TO_WZG[@]}" -e "$STRIP" $c > $D/zzg/$(basename $c); done
cards=""
for e in 2016preVFP 2016postVFP 2017 2018; do cards="$cards y$e=$D/zzg/${e}_SR4P_phoMC_lepCR_mZZGwp80.txt"; done
for y in 2016 2017 2018; do for r in SR CR1 CR2 CR3; do cards="$cards ${r}_$y=wzg_cms/card_${r}_${y}_fullrun2.txt"; done; done
cards="$cards VZG=vzg_split/card_vzg_split.txt"
combineCards.py -S $cards > $D/card.txt
MSM="-P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel"
W3L="(SR|CR1|CR2|CR3)_201[678]/WZG"; Z4L="y.*/signal-prompt"
text2workspace.py $D/card.txt -o $D/ws2.root -m 125 $MSM --PO "map=$Z4L:r_ZZG[1,-2,10]" --PO "map=VZG/ZZG2l2j:r_ZZG[1,-2,10]" \
   --PO "map=$W3L:r_WVG[1,-2,10]" --PO "map=VZG/WZG2l2j:r_WVG[1,-2,10]" > $D/t2w2.log 2>&1
text2workspace.py $D/card.txt -o $D/ws3.root -m 125 $MSM --PO "map=$Z4L:r_ZZG[1,-2,10]" --PO "map=$W3L:r_WZG[1,-2,10]" \
   --PO "map=VZG/(WZG2l2j|ZZG2l2j):r_VZG[1,-5,20]" > $D/t2w3.log 2>&1
text2workspace.py $D/card.txt -o $D/ws1.root -m 125 $MSM --PO "map=$Z4L:r_VVG[1,-2,10]" --PO "map=$W3L:r_VVG[1,-2,10]" \
   --PO "map=VZG/(WZG2l2j|ZZG2l2j):r_VVG[1,-2,10]" > $D/t2w1.log 2>&1
FIT="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001"
cd $D
sig() {  # ws poi others [extra]
  combine -M Significance $1 -m 125 --redefineSignalPOIs $2 --floatParameters $3 ${@:4} 2>&1 | grep '^Significance' | awk '{print $2}'
}
echo "===== two POIs: r_ZZG (4l + 2l Z->qq), r_WVG (3l + 2l W->qq)"
combine -M MultiDimFit ws2.root -m 125 --algo singles -P r_ZZG -P r_WVG --floatOtherPOIs 1 $FIT -n .obs2 > mdf2.log 2>&1
grep -E '^ *r_(ZZG|WVG) :' mdf2.log
combine -M MultiDimFit ws2.root -m 125 $FIT --saveFitResult -n .obs2fr > mdffr2.log 2>&1
python3 -c "
import ROOT; f=ROOT.TFile('multidimfit.obs2fr.root'); r=f.Get('fit_mdf'); print('   rho(r_ZZG, r_WVG) = %.3f' % r.correlation('r_ZZG','r_WVG'))"
echo "   r_ZZG significance: obs $(sig ws2.root r_ZZG r_WVG)  exp $(sig ws2.root r_ZZG r_WVG -t -1 --setParameters r_ZZG=1,r_WVG=1)"
echo "   r_WVG significance: obs $(sig ws2.root r_WVG r_ZZG)  exp $(sig ws2.root r_WVG r_ZZG -t -1 --setParameters r_ZZG=1,r_WVG=1)"
echo "===== three POIs: r_ZZG (4l), r_WZG (3l), r_VZG (2l2j)"
combine -M MultiDimFit ws3.root -m 125 --algo singles -P r_ZZG -P r_WZG -P r_VZG --floatOtherPOIs 1 $FIT -n .obs3 > mdf3.log 2>&1
grep -E '^ *r_(ZZG|WZG|VZG) :' mdf3.log
for p in r_ZZG r_WZG r_VZG; do
  o=$(echo r_ZZG,r_WZG,r_VZG | tr ',' '\n' | grep -v $p | paste -sd,)
  echo "   $p significance: obs $(sig ws3.root $p $o)  exp $(sig ws3.root $p $o -t -1 --setParameters r_ZZG=1,r_WZG=1,r_VZG=1)"
done
echo "===== common r_VVG"
combine -M MultiDimFit ws1.root -m 125 --algo singles $FIT -n .obs1 2>&1 | grep -E '^ *r_VVG :'
echo "   r_VVG significance: obs $(combine -M Significance ws1.root -m 125 2>&1 | grep '^Significance' | awk '{print $2}')  exp $(combine -M Significance ws1.root -m 125 -t -1 --setParameters r_VVG=1 2>&1 | grep '^Significance' | awk '{print $2}')"
