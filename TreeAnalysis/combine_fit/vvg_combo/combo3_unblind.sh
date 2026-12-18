#!/bin/bash
# UNBLINDED three-way combination ZZgamma + WZgamma + VZgamma (unblinding approved, 10 Dec 2026).
# Same inputs and correlations as combo3.sh, but the VZgamma card reads the ORIGINAL shapes file with real data
# (vzg_inputs/SR2P_original_realdata.root). Output in combo3_unblind/. The blinded setup (combo3.sh) is unchanged.
# usage: combine_fit/incombine.sh combine_fit/vvg_combo/combo3_unblind.sh
set -e
cd "$(dirname "$0")"
D=combo3_unblind; mkdir -p $D/zzg $D/vzg
STRIP='s#^\(shapes[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+\)[[:space:]]\+[^[:space:]]\+[[:space:]]*$#\1#'
TO_WZG=()
for y in 16 17 18; do TO_WZG+=(-e "s/^CMS_scale_j_20$y /jesTotal_$y /" -e "s/^CMS_res_j_20$y /jer_$y /" -e "s/\blumi_20$y\b/lumi_$y/g"); done
TO_WZG+=(-e "s/\blumi_13TeV_correlated\b/lumi_fullrun2/g" -e "s/\blumi_13TeV_1718\b/lumi_1718/g")
for c in ../metcut_fit_tribmet100/cards/*_SR4P_*.txt; do sed "${TO_WZG[@]}" -e "$STRIP" $c > $D/zzg/$(basename $c); done
sed "${TO_WZG[@]}" -e "$STRIP" -e "s#\.\./vzg_inputs/SR2P.root#$PWD/vzg_inputs/SR2P_original_realdata.root#" vzg_fix/card_v6.txt > $D/vzg/card_vzg.txt
# VZgamma alone, real data, original CMS names (fix 6 card)
sed -e "$STRIP" -e "s#\.\./vzg_inputs/SR2P.root#$PWD/vzg_inputs/SR2P_original_realdata.root#" vzg_fix/card_v6.txt > $D/vzg/card_vzg_alone.txt
grep -q "SR2P_original_realdata.root" $D/vzg/card_vzg.txt
cards=""
for e in 2016preVFP 2016postVFP 2017 2018; do cards="$cards y$e=$D/zzg/${e}_SR4P_phoMC_lepCR_mZZGwp80.txt"; done
for y in 2016 2017 2018; do for r in SR CR1 CR2 CR3; do cards="$cards ${r}_$y=wzg_cms/card_${r}_${y}_fullrun2.txt"; done; done
cards="$cards VZG=$D/vzg/card_vzg.txt"
combineCards.py -S $cards > $D/card.txt
MSM="-P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel"
text2workspace.py $D/card.txt -o $D/ws3.root -m 125 $MSM --PO "map=(SR|CR1|CR2|CR3)_201[678]/WZG:r_WZG[1,-1,5]" \
   --PO "map=y.*/signal-prompt:r_ZZG[1,-1,5]" --PO "map=VZG/VZG:r_VZG[1,-5,20]" > $D/t2w3.log 2>&1
text2workspace.py $D/card.txt -o $D/ws1.root -m 125 $MSM --PO "map=(SR|CR1|CR2|CR3)_201[678]/WZG:r_VVG[1,-1,5]" \
   --PO "map=y.*/signal-prompt:r_VVG[1,-1,5]" --PO "map=VZG/VZG:r_VVG[1,-1,5]" > $D/t2w1.log 2>&1
text2workspace.py $D/card.txt -o $D/ws_r.root -m 125 > $D/t2w_r.log 2>&1      # default model: r on the three signals (process ID 0)
text2workspace.py $D/vzg/card_vzg_alone.txt -o $D/ws_vzg.root -m 125 > $D/t2w_vzg.log 2>&1
FIT="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001"
cd $D
echo "===== VZgamma alone (fixes 1-6), observed"
echo "   significance: $(combine -M Significance ws_vzg.root -m 125 -n .vzg 2>&1 | grep '^Significance')   (expected: $(combine -M Significance ws_vzg.root -m 125 -t -1 --expectSignal 1 -n .vzgexp 2>&1 | grep '^Significance'))"
echo "   mu: $(combine -M MultiDimFit ws_vzg.root -m 125 --algo singles $FIT --rMin -5 --rMax 20 -n .vzg 2>&1 | grep -E '^ *r :')"
echo "===== three-way, observed, three POIs"
combine -M MultiDimFit ws3.root -m 125 --algo singles -P r_ZZG -P r_WZG -P r_VZG --floatOtherPOIs 1 $FIT -n .obs3 > mdf3.log 2>&1
grep -E '^ *r_(ZZG|WZG|VZG) :' mdf3.log
for p in r_ZZG r_WZG r_VZG; do
  others=$(echo r_ZZG,r_WZG,r_VZG | tr ',' '\n' | grep -v $p | paste -sd,)
  echo "   $p observed significance: $(combine -M Significance ws3.root -m 125 --redefineSignalPOIs $p --floatParameters $others 2>&1 | grep '^Significance')"
done
combine -M MultiDimFit ws3.root -m 125 $FIT --saveFitResult -n .obs3fr > mdffr3.log 2>&1
echo "===== three-way, observed, common signal strength r_VVG"
combine -M MultiDimFit ws1.root -m 125 --algo singles $FIT -n .obs1 2>&1 | grep -E '^ *r_VVG :'
echo "   r_VVG observed significance: $(combine -M Significance ws1.root -m 125 2>&1 | grep '^Significance')"
echo "   r_VVG expected significance: $(combine -M Significance ws1.root -m 125 -t -1 --setParameters r_VVG=1 2>&1 | grep '^Significance')"
echo "===== compatibility of a common mu with ZZG / WZG / VZG separately (ChannelCompatibilityCheck, 2 dof)"
combine -M ChannelCompatibilityCheck ws_r.root -m 125 -g y20 -g _201 -g VZG --rMin -5 --rMax 20 $FIT -n .ccc 2>&1 | grep -iE "Chi2|best fit|Alternate|^ *r " | head -8
