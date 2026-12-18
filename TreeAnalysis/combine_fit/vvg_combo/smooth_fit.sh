#!/bin/bash
# Reduced shape set with smoothed JES/JER templates. usage (in container): ./smooth_fit.sh <allshape dir> [degree]
set -e
cd $1
D=${2:-2}
python3 ../smooth_jet_templates.py SR2P_realdata_allshape.root SR2P_realdata_smooth$D.root $D
sed "s/SR2P_realdata_allshape.root/SR2P_realdata_smooth$D.root/" card_reduced.txt > card_smooth$D.txt
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
text2workspace.py card_smooth$D.txt -o ws_smooth$D.root -m 125 > t2w_smooth$D.log 2>&1
e=$(combine -M Significance ws_smooth$D.root -m 125 -t -1 --expectSignal 1 -n .sm${D}e 2>&1 | grep ^Significance | cut -d" " -f2)
o=$(combine -M Significance ws_smooth$D.root -m 125 -n .sm$D 2>&1 | grep ^Significance | cut -d" " -f2)
m=$(combine -M MultiDimFit ws_smooth$D.root -m 125 --algo singles $F -n .sm$D 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
me=$(combine -M MultiDimFit ws_smooth$D.root -m 125 --algo singles $F -t -1 --expectSignal 1 -n .sm${D}e 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
printf "smoothed JES/JER (pol%s) exp %6.3f  obs %6.3f  mu_obs %s  mu_exp %s\n" "$D" "$e" "$o" "$m" "$me" | tee smooth$D.txt
