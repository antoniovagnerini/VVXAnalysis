#!/bin/bash
# Reduced shape set with smoothed JES/JER AND pileup templates. usage (in container): ./smooth_pu_fit.sh <allshape dir> [degree]
set -e
cd $1
D=${2:-2}
python3 ../smooth_jet_templates.py SR2P_realdata_allshape.root SR2P_realdata_smoothpu$D.root $D CMS_pileup
sed "s/SR2P_realdata_allshape.root/SR2P_realdata_smoothpu$D.root/" card_reduced.txt > card_smoothpu$D.txt
F="--cminDefaultMinimizerStrategy 0 --rMin -5 --rMax 20"   # strategy 0: the default robustFit setup fails for wp90 pol2
text2workspace.py card_smoothpu$D.txt -o ws_smoothpu$D.root -m 125 > t2w_smoothpu$D.log 2>&1
e=$(combine -M Significance ws_smoothpu$D.root -m 125 -t -1 --expectSignal 1 -n .smpu${D}e 2>&1 | grep ^Significance | cut -d" " -f2)
o=$(combine -M Significance ws_smoothpu$D.root -m 125 -n .smpu$D 2>&1 | grep ^Significance | cut -d" " -f2)
m=$(combine -M MultiDimFit ws_smoothpu$D.root -m 125 --algo singles $F -n .smpu$D 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
combine -M MultiDimFit ws_smoothpu$D.root -m 125 --algo none --saveFitResult $F -n .pull_smoothpu$D > /dev/null 2>&1
p=$(python3 -c "
import ROOT
fr=ROOT.TFile.Open('multidimfit.pull_smoothpu$D.root').Get('fit_mdf')
ps=sorted([(q.GetName(),q.getVal()) for q in fr.floatParsFinal() if q.GetName()!='r' and not q.GetName().startswith('prop_bin')],key=lambda t:-abs(t[1]))
print(', '.join(f'{n} {v:+.2f}' for n,v in ps[:6]))")
printf "smoothed JES/JER+PU (pol%s) exp %6.3f  obs %6.3f  mu_obs %s\n   pulls: %s\n" "$D" "$e" "$o" "$m" "$p" | tee smoothpu$D.txt
