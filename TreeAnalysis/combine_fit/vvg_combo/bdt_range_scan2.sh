#!/bin/bash
# Fit card_<base>.txt (templates SR2P_<base>.root) using only BDT bins >= k. In container:
#   ./bdt_range_scan2.sh <allshape dir> <base tag> <k> ...
cd $1; base=$2; shift 2
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
for k in "$@"; do
  r=$(python3 ../slice_bdt.py SR2P_$base.root SR2P_${base}_bdt$k.root $k)
  rate=$(echo "$r" | awk '$1=="VZG"{a=$2} $1=="TTTo2L2Nu"{b=$2} $1=="ZGToLLG"{c=$2} $1=="DYJetsToLL_M50"{d=$2} END{printf "rate   %s  %s  %s  %s", a,b,c,d}')
  sed -e "s/SR2P_$base.root/SR2P_${base}_bdt$k.root/" -e "s/^rate .*/$rate/" card_$base.txt > card_${base}_bdt$k.txt
  text2workspace.py card_${base}_bdt$k.txt -o ws_${base}_bdt$k.root -m 125 > t2w_${base}_bdt$k.log 2>&1
  e=$(combine -M Significance ws_${base}_bdt$k.root -m 125 -t -1 --expectSignal 1 -n .${base}b${k}e 2>&1 | grep ^Significance | cut -d" " -f2)
  o=$(combine -M Significance ws_${base}_bdt$k.root -m 125 -n .${base}b$k 2>&1 | grep ^Significance | cut -d" " -f2)
  m=$(combine -M MultiDimFit ws_${base}_bdt$k.root -m 125 --algo singles $F -n .${base}b$k 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
  [ -z "$m" ] && m=$(combine -M MultiDimFit ws_${base}_bdt$k.root -m 125 --algo singles --cminDefaultMinimizerStrategy 0 --rMin -5 --rMax 20 -n .${base}b$k 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
  combine -M MultiDimFit ws_${base}_bdt$k.root -m 125 $F --saveFitResult -n .${base}b${k}fr > /dev/null 2>&1
  pulls=$(python3 -c "
import ROOT
f=ROOT.TFile.Open('multidimfit.${base}b${k}fr.root'); fr=f.Get('fit_mdf'); out=[]
for n in ('CMS_VZG_bkgNonClosure','alphas','QCDscale_V','QCDscale_Vgamma','CMS_pileup','CMS_eff_g_IDMVA','CMS_SMP26006_ZXrwgt','CMS_scale_j_FlavorQCD'):
    v=fr.floatParsFinal().find(n)
    if v: out.append('%s %+.2f'%(n,v.getVal()))
print(', '.join(out))" 2>/dev/null)
  d=$(echo "$r" | awk '$1=="data_obs"{print $2}'); b=$(echo "$r" | awk '$1!="VZG" && $1!="data_obs"{s+=$2} END{print s}'); s=$(echo "$r" | awk '$1=="VZG"{print $2}')
  printf "%-12s k=%2s  data %7.0f  B %8.1f  S %6.1f  d/(B+S) %.3f | exp %6.3f obs %6.3f mu_obs %s | pulls: %s\n" "$base" "$k" "$d" "$b" "$s" "$(echo "$d $b $s" | awk '{print $1/($2+$3)}')" "$e" "$o" "$m" "$pulls" | tee -a bdt_range_scan2.txt
done
