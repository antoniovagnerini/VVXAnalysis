#!/bin/bash
# In container: ./variant_fit.sh <allshape dir> <tag> <rule> [<rule> ...]   (starts from card_smooth2 = main result card)
cd $1; tag=$2; shift 2
python3 ../treat_templates.py SR2P_realdata_allshape.root SR2P_$tag.root card_smooth2.txt 2 "$@" || exit 1
sed "s/SR2P_realdata_smooth2.root/SR2P_$tag.root/" card_smooth2.txt > card_$tag.txt
# optional: DROP="nuis1 nuis2" removes those nuisance rows
for x in $DROP; do sed -i -e "/^$x /d" -e "s/^kmax .*/kmax */" -e "/ group = /s/ $x\b//g" card_$tag.txt; done
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
text2workspace.py card_$tag.txt -o ws_$tag.root -m 125 > t2w_$tag.log 2>&1
e=$(combine -M Significance ws_$tag.root -m 125 -t -1 --expectSignal 1 -n .$tag.e 2>&1 | grep ^Significance | cut -d" " -f2)
o=$(combine -M Significance ws_$tag.root -m 125 -n .$tag 2>&1 | grep ^Significance | cut -d" " -f2)
m=$(combine -M MultiDimFit ws_$tag.root -m 125 --algo singles $F -n .$tag 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
[ -z "$m" ] && m=$(combine -M MultiDimFit ws_$tag.root -m 125 --algo singles --cminDefaultMinimizerStrategy 0 --rMin -5 --rMax 20 -n .$tag 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
combine -M MultiDimFit ws_$tag.root -m 125 $F --saveFitResult -n .$tag.fr > /dev/null 2>&1
pulls=$(python3 -c "
import ROOT
f=ROOT.TFile.Open('multidimfit.$tag.fr.root'); fr=f.Get('fit_mdf'); ps=[]
it=fr.floatParsFinal()
for i in range(it.getSize()):
    v=it.at(i)
    if v.GetName()!='r' and not v.GetName().startswith('prop_bin'): ps.append((abs(v.getVal()),v.GetName(),v.getVal()))
ps.sort(reverse=True); print(', '.join('%s %+.2f'%(n,x) for a,n,x in ps[:5]))" 2>/dev/null)
printf "%-14s exp %6.3f  obs %6.3f  mu_obs %s | top pulls: %s\n" "$tag" "$e" "$o" "$m" "$pulls" | tee -a variants.txt
