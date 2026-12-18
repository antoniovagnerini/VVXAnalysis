#!/bin/bash
# In container: ./nc_fit.sh <dir> <base tag> <new tag> [DROP=...]
# Adds the sideband non-closure shape nuisance CMS_VZG_bkgNonClosure (ZGToLLG, DYJetsToLL_M50) to card_<base>.txt and fits.
cd $1; base=$2; tag=$3
python3 - "$base" "$tag" <<'PY'
import sys, ROOT, shutil
base, tag = sys.argv[1:3]
sm = [float(v) for v in open('nonclosure_smooth.txt').read().split()]
shutil.copy(f'SR2P_{base}.root', f'SR2P_{tag}.root')
f = ROOT.TFile.Open(f'SR2P_{tag}.root', 'UPDATE'); d = f.Get('BDTScore'); d.cd()
for p in ('ZGToLLG', 'DYJetsToLL_M50'):
    h = d.Get(p)
    for var, fn in (('Up', lambda c, s: c*s), ('Down', lambda c, s: c/s)):
        o = h.Clone(f'{p}_CMS_VZG_bkgNonClosure{var}')
        for b in range(1, h.GetNbinsX()+1):
            o.SetBinContent(b, fn(h.GetBinContent(b), sm[b-1])); o.SetBinError(b, fn(h.GetBinError(b), sm[b-1]))
        o.Scale(h.Integral()/o.Integral())
        o.Write(o.GetName(), ROOT.TObject.kOverwrite)
f.Close()
PY
sed "s/SR2P_$base.root/SR2P_$tag.root/" card_$base.txt > card_$tag.txt
python3 - "$tag" <<'PY'
import sys
tag = sys.argv[1]; L = open(f'card_{tag}.txt').read().split('\n')
i = next(n for n, l in enumerate(L) if l.startswith('rate'))
L.insert(i+2, 'CMS_VZG_bkgNonClosure shape - - 1 1')
open(f'card_{tag}.txt', 'w').write('\n'.join(L))
PY
for x in $DROP; do sed -i -e "/^$x /d" -e "/ group = /s/ $x\b//g" card_$tag.txt; done
sed -i "s/^kmax .*/kmax */" card_$tag.txt
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
text2workspace.py card_$tag.txt -o ws_$tag.root -m 125 > t2w_$tag.log 2>&1 || { tail -5 t2w_$tag.log; exit 1; }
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
