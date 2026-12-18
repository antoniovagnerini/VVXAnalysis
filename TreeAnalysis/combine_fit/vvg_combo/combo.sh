#!/bin/bash
# Test combination ZZgamma (SMP-24-014 triboson region, MET < 100 GeV, corrected gg->2e2mu xs) + WZgamma (SMP-22-018,
# SR + 3 CRs x 3 years), two POIs: r_ZZG (signal-prompt; signal-nonpro is a background, as in the ZZgamma cards) and
# r_WZG (WZG in the WZgamma channels).
# Correlations are made by renaming ZZgamma lnN nuisances to the WZgamma names (WZgamma JES/JER are shapes):
#   A  nothing correlated (no common names)
#   B  JES/JER per year:  CMS_scale_j_20YY -> jesTotal_YY, CMS_res_j_20YY -> jer_YY
#   C  B + luminosity:    lumi_20YY -> lumi_YY, lumi_13TeV_correlated -> lumi_fullrun2, lumi_13TeV_1718 -> lumi_1718
# Theory: with WZG_CARDS=wzg_cms the WZgamma theory rows carry the ZZgamma names (QCDscale_VVgamma/_VV/_VVV/_Vgamma,
#   pdf_qqbar), so any variant run with them also correlates theory.
# The ZZgamma background WZGTo3LNuG stays a background (as in the published models).
# WZG_CARDS=wzg_shapeonly uses the WZgamma cards with signal theory as shape only (see wzg_shapeonly/make_shapeonly.py);
# TAG=<name> appends _<name> to the output directories.
# usage: combine_fit/incombine.sh combine_fit/vvg_combo/combo.sh [variants, default "A B C"]
set -e
cd "$(dirname "$0")"
ZZG=../metcut_fit_tribmet100/cards
W=${WZG_CARDS:-../wzg_datacards/input/significance}
VARIANTS=${*:-A B C}
POIS="--PO map=(SR|CR1|CR2|CR3)_201[678]/WZG:r_WZG[1,-1,5] --PO map=y.*/signal-prompt:r_ZZG[1,-1,5]"
FIT="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --cminDefaultMinimizerStrategy 2"
ASIMOV="-t -1 --setParameters r_ZZG=1,r_WZG=1"

for v in $VARIANTS; do
  D=combo_$v${TAG:+_$TAG}
  mkdir -p $D/zzg
  for c in $ZZG/*_SR4P_*.txt; do
    sed_args=()
    if [ $v != A ]; then
      for y in 16 17 18; do sed_args+=(-e "s/^CMS_scale_j_20$y /jesTotal_$y /" -e "s/^CMS_res_j_20$y /jer_$y /"); done
    fi
    if [ $v = C ]; then
      for y in 16 17 18; do sed_args+=(-e "s/\blumi_20$y\b/lumi_$y/g"); done
      sed_args+=(-e "s/\blumi_13TeV_correlated\b/lumi_fullrun2/g" -e "s/\blumi_13TeV_1718\b/lumi_1718/g")
    fi
    # ZZgamma cards are pure lnN: drop the systematic-template pattern from the shapes line, so that rows merged with
    # WZgamma shape rows ("shape?") cannot pick up unused ZZgamma templates of the same name (e.g. pdf_qqbar, QCDscale_VV)
    sed_args+=(-e 's#^\(shapes[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+\)[[:space:]]\+[^[:space:]]\+[[:space:]]*$#\1#')
    sed "${sed_args[@]}" $c > $D/zzg/$(basename $c)
  done
  cards=""
  for e in 2016preVFP 2016postVFP 2017 2018; do cards="$cards y$e=$D/zzg/${e}_SR4P_phoMC_lepCR_mZZGwp80.txt"; done
  for y in 2016 2017 2018; do for r in SR CR1 CR2 CR3; do cards="$cards ${r}_$y=$W/card_${r}_${y}_fullrun2.txt"; done; done
  combineCards.py -S $cards > $D/card.txt
  text2workspace.py $D/card.txt -o $D/ws.root -m 125 -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel $POIS > $D/t2w.log 2>&1
  common=$(awk 'NF>1 && ($2=="lnN"||$2=="shape"||$2=="shape?") {print $1}' $D/zzg/*.txt | sort -u | comm -12 - <(awk 'NF>1 && ($2=="lnN"||$2=="shape") {print $1}' $W/card_*_fullrun2.txt | sort -u) | tr '\n' ' ')
  echo "===== variant $v   common nuisances: ${common:-none}"
  cd $D
  for tag in obs exp; do
    opt=""; [ $tag = exp ] && opt="$ASIMOV"
    combine -M MultiDimFit ws.root -m 125 --algo singles -P r_ZZG -P r_WZG --floatOtherPOIs 1 $FIT $opt -n .$tag > mdf_$tag.log 2>&1
    combine -M MultiDimFit ws.root -m 125 $FIT $opt --saveFitResult -n .${tag}fr > mdffr_$tag.log 2>&1
    echo "-- $tag: $(grep -E '^ *r_(ZZG|WZG) :' mdf_$tag.log | tr -s ' ' | tr '\n' ' ')"
    for p in r_ZZG r_WZG; do
      o=r_WZG; [ $p = r_WZG ] && o=r_ZZG
      s=$(combine -M Significance ws.root -m 125 --redefineSignalPOIs $p --setParameters $o=1 --floatParameters $o $opt 2>&1 | grep '^Significance' || true)
      [ $tag = exp ] && s=$(combine -M Significance ws.root -m 125 --redefineSignalPOIs $p -t -1 --setParameters r_ZZG=1,r_WZG=1 --floatParameters $o 2>&1 | grep '^Significance' || true)
      echo "   $p significance: $s"
    done
    python3 - multidimfit.${tag}fr.root <<'PY'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1]); r = f.Get("fit_mdf")
print("   corr(r_ZZG, r_WZG) = %+.4f" % r.correlation("r_ZZG", "r_WZG"))
PY
  done
  cd ..
done
