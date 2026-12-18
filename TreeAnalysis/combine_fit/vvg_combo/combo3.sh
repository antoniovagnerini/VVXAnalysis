#!/bin/bash
# EXPECTED-ONLY three-way combination ZZgamma + WZgamma + VZgamma. VZgamma is blinded: only Asimov (-t -1) fits here,
# and its shapes file is the pseudo-data copy (vzg_inputs/SR2P.root, data_obs = pre-fit s+b). Never add observed fits.
# Inputs: ZZgamma cards (MET < 100 GeV), WZgamma cards with CMS theory names and shape-only signal theory (wzg_cms),
#         VZgamma card after fixes 1-6 (vzg_fix/card_v6.txt).
# Correlations (by name): luminosity, JER per year, JES per year ZZgamma<->WZgamma (VZgamma regrouped JES sources stay
#   separate), theory (QCDscale_VVgamma/_VV/_VVV ZZgamma<->WZgamma, QCDscale_Vgamma WZgamma<->VZgamma, pdf_qqbar all three,
#   alphas ZZgamma<->VZgamma), CMS_eff_e/_m/_g_IDMVA and CMS_l1_prefiring ZZgamma<->VZgamma.
# LEPCORR=1: extreme test, ZZgamma/VZgamma CMS_eff_e -> Electron_ID_Weight, CMS_eff_m -> Muon_ID_Weight (fully correlated
#   with the WZgamma lepton ID shapes, although the IDs differ); output in combo3_lepcorr/.
# usage: combine_fit/incombine.sh combine_fit/vvg_combo/combo3.sh
set -e
cd "$(dirname "$0")"
D=combo3${LEPCORR:+_lepcorr}; mkdir -p $D/zzg $D/vzg
STRIP='s#^\(shapes[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+[^[:space:]]\+\)[[:space:]]\+[^[:space:]]\+[[:space:]]*$#\1#'
TO_WZG=()
for y in 16 17 18; do TO_WZG+=(-e "s/^CMS_scale_j_20$y /jesTotal_$y /" -e "s/^CMS_res_j_20$y /jer_$y /" -e "s/\blumi_20$y\b/lumi_$y/g"); done
TO_WZG+=(-e "s/\blumi_13TeV_correlated\b/lumi_fullrun2/g" -e "s/\blumi_13TeV_1718\b/lumi_1718/g")
[ -n "$LEPCORR" ] && TO_WZG+=(-e "s/^CMS_eff_e /Electron_ID_Weight /" -e "s/^CMS_eff_m /Muon_ID_Weight /")
for c in ../metcut_fit_tribmet100/cards/*_SR4P_*.txt; do sed "${TO_WZG[@]}" -e "$STRIP" $c > $D/zzg/$(basename $c); done
sed "${TO_WZG[@]}" -e "$STRIP" -e "s#\.\./vzg_inputs/SR2P.root#$PWD/vzg_inputs/SR2P.root#" vzg_fix/card_v6.txt > $D/vzg/card_vzg.txt
cards=""
for e in 2016preVFP 2016postVFP 2017 2018; do cards="$cards y$e=$D/zzg/${e}_SR4P_phoMC_lepCR_mZZGwp80.txt"; done
for y in 2016 2017 2018; do for r in SR CR1 CR2 CR3; do cards="$cards ${r}_$y=wzg_cms/card_${r}_${y}_fullrun2.txt"; done; done
cards="$cards VZG=$D/vzg/card_vzg.txt"
combineCards.py -S $cards > $D/card.txt
MSM="-P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel"
text2workspace.py $D/card.txt -o $D/ws3.root -m 125 $MSM --PO "map=(SR|CR1|CR2|CR3)_201[678]/WZG:r_WZG[1,-1,5]" \
   --PO "map=y.*/signal-prompt:r_ZZG[1,-1,5]" --PO "map=VZG/VZG:r_VZG[1,-3,5]" > $D/t2w3.log 2>&1
text2workspace.py $D/card.txt -o $D/ws1.root -m 125 $MSM --PO "map=(SR|CR1|CR2|CR3)_201[678]/WZG:r_VVG[1,-1,5]" \
   --PO "map=y.*/signal-prompt:r_VVG[1,-1,5]" --PO "map=VZG/VZG:r_VVG[1,-1,5]" > $D/t2w1.log 2>&1
echo "===== shared nuisances (rows used by more than one analysis):"
python3 - $D/card.txt <<'PY'
import sys
lines = open(sys.argv[1]).read().splitlines()
bins = next(l.split()[1:] for l in lines if l.startswith("bin") and len(l.split()) > 20)
def ana(b): return "ZZG" if b.startswith("y") else ("VZG" if b == "VZG" else "WZG")
for l in lines:
    t = l.split()
    if len(t) == len(bins) + 2 and t[1] in ("lnN", "shape", "shape?"):
        used = sorted({ana(b) for b, x in zip(bins, t[2:]) if x not in ("-", "0")})
        if len(used) > 1: print(f"   {t[0]:28s} {'+'.join(used)}")
PY
cd $D
ASI="-t -1 --setParameters r_ZZG=1,r_WZG=1,r_VZG=1"
FIT="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001"   # strategy 2 fails the initial fit of this larger model
echo "===== expected (Asimov), three POIs"
combine -M MultiDimFit ws3.root -m 125 --algo singles -P r_ZZG -P r_WZG -P r_VZG --floatOtherPOIs 1 $FIT $ASI -n .exp3 > mdf3.log 2>&1
grep -E '^ *r_(ZZG|WZG|VZG) :' mdf3.log
for p in r_ZZG r_WZG r_VZG; do
  others=$(echo r_ZZG,r_WZG,r_VZG | tr ',' '\n' | grep -v $p | paste -sd,)
  echo "   $p expected significance: $(combine -M Significance ws3.root -m 125 --redefineSignalPOIs $p --floatParameters $others $ASI 2>&1 | grep '^Significance')"
done
combine -M MultiDimFit ws3.root -m 125 $FIT $ASI --saveFitResult -n .exp3fr > mdffr3.log 2>&1
python3 - multidimfit.exp3fr.root <<'PY'
import sys, ROOT
r = ROOT.TFile.Open(sys.argv[1]).Get("fit_mdf"); P = ["r_ZZG", "r_WZG", "r_VZG"]
for i, a in enumerate(P):
    for b in P[i+1:]: print(f"   corr({a}, {b}) = {r.correlation(a, b):+.4f}")
PY
echo "===== expected (Asimov), common signal strength r_VVG"
combine -M MultiDimFit ws1.root -m 125 --algo singles $FIT -t -1 --setParameters r_VVG=1 -n .exp1 2>&1 | grep -E '^ *r_VVG :'
echo "   r_VVG expected significance: $(combine -M Significance ws1.root -m 125 -t -1 --setParameters r_VVG=1 2>&1 | grep '^Significance')"
