#!/bin/bash
# In container: ./shape_only_theory.sh <dir> <base> <new>
# Zgamma and DY theory templates (QCDscale_Vgamma, QCDscale_V, pdf_qqbar, alphas) normalised to the nominal (shape only);
# CMS_SMP26006_ZXrwgt removed. ttbar theory unchanged.
cd $1; base=$2; tag=$3
python3 - "$base" "$tag" <<'PY'
import sys, ROOT, shutil
base, tag = sys.argv[1:3]
shutil.copy(f'SR2P_{base}.root', f'SR2P_{tag}.root')
f = ROOT.TFile.Open(f'SR2P_{tag}.root', 'UPDATE'); d = f.Get('BDTScore')
n = 0
for p in ('ZGToLLG', 'DYJetsToLL_M50'):
    nom = d.Get(p).Integral()
    for s in ('QCDscale_Vgamma', 'QCDscale_V', 'pdf_qqbar', 'alphas'):
        for v in ('Up', 'Down'):
            h = d.Get(f'{p}_{s}{v}')
            if not h: continue
            h = h.Clone(); h.Scale(nom/h.Integral()); d.cd(); h.Write(h.GetName(), ROOT.TObject.kOverwrite); n += 1
f.Close(); print('normalised', n, 'templates')
PY
sed -e "s/SR2P_$base.root/SR2P_$tag.root/" -e "/^CMS_SMP26006_ZXrwgt /d" -e "/ group = /s/ CMS_SMP26006_ZXrwgt\b//g" -e "s/^kmax .*/kmax */" card_$base.txt > card_$tag.txt
grep -c "ZXrwgt" card_$tag.txt
