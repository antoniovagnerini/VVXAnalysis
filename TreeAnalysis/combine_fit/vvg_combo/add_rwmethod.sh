#!/bin/bash
# In container: ./add_rwmethod.sh <dir> <base> <new>
# Weight-fit method systematic (rwmethod.npz: alt -> [DY ratio[20], ZG ratio[20]] vs the nominal fit) as shape nuisances
# CMS_VZG_rwmethod_<alt> on DYJetsToLL_M50 and ZGToLLG: up = nominal x ratio, down = nominal / ratio.
cd $1; base=$2; tag=$3
python3 - "$base" "$tag" <<'PY'
import sys, ROOT, shutil, numpy as np
base, tag = sys.argv[1:3]
R = np.load('rwmethod.npz')
shutil.copy(f'SR2P_{base}.root', f'SR2P_{tag}.root')
f = ROOT.TFile.Open(f'SR2P_{tag}.root', 'UPDATE'); d = f.Get('BDTScore'); names = []
for alt in R.files:
    n = f'CMS_VZG_rwmethod_{alt}'; names.append(n)
    for p, r in (('DYJetsToLL_M50', R[alt][0]), ('ZGToLLG', R[alt][1])):
        h = d.Get(p)
        for var, fn in (('Up', lambda c, x: c*x), ('Down', lambda c, x: c/x)):
            o = h.Clone(f'{p}_{n}{var}')
            for b in range(1, 21):
                o.SetBinContent(b, fn(h.GetBinContent(b), r[b-1])); o.SetBinError(b, fn(h.GetBinError(b), r[b-1]))
            d.cd(); o.Write(o.GetName(), ROOT.TObject.kOverwrite)
f.Close()
L = open(f'card_{base}.txt').read().replace(f'SR2P_{base}.root', f'SR2P_{tag}.root').split('\n')
i = next(k for k, l in enumerate(L) if l.startswith('rate'))
L[i+2:i+2] = [f'{n} shape - - 1 1' for n in names]
L = [('kmax *' if l.startswith('kmax') else l) for l in L]
L = [(l + ' ' + ' '.join(names) if l.startswith('rwfit group =') else l) for l in L]
open(f'card_{tag}.txt', 'w').write('\n'.join(L).rstrip('\n') + '\n')
print('added', names)
PY
