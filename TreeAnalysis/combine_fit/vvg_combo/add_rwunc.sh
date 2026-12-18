#!/bin/bash
# In container: ./add_rwunc.sh <dir> <base> <new>
# Adds the weight-fit statistical eigen-variations (rwunc_eig.npz: vec[k,0:20] DY, vec[k,20:40] Zgamma, relative shifts)
# as shape nuisances CMS_VZG_rwfit_eig<k> on DYJetsToLL_M50 and ZGToLLG.
cd $1; base=$2; tag=$3
python3 - "$base" "$tag" <<'PY'
import sys, ROOT, shutil, numpy as np
base, tag = sys.argv[1:3]
vec = np.load('rwunc_eig.npz')['vec']
shutil.copy(f'SR2P_{base}.root', f'SR2P_{tag}.root')
f = ROOT.TFile.Open(f'SR2P_{tag}.root', 'UPDATE'); d = f.Get('BDTScore')
for k, v in enumerate(vec):
    for p, s in (('DYJetsToLL_M50', v[:20]), ('ZGToLLG', v[20:])):
        h = d.Get(p)
        for var, sg in (('Up', 1.), ('Down', -1.)):
            o = h.Clone(f'{p}_CMS_VZG_rwfit_eig{k}{var}')
            for b in range(1, 21):
                o.SetBinContent(b, h.GetBinContent(b)*(1 + sg*s[b-1])); o.SetBinError(b, h.GetBinError(b)*(1 + sg*s[b-1]))
            d.cd(); o.Write(o.GetName(), ROOT.TObject.kOverwrite)
f.Close()
rows = [f'CMS_VZG_rwfit_eig{k} shape - - 1 1' for k in range(len(vec))]
L = open(f'card_{base}.txt').read().replace(f'SR2P_{base}.root', f'SR2P_{tag}.root').split('\n')
i = next(n for n, l in enumerate(L) if l.startswith('rate'))
L[i+2:i+2] = rows
L = [('kmax *' if l.startswith('kmax') else l) for l in L]
L.append('rwfit group = ' + ' '.join(f'CMS_VZG_rwfit_eig{k}' for k in range(len(vec))))
open(f'card_{tag}.txt', 'w').write('\n'.join(L) + '\n')
print('added', len(vec), 'eigen nuisances')
PY
