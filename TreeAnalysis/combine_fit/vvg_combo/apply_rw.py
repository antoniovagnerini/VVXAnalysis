"""apply_rw.py <in allshape.root> <out.root> <ratios.npz> <card in> <card out>
Scales every DY / Zgamma template (nominal and systematic) bin by bin by the new/published ratio and updates the rate line."""
import sys, ROOT, numpy as np
fin, fout, rat, cin, cout = sys.argv[1:6]
R = np.load(rat); PR = {'DYJetsToLL_M50': R['DY'], 'ZGToLLG': R['ZG']}
ROOT.TH1.AddDirectory(False)
fi = ROOT.TFile.Open(fin); d = fi.Get('BDTScore')
fo = ROOT.TFile(fout, 'RECREATE'); od = fo.mkdir('BDTScore')
nom = {}
for k in d.GetListOfKeys():
    h = d.Get(k.GetName()).Clone(); n = k.GetName()
    for p, r in PR.items():
        if n == p or n.startswith(p + '_'):
            for i in range(h.GetNbinsX()):
                h.SetBinContent(i+1, h.GetBinContent(i+1)*r[i]); h.SetBinError(i+1, h.GetBinError(i+1)*r[i])
    if n in ('VZG', 'TTTo2L2Nu', 'ZGToLLG', 'DYJetsToLL_M50'): nom[n] = h.Integral()
    od.WriteObject(h, n)
fo.Close()
lines = open(cin).read().splitlines(); procs = None
for i, l in enumerate(lines):
    if l.startswith('process') and procs is None and not l.split()[1].lstrip('-').isdigit(): procs = l.split()[1:]
    if l.startswith('rate'): lines[i] = 'rate   ' + '  '.join(f'{nom[p]:.4f}' for p in procs)
open(cout, 'w').write('\n'.join(lines) + '\n')
print('rates', {p: round(nom[p], 1) for p in procs})
