"""Per-process treatment of shape templates.
usage: python3 treat_templates.py <in.root> <out.root> <card> <degree> <rule> [<rule> ...]
rule = proc:syst:mode   proc = process name or '*'; syst = systematic name, 'jet' (all JES/JER) or '*' (all shape rows of the card)
mode = smooth (symmetrised shift, polynomial fit weighted by nominal MC stat, total-yield effect kept)
     | flat   (normalisation only: Up/Down = nominal x own total Up/Down effect, i.e. lnN-like)
The first matching rule wins; everything else is copied unchanged."""
import sys, ROOT, pickle
import numpy as np
fin, fout, card, deg = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rules = [r.split(':') for r in sys.argv[5:]]
shapes = [l.split()[0] for l in open(card) if len(l.split()) > 1 and l.split()[1] == 'shape']
procs = None
for l in open(card):
    f = l.split()
    if f and f[0] == 'process' and not f[1].lstrip('-').isdigit(): procs = f[1:]; break
ROOT.TH1.AddDirectory(False)
fi = ROOT.TFile.Open(fin); d = fi.Get('BDTScore')
names = [k.GetName() for k in d.GetListOfKeys()]
fo = ROOT.TFile(fout, 'RECREATE'); od = fo.mkdir('BDTScore')
def match(p, s):
    for rp, rs, mode in rules:
        if rp not in ('*', p): continue
        if rs == '*' or rs == s or (rs == 'jet' and (s.startswith('CMS_scale_j_') or s.startswith('CMS_res_j_'))): return mode
    return None
arr = lambda h: np.array([h.GetBinContent(i) for i in range(1, h.GetNbinsX() + 1)])
done, info = set(), {}
for p in procs:
    nom = d.Get(p); n = arr(nom)
    e = np.array([nom.GetBinError(i) for i in range(1, nom.GetNbinsX() + 1)])
    x = np.array([nom.GetBinCenter(i) for i in range(1, nom.GetNbinsX() + 1)]); ok = n > 0
    for s in shapes:
        mode = match(p, s); hu = d.Get(f'{p}_{s}Up')
        if not mode or not hu: continue
        u, dn = arr(hu), arr(d.Get(f'{p}_{s}Down'))
        if mode == 'smooth':
            dsym = np.zeros_like(n); dsym[ok] = (u[ok] - dn[ok]) / (2 * n[ok])
            w = np.zeros_like(n); w[ok] = n[ok] / np.maximum(e[ok], 1e-9)
            ds = np.polyval(np.polyfit(x[ok], dsym[ok], deg, w=w[ok]), x)
            tot = (u.sum() - dn.sum()) / (2 * n.sum()); ds += tot - (n * ds).sum() / n.sum()
            up, do = n * (1 + ds), n * (1 - ds)
        else:   # flat
            up, do = n * u.sum() / n.sum(), n * dn.sum() / n.sum()
        info[(p, s)] = (mode, u.sum() / n.sum() - 1, dn.sum() / n.sum() - 1)
        for tag, v in (('Up', up), ('Down', do)):
            h = nom.Clone(f'{p}_{s}{tag}')
            for i in range(len(n)): h.SetBinContent(i + 1, max(v[i], 1e-6) if n[i] > 0 else 0.)
            od.WriteObject(h, h.GetName()); done.add(h.GetName())
for nm in names:
    if nm not in done: od.WriteObject(d.Get(nm), nm)
fo.Close()
pickle.dump(info, open(fout.replace('.root', '_treatment.pkl'), 'wb'))
from collections import Counter
print('treated', len(info), 'process x systematic pairs:', dict(Counter((p, m) for (p, s), (m, a, b) in info.items())))
