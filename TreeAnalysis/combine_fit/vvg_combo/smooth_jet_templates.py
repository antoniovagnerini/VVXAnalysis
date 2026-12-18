"""Smooth JES/JER shape templates: symmetrise d_b = (up_b - down_b) / (2 nom_b), fit a polynomial in the bin centre
(weighted by the nominal relative MC stat error), then rescale so the total-yield effect equals the symmetrised one.
usage: python3 smooth_jet_templates.py <in.root> <out.root> [degree=2] [extra,systematics,to,smooth]"""
import sys, ROOT
import numpy as np
fin, fout = sys.argv[1], sys.argv[2]
deg = int(sys.argv[3]) if len(sys.argv) > 3 else 2
extra = sys.argv[4].split(",") if len(sys.argv) > 4 else []
ROOT.TH1.AddDirectory(False)
fi = ROOT.TFile.Open(fin)
d = fi.Get("BDTScore")
names = [k.GetName() for k in d.GetListOfKeys()]
procs = [n for n in names if "_" not in n.replace("DYJetsToLL_M50", "DY").replace("TTTo2L2Nu", "TT").replace("data_obs", "data")
         and n != "data_obs"]
fo = ROOT.TFile(fout, "RECREATE")
od = fo.mkdir("BDTScore")
jet = sorted({n[len(p) + 1:-2] for n in names for p in procs if n.startswith(p + "_CMS_") and n.endswith("Up")
              and (n[len(p) + 1:].startswith("CMS_scale_j_") or n[len(p) + 1:].startswith("CMS_res_j_") or n[len(p) + 1:-2] in extra)})
print("procs", procs, " jet systematics", len(jet))
smoothed = {}
for p in procs:
    nom = d.Get(p)
    n = np.array([nom.GetBinContent(i) for i in range(1, nom.GetNbinsX() + 1)])
    e = np.array([nom.GetBinError(i) for i in range(1, nom.GetNbinsX() + 1)])
    x = np.array([nom.GetBinCenter(i) for i in range(1, nom.GetNbinsX() + 1)])
    ok = n > 0
    for s in jet:
        hu, hd = d.Get(f"{p}_{s}Up"), d.Get(f"{p}_{s}Down")
        if not hu:
            continue
        u = np.array([hu.GetBinContent(i) for i in range(1, len(n) + 1)])
        dn = np.array([hd.GetBinContent(i) for i in range(1, len(n) + 1)])
        dsym = np.zeros_like(n)
        dsym[ok] = (u[ok] - dn[ok]) / (2 * n[ok])
        w = np.zeros_like(n)
        w[ok] = n[ok] / np.maximum(e[ok], 1e-9)          # 1/sigma_rel
        c = np.polyfit(x[ok], dsym[ok], deg, w=w[ok])
        ds = np.polyval(c, x)
        tot = (u.sum() - dn.sum()) / (2 * n.sum())            # symmetrised total-yield effect
        ds += tot - (n * ds).sum() / n.sum()
        smoothed[(p, s)] = (dsym, ds)
        for tag, sign in (("Up", 1), ("Down", -1)):
            h = nom.Clone(f"{p}_{s}{tag}")
            for i in range(len(n)):
                h.SetBinContent(i + 1, max(n[i] * (1 + sign * ds[i]), 1e-6 if n[i] > 0 else 0.))
            od.WriteObject(h, h.GetName())
for nm in names:      # copy everything else unchanged
    if any(nm == f"{p}_{s}{t}" for (p, s) in smoothed for t in ("Up", "Down")):
        continue
    od.WriteObject(d.Get(nm), nm)
fo.Close()
import pickle
pickle.dump(smoothed, open(fout.replace(".root", "_smoothing.pkl"), "wb"))
print("wrote", fout)
