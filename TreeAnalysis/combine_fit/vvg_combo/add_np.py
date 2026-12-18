"""Add non-prompt WZ->2l2q and ZZ->2l2q (wp80 SR, nonPrompt SYS histograms summed over the years) to a VZgamma card.
New processes WZnp, ZZnp: nominal templates only; luminosity as the other MC, 20% cross-section lnN each, MC stat via autoMCStats.
usage (in container): python3 add_np.py <card> <shapes root> <np80 results dir> <out card> <out root>"""
import sys, glob, ROOT
card, shp, res, ocard, oroot = sys.argv[1:6]
ROOT.TH1.AddDirectory(False)
fi = ROOT.TFile.Open(shp)
fo = ROOT.TFile(oroot, "RECREATE"); od = fo.mkdir("BDTScore")
for k in fi.Get("BDTScore").GetListOfKeys():
    od.WriteObject(fi.Get("BDTScore").Get(k.GetName()), k.GetName())
ref = fi.Get("BDTScore/VZG")
yields = {}
for proc, pat in (("WZnp", "WZTo2Q2L*.root"), ("ZZnp", "ZZTo2Q2L*.root")):
    h = ref.Clone(proc); h.Reset()
    files = sorted(glob.glob(f"{res}/*/VZGAnalyzer_SR2P/{pat}"))
    for f in files:
        s = ROOT.TFile.Open(f).Get("SYS_BDTScore_central")
        assert s.GetNbinsX() == h.GetNbinsX(), (f, s.GetNbinsX())
        for i in range(1, h.GetNbinsX() + 1):
            h.SetBinContent(i, h.GetBinContent(i) + s.GetBinContent(i))
            h.SetBinError(i, (h.GetBinError(i) ** 2 + s.GetBinError(i) ** 2) ** 0.5)
    for i in range(1, h.GetNbinsX() + 1):
        if h.GetBinContent(i) <= 0: h.SetBinContent(i, 1e-6); h.SetBinError(i, 0.)
    od.WriteObject(h, proc)
    yields[proc] = (len(files), h.Integral(), sum(h.GetBinContent(i) for i in range(16, 21)), sum(h.GetBinContent(i) for i in range(19, 21)))
fo.Close()
out = []
for l in open(card).read().splitlines():
    t = l.split()
    if l.startswith("jmax"): l = "jmax 5 number of backgrounds"
    elif l.startswith("shapes"): l = l.replace(shp.split("/")[-1], oroot.split("/")[-1])
    elif t[:1] == ["bin"] and len(t) == 5: l += "   BDTScore   BDTScore"
    elif t[:1] == ["process"] and t[1] == "VZG": l += "   WZnp   ZZnp"
    elif t[:1] == ["process"] and t[1] == "0": l += "   4   5"
    elif t[:1] == ["rate"]: l += f"   {yields['WZnp'][1]:.4f}   {yields['ZZnp'][1]:.4f}"
    elif len(t) > 2 and t[1] in ("lnN", "shape"):
        l += (f"   {t[2]}   {t[2]}" if t[0].startswith("lumi_") else "   -   -")
    out.append(l)
i = max(n for n, l in enumerate(out) if len(l.split()) > 2 and l.split()[1] in ("lnN", "shape"))
out[i + 1:i + 1] = ["CMS_xs_WZnp                 lnN   -   -   -   -   1.20   -", "CMS_xs_ZZnp                 lnN   -   -   -   -   -   1.20"]
open(ocard, "w").write("\n".join(out) + "\n")
for p, (n, t, h, top) in yields.items():
    print(f"{p}: {n} files, total {t:.2f}, bins 15-19 {h:.2f}, bins 18-19 {top:.2f}")
