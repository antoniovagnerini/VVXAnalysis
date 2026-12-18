#!/usr/bin/env python3
"""Copy of a combine_fit/<name> setup in the SMP-24-014 published-model convention: ggTo2e2mu_Contin_MCFM701 x0.5 in
2017/2018 (the published cards used the 2017/2018 UL CSV cross section 0.00158549 pb, i.e. the 4e/4mu value, instead
of 0.00319142 pb). With this, combine_fit/metcut_fit_triboson reproduces the published triboson card
(https://repository.cern/records/n8nc8-gtd64) exactly.
usage (inside combine_fit/incombine.sh): python3 combine_fit/paper_convention.py combine_fit/<name> combine_fit/<name>_paperconv
then: combine_fit/incombine.sh combine_fit/run_fits.sh combine_fit/<name>_paperconv [--impacts]
"""
import ROOT, os, glob, sys
ROOT.gROOT.SetBatch(True); ROOT.TH1.AddDirectory(False)
src, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
os.makedirs(os.path.join(out, "cards"), exist_ok=True)
for c in glob.glob(src + "/cards/*_SR4P_*.txt"):
    e = os.path.basename(c).split("_")[0]
    hd = os.path.join(out, "histogramsForCombine", e); os.makedirs(hd, exist_ok=True)
    fi = ROOT.TFile.Open(os.path.join(src, "histogramsForCombine", e, "SR4P.root"))
    fo = ROOT.TFile(os.path.join(hd, "SR4P.root"), "RECREATE")
    for dk in fi.GetListOfKeys():
        d = dk.ReadObj(); fo.mkdir(d.GetName()).cd()
        for k in d.GetListOfKeys():
            h = k.ReadObj()
            if e in ("2017", "2018") and k.GetName().startswith("ggTo2e2mu"): h.Scale(0.5)
            h.Write(k.GetName())
    fo.Close()
    L = open(c).read().splitlines(); o = []
    procs = next(l for l in L if l.startswith("process") and not l.split()[1].lstrip("-").isdigit()).split()[1:]
    for l in L:
        t = l.split()
        if t and t[0] == "shapes": l = l.replace(t[3], os.path.abspath(os.path.join(hd, "SR4P.root")))
        if t and t[0] == "rate" and e in ("2017", "2018"):
            l = "rate " + " ".join("%.6f" % (float(x) * 0.5) if p == "ggTo2e2mu_Contin_MCFM701" else x for p, x in zip(procs, t[1:]))
        o.append(l)
    open(os.path.join(out, "cards", os.path.basename(c)), "w").write("\n".join(o) + "\n")
