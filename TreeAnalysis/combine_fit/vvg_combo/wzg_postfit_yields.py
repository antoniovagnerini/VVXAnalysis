#!/usr/bin/env python3
"""Post-fit (s+b) yields of the WZgamma datacards per region, summed over 2016-18, to compare with Table 3 of
SMP-22-018 (arXiv:2503.21977). usage (in the combine container, from combine_fit/vvg_combo):
  combine -M FitDiagnostics wzg_run2.root -m 125 --saveNormalizations --skipBOnlyFit --robustFit 1 -n .wzg
  python3 wzg_postfit_yields.py fitDiagnostics.wzg.root
"""
import sys
import ROOT
ROOT.gROOT.SetBatch(True)
f = ROOT.TFile.Open(sys.argv[1])
norm = f.Get("norm_fit_s")
REG = {"SR": "SR", "CR1": "Nonprompt l CR", "CR2": "Nonprompt g CR", "CR3": "ZZ CR"}
PROCS = ["WZG", "VV", "VG", "VVV", "Top", "FakeLep", "FakePho"]
y = {r: {p: 0. for p in PROCS + ["total"]} for r in REG}
for v in norm:
    ch, p = v.GetName().split("/")
    r = ch.split("_")[0]
    if r in REG and p in PROCS:
        y[r][p] += v.getVal()
        y[r]["total"] += v.getVal()
print("%-10s" % "process" + "".join("%16s" % REG[r] for r in REG))
for p in PROCS + ["total"]:
    print("%-10s" % p + "".join("%16.2f" % y[r][p] for r in REG))
fr = f.Get("fit_s")
print("r = %.3f, VV_Norm = %.3f" % (fr.floatParsFinal().find("r").getVal(), fr.floatParsFinal().find("VV_Norm").getVal()))
