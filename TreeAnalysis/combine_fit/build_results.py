#!/usr/bin/env python3
"""Assemble a VVGammaAnalyzer results directory for the Combine chain (prepareHistoCombine / produceDataCard_VVGamma)
from the condor outputs of the MET study, with the same inputs and cross sections as condor_metdump/zzg_common.py.

For each era, <out>/<era>/VVGammaAnalyzer_SR4P/ gets:
  - one file per MC sample (parts merged), every histogram scaled by xs_ref/xs_used (zzg_common.xs_scale)
  - signal.root       = ZZGTo4LG + ZHtoZZG
  - data.root         = sum of the data streams
  - fake_leptons.root = data in CR3P1F + CR2P2F (fake-rate weighted), as scripts/hadd_result_data.sh
Input layouts:
  metdump (default): as logdir/metdump_main - MC 2016preVFP/2016postVFP/2018 from results_metdump_mc, 2017 from
           results_metdump_mcjec, ZHtoZZG from results_metdump_mcjec in all eras; data from results_metdump; nonprompt
           leptons from results_metdump_fakelep
  metcut:  condor_metdump/run_metcut.sh outputs - results_metcut/{mc,data,fakelep}/<era>/, logs in logdir/metcut/mc/<era>/

usage (from TreeAnalysis/, inside combine_fit/incombine.sh): python3 combine_fit/build_results.py <outdir> [metdump|metcut]
"""
import os
import re
import sys
from collections import defaultdict

import ROOT

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "condor_metdump"))
from zzg_common import xs_scale  # noqa: E402

ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

YEARS = ["2016preVFP", "2016postVFP", "2017", "2018"]
AN = "VVGammaAnalyzer"
LAYOUTS = {
    "metdump": dict(mc={"2016preVFP": "results_metdump_mc", "2016postVFP": "results_metdump_mc",
                        "2017": "results_metdump_mcjec", "2018": "results_metdump_mc"},
                    zh="results_metdump_mcjec", data="results_metdump", fakelep="results_metdump_fakelep",
                    log="logdir/metdump_main"),
    "metcut": dict(mc={y: "results_metcut/mc" for y in YEARS}, zh="results_metcut/mc", data="results_metcut/data",
                   fakelep="results_metcut/fakelep", log="logdir/metcut/mc"),
}
DATA_RE = re.compile(r"^((Single|Double)(Ele|Mu|EG)|EGamma|Mu(on)?EG|SingleMuon)")
# samples needed by the SR4P strategies (samplesByRegion SR4P lepCR/phoCR/fullMC) + WZ/DY/ZG for fullMC
MC_SAMPLES = ["ZZGTo4LG", "ZZTo4l", "ggTo2e2mu_Contin_MCFM701", "ggTo4e_Contin_MCFM701", "ggTo4mu_Contin_MCFM701",
              "TTZZ", "TTWW", "TTZJets", "TZq", "TTWJetsToLNu", "WWW", "WWZ", "WZZ", "ZZZ", "WZGTo3LNuG",
              "WZTo3LNu", "DYJetsToLL_M50", "ZGToLLG"]


def merge(out_path, inputs):
    """inputs: list of (path, scale). Sums all TH1 objects (by key name) and writes them to out_path."""
    acc, order = {}, []
    for path, scale in inputs:
        f = ROOT.TFile.Open(path)
        for key in f.GetListOfKeys():
            name = key.GetName()
            if not ROOT.TClass(key.GetClassName()).InheritsFrom("TH1"):
                continue
            h = key.ReadObj()
            if scale != 1.0:
                h.Scale(scale)
            if name in acc:
                acc[name].Add(h)
            else:
                acc[name] = h
                order.append(name)
        f.Close()
    fo = ROOT.TFile(out_path, "RECREATE")
    for name in order:
        acc[name].Write(name)
    fo.Close()
    return len(order)


def parts(directory, sample):
    """ROOT files of a sample in a directory: <sample>.root or <sample>_partNofM.root"""
    if not os.path.isdir(directory):
        return []
    rx = re.compile(r"^%s(_part\d+(of\d+)?)?\.root$" % re.escape(sample))
    return sorted(f for f in os.listdir(directory) if rx.match(f))


def main(outdir, layout="metdump"):
    L = LAYOUTS[layout]
    summary = defaultdict(dict)
    for y in YEARS:
        od = os.path.join(outdir, y, AN + "_SR4P")
        os.makedirs(od, exist_ok=True)
        mcd = os.path.join(L["mc"][y], y, AN + "_SR4P")
        jecd = os.path.join(L["zh"], y, AN + "_SR4P")

        def inputs_for(sample, directory):
            res = []
            for fn in parts(directory, sample):
                s = fn[:-5]
                log = os.path.join(L["log"], y, s + ".log")
                if not os.path.exists(log):
                    raise RuntimeError("no log for %s %s (%s)" % (y, s, log))
                res.append((os.path.join(directory, fn), xs_scale(y, s, log, False)))
            return res

        for sample in MC_SAMPLES:
            inp = inputs_for(sample, mcd)
            if not inp:
                print("  %-11s %-26s no file (0 events selected)" % (y, sample))
                continue
            merge(os.path.join(od, sample + ".root"), inp)
            summary[y][sample] = ["%.4g" % s for _, s in inp]
        zh = inputs_for("ZHtoZZG", jecd)
        merge(os.path.join(od, "ZHtoZZG.root"), zh)
        merge(os.path.join(od, "signal.root"), inputs_for("ZZGTo4LG", mcd) + zh)
        summary[y]["ZHtoZZG"] = ["%.4g" % s for _, s in zh]

        dd = os.path.join(L["data"], y, AN + "_SR4P")
        data = [(os.path.join(dd, f), 1.0) for f in sorted(os.listdir(dd)) if DATA_RE.match(f) and f.endswith(".root")]
        merge(os.path.join(od, "data.root"), data)
        fl = []
        for r in ("CR3P1F", "CR2P2F"):
            fd = os.path.join(L["fakelep"], y, AN + "_" + r)
            fl += [(os.path.join(fd, f), 1.0) for f in sorted(os.listdir(fd)) if DATA_RE.match(f) and f.endswith(".root")]
        merge(os.path.join(od, "fake_leptons.root"), fl)
        print("%-11s data streams %d, fake-lepton streams %d" % (y, len(data), len(fl)))

    print("\nCross-section scale factors applied (xs_ref / xs_used, per input file):")
    for y in YEARS:
        for s, v in summary[y].items():
            if any(x != "1" for x in v):
                print("  %-11s %-26s %s" % (y, s, " ".join(v)))


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
