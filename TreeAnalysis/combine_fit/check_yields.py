import ROOT, os, sys
d = sys.argv[1]; Y = ["2016preVFP","2016postVFP","2017","2018"]
G = {"signal":[("signal","-prompt",1)], "ZZG_OOA":[("signal","-nonpro",1)], "qqZZ":[("ZZTo4l","-nonpro",1.325/1.256)],
     "ggZZ":[(s,"",1.7) for s in ("ggTo2e2mu_Contin_MCFM701","ggTo4e_Contin_MCFM701","ggTo4mu_Contin_MCFM701")],
     "fakelep":[("fake_leptons","",1)], "rare":[(s,"",1) for s in ("TTZZ","TTWW","TTZJets","TZq","TTWJetsToLNu","WWZ","WZZ","ZZZ","WZGTo3LNuG")],
     "data":[("data","",1)]}
tot = {}
for g, items in G.items():
    v = 0
    for y in Y:
        for s, sfx, k in items:
            p = os.path.join(d, y, "VVGammaAnalyzer_SR4P", s + ".root")
            if not os.path.exists(p): continue
            f = ROOT.TFile.Open(p); h = f.Get("SYS-triboson_mZZGwp80%s_central" % sfx)
            if h: v += k * h.Integral(0, h.GetNbinsX() + 1)
            f.Close()
    tot[g] = v
print("  ".join("%s %.3f" % kv for kv in tot.items()))
