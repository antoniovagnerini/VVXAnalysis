#!/usr/bin/env python3
"""Readable nuisance labels for plotImpacts.py --translate. usage: python3 impact_labels.py impacts.json [...] > labels.json"""
import json, re, sys
FIX = {"CMS_eff_e": "Electron efficiency", "CMS_eff_m": "Muon efficiency", "CMS_eff_g_IDMVA": "Photon ID",
       "CMS_scale_g": "Photon scale", "CMS_res_g": "Photon resolution", "CMS_l1_prefiring": "L1 prefiring",
       "CMS_SMP24014_ZZTo4l-nonpro_norm": "q#bar{q}#rightarrowZZ(#gamma_{NP}) norm.", "CMS_SMP24014_ggTo4l_norm": "gg#rightarrowZZ norm.",
       "lumi_13TeV_correlated": "Lumi. (correlated)", "lumi_13TeV_1718": "Lumi. 2017-18", "alphas": "#alpha_{S}",
       "pdf_qqbar": "PDF q#bar{q}", "QCDscale_VVgamma": "QCD scale VV#gamma", "QCDscale_VV": "QCD scale VV",
       "QCDscale_VVV": "QCD scale VVV", "QCDscale_ttV": "QCD scale t#bar{t}V",
       "CMS_scale_j": "JES (p_{T}^{miss} cut)", "CMS_res_j": "JER (p_{T}^{miss} cut)"}
PROC = {"ggTo2e2mu_Contin_MCFM701": "gg#rightarrow2e2#mu", "ggTo4e_Contin_MCFM701": "gg#rightarrow4e",
        "ggTo4mu_Contin_MCFM701": "gg#rightarrow4#mu", "TTZJets": "t#bar{t}Z", "signal-prompt": "signal",
        "signal-nonpro": "OOA", "ZZTo4l-nonpro": "q#bar{q}#rightarrowZZ", "WZGTo3LNuG": "WZ#gamma", "fake_leptons": "NP l"}
BINS = ["100-200", "200-300", "300-400", "400-500", "500-600", "600-1000"]
out = {}
for fn in sys.argv[1:]:
    for p in json.load(open(fn))["params"]:
        n = p["name"]
        if n in FIX: out[n] = FIX[n]; continue
        m = re.match(r"prop_biny(\w+?)_bin(\d+)(?:_(.+))?$", n)
        if m:
            era, b, proc = m.groups(); era = era.replace("VFP", "")
            lab = BINS[int(b)] if int(b) < len(BINS) else b   # Combine prop_bin indices start at 0
            out[n] = "MC stat. %s %s%s" % (era, lab, " (%s)" % PROC.get(proc, proc) if proc else "")
            continue
        m = re.match(r"CMS_SMP24014_fake_leptons_norm_(\w+)", n)
        if m: out[n] = "Nonprompt l norm. %s" % m.group(1).replace("VFP", ""); continue
        m = re.match(r"CMS_(scale|res)_j_(\w+)$", n)
        if m: out[n] = "%s %s (p_{T}^{miss} cut)" % ("JES" if m.group(1) == "scale" else "JER", m.group(2)); continue
        m = re.match(r"CMS_scale_met_unclustered_energy_(\w+)", n)
        if m: out[n] = "Unclust. energy %s (p_{T}^{miss} cut)" % m.group(1).replace("VFP", ""); continue
        m = re.match(r"(CMS_pileup|lumi)_(\w+)", n)
        if m: out[n] = ("Pileup " if m.group(1) == "CMS_pileup" else "Lumi. ") + m.group(2); continue
print(json.dumps(out, indent=1))
