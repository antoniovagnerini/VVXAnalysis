#!/usr/bin/env python3
"""Load the VZGAnalyzer featureTree (MC only) from the rwt round into one npz.

Same samples as scripts/hadd_featureTrees.txt: signal = WZGTo2L2jG + ZZGTo2L2jG
(already IN_GENsignalDef-filtered in fillFeatTree), background = DYJetsToLL_M50
(non-prompt photon only, filtered in fillFeatTree) + ZGToLLG + TTTo2L2Nu.
Output: results_rwt/analysis/bdt/features_mc.npz
"""
import glob, os, sys
import numpy as np
import uproot

BASE = "/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt"
OUT = BASE + "/analysis/bdt/features_mc.npz"
# feat2 mode: DY and Zγ from the feat2 round (extra gen flags), signal and tt̄ from rwt
FEAT2 = len(sys.argv) > 1 and sys.argv[1] == "feat2"
B2 = "/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_feat2"
if FEAT2:
    OUT = BASE + "/analysis/bdt/features_mc_feat2.npz"
EXTRA = ["promptPhExists", "phGenPrompt", "phWP", "sameSRph", "evt"]
YEARS = ["2016preVFP", "2016postVFP", "2017", "2018"]
PROCS = {"WZGTo2L2jG": (0, 1), "ZZGTo2L2jG": (1, 1),
         "DYJetsToLL_M50": (2, 0), "ZGToLLG": (3, 0), "TTTo2L2Nu": (4, 0)}
BR = ["weight", "ptJ0", "ptJ1", "ptjj", "ptGamma", "mllPh", "deltaR_J0Gamma", "deltaR_J1Gamma",
      "dPhiZG", "recoVMass", "dRLG", "PhMVAId", "J0Girth", "J1Girth", "HT",
      "J0DeepProb_uds", "J0DeepProb_g", "J1DeepProb_uds", "J1DeepProb_g",
      "J0DeepProb_b", "J1DeepProb_b", "J0DeepProb_c", "J1DeepProb_c",
      "mll", "ptll", "etaG", "phIDpassed", "nbOfGoodJets", "deltaR_L0Gamma", "deltaR_L1Gamma",
      "J0qvgSF", "J1qvgSF", "ZXrw", "ptl1", "ptl2", "etaL0", "etaL1"]

cols = {b: [] for b in BR + (EXTRA if FEAT2 else [])}
cols["proc"], cols["year"], cols["isSig"], cols["fidx"] = [], [], [], []
nfile = 0
for iy, y in enumerate(YEARS):
    for p, (ip, sig) in PROCS.items():
        use2 = FEAT2 and p in ("DYJetsToLL_M50", "ZGToLLG")
        files = sorted(glob.glob(f"{B2 if use2 else BASE}/{y}/VZGAnalyzer_SR2P_features/pieces/{p}*.root"))
        if not files:
            sys.exit(f"no files for {y} {p}")
        for f in files:
            with uproot.open(f) as fh:
                if "featureTree" not in fh:
                    print("no tree", f); continue
                a = fh["featureTree"].arrays(BR + (EXTRA if use2 else []), library="np")
            n = len(a["weight"])
            if FEAT2:
                for b in EXTRA:
                    cols[b].append(a[b].astype(np.float64) if use2 else np.full(n, -1.0))
            for b in BR:
                cols[b].append(a[b].astype(np.float64))
            cols["proc"].append(np.full(n, ip, np.int8))
            cols["year"].append(np.full(n, iy, np.int8))
            cols["isSig"].append(np.full(n, sig, np.int8))
            cols["fidx"].append(np.full(n, nfile, np.int32))
            nfile += 1
out = {k: np.concatenate(v) for k, v in cols.items()}
np.savez_compressed(OUT, **out)
print("saved", OUT, "events", len(out["weight"]))
for ip, name in enumerate(PROCS):
    m = out["proc"] == ip
    print(f"{name:16s} n={m.sum():8d} sumw={out['weight'][m].sum():10.2f}")
