"""Load the round-2 split fills (wt_rw, tag rw2): RWD_d<i>_* (min dR(lepton,photon) bins <0.4, 0.4-0.8, 0.8-1.5, >=1.5)
and RWM_<b|e><i>_* (photon MVA bins, edges -0.6,-0.26,-0.02,0.14,0.42,0.6,0.75,0.9; b = barrel, e = endcap).
S[(typ, slice, cat, reg, zc, wt)][proc] = (values[20 BDT, 44 idx], variances)."""
import uproot, numpy as np
from rw_load import PROCS
BASE2 = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rw2/Run2/VZGAnalyzer_SR2P/'
DR = ['<0.4', '0.4-0.8', '0.8-1.5', '>=1.5']
MVAE = [-1, -0.6, -0.26, -0.02, 0.14, 0.42, 0.6, 0.75, 0.9, 1.0]
def load():
    S = {}
    for p, fn in PROCS.items():
        f = uproot.open(BASE2 + fn + '.root')
        for k in f.keys(cycle=False):
            if not (k.startswith('RWD_') or k.startswith('RWM_')): continue
            typ, sl, cat, reg, zc, wt = k.split('_')
            h = f[k]
            S.setdefault((typ, sl, cat, reg, zc, wt), {})[p] = (h.values(), h.variances())
    for key in S:
        for p in PROCS:
            if p not in S[key]: S[key][p] = (np.zeros((20, 44)), np.zeros((20, 44)))
    return S
