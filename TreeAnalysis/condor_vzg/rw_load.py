"""Load the RW_* fills of the reweighting round (wt_rw, tag rw) into numpy arrays.
H[(cat, reg, zc, wtype)][proc] = (values[20 BDT bins, 44 idx], variances); idx = iZpT*4 + iNJ."""
import uproot, numpy as np
import os
# VZG_RW_BASE: merged Run2 dir with the RW_ fills (v5: wt_v5/TreeAnalysis/results_v5/Run2/VZGAnalyzer_SR2P/)
BASE = os.environ.get('VZG_RW_BASE', '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rw/Run2/VZGAnalyzer_SR2P/')
PROCS = {'data': 'data_obs', 'DY': 'DYJetsToLL_M50', 'ZG': 'ZGToLLG', 'TT': 'TTTo2L2Nu', 'VZG': 'VZG'}
ZE = [0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 650]
NJ = ['2', '3', '4', '>=5']
BDT = [-1.00, -0.85, -0.70, -0.56, -0.43, -0.31, -0.19, -0.07, 0.04, 0.14, 0.24, 0.33, 0.42, 0.51, 0.59, 0.67, 0.74, 0.81, 0.88, 0.94, 1.00]
def load():
    H = {}
    for p, fn in PROCS.items():
        f = uproot.open(BASE + fn + '.root')
        for k in f.keys(cycle=False):
            if not k.startswith('RW_'): continue
            _, cat, reg, zc, wt = k.split('_')
            h = f[k]
            H.setdefault((cat, reg, zc, wt), {})[p] = (h.values(), h.variances())
    for key in H:
        for p in PROCS:
            if p not in H[key]: H[key][p] = (np.zeros((20, 44)), np.zeros((20, 44)))
    return H
