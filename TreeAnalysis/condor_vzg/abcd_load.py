"""Load ABCD study histograms (results_abcd) summed over Run 2, card-consistent MC components."""
import uproot, glob, os, re, numpy as np, pickle, sys
base = sys.argv[1] if len(sys.argv) > 1 else 'results_abcd'
def proc(fn):
    n = os.path.basename(fn)
    if n.startswith('DY'): return 'DY'
    if n.startswith('ZGToLLG'): return 'ZG'
    if n.startswith('TT'): return 'TT'
    if n.startswith(('WZG', 'ZZG', 'ZH')): return 'SIG'
    return 'data'
out = {}   # key (var, cat, det, proc, truth) -> [values, variances, xedges, yedges]
for fn in sorted(glob.glob(f'{base}/*/VZGAnalyzer_SR2P/*.root')):
    p = proc(fn)
    f = uproot.open(fn)
    for k in f.keys(cycle=False):
        if not k.startswith('ABCD_'): continue
        _, var, cat, det, lab = k.split('_')
        if p == 'DY' and lab.endswith('EP'): continue      # card: DY = events w/o prompt photon
        if p == 'ZG' and lab.endswith('EN'): continue      # card: ZG = events with prompt photon
        truth = 'data' if lab == 'data' else ('prompt' if lab.startswith('gm') else 'fake')
        h = f[k]
        key = (var, cat, det, p, truth)
        v, e = h.values(), h.variances()
        if key in out: out[key][0] += v; out[key][1] += e
        else: out[key] = [v.copy(), e.copy(), h.axis(0).edges(), h.axis(1).edges()]
pickle.dump(out, open(f'{base}/abcd_merged.pkl', 'wb'))
print(len(out), 'merged keys')
