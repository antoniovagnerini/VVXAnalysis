"""Merge fake-factor study histograms (FF_*, CB_*, FF2_*) over Run 2.
Output pickle: key (histname_without_label, proc, label) -> [values, variances, xedges, yedges]
proc in data, DY, ZG, TT, SIG; label in data, gmEP, gmEN, nmEP, nmEN."""
import uproot, glob, os, pickle, sys
base = sys.argv[1]
prefixes = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('FF_', 'CB_')
def proc(fn):
    n = os.path.basename(fn)
    if n.startswith('DY'): return 'DY'
    if n.startswith('ZGToLLG'): return 'ZG'
    if n.startswith('TT'): return 'TT'
    if n.startswith(('WZG', 'ZZG', 'ZH')): return 'SIG'
    return 'data'
LABS = ('data', 'gmEP', 'gmEN', 'nmEP', 'nmEN')
out = {}
files = sorted(glob.glob(f'{base}/*/VZGAnalyzer_SR2P/*.root'))
for fn in files:
    p = proc(fn)
    f = uproot.open(fn)
    for k in f.keys(cycle=False):
        if not k.startswith(prefixes): continue
        parts = k.split('_')
        lab = next(x for x in parts if x in LABS)
        i = parts.index(lab)
        name = '_'.join(parts[:i] + parts[i+1:])
        h = f[k]
        key = (name, p, lab)
        v, e = h.values(), h.variances()
        if key in out: out[key][0] += v; out[key][1] += e
        else: out[key] = [v.copy(), e.copy(), h.axis(0).edges(), h.axis(1).edges()]
pickle.dump(out, open(f'{base}/ff_merged.pkl', 'wb'))
print(len(files), 'files,', len(out), 'merged keys')
