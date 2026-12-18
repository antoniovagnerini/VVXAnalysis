"""make_split_jobs.py <TreeAnalysis dir> <jobs.txt> <out.txt> [GB per piece, default 2.5]
Turns 'year sample lumi xsec' lines into 'year sample lumi xsec piece npieces' lines,
with npieces = ceil(input size / GB per piece)."""
import sys, os, math
ta, jin, jout = sys.argv[1:4]; gb = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
out = []
for line in open(jin):
    f = line.split()
    if len(f) < 4: continue
    y, s = f[0], f[1]
    size = os.stat(os.path.join(ta, 'samples', y, s + '.root')).st_size / 1e9
    n = max(1, math.ceil(size / gb))
    out += [' '.join(f[:4] + [str(i), str(n)]) for i in range(n)]
    if n > 1: print(f'{y} {s}: {size:.1f} GB -> {n} pieces')
open(jout, 'w').write('\n'.join(out) + '\n')
print(len(out), 'jobs written to', jout)
