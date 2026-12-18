"""Weight-fit method systematic: per-BDT-bin relative change of the DY and Zgamma SR templates between the nominal
weight fit and two alternatives (same convention, no signal in the model): t-tbar normalisation free (fitted 1.24)
and without the fails-wp90 off-Z regions (t-tbar-dominated). Output rwfit/rwmethod.npz: ratios[alt] = (DY[20], ZG[20])."""
import numpy as np, io, contextlib, os
os.environ['VZG_RW_SIG'] = '0'
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
H = L.load()
X = {p: sum(merge(H[('T', 'SR', z, 'w0')][p][0]) for z in ('on', 'off')) for p in ('DY', 'ZG')}
N = np.load(OUT + 'weights_nosig.npz')
out = {}
for alt in ('ttfree', 'noFoff'):
    A = np.load(OUT + f'weights_nosig_{alt}.npz')
    rd = (X['DY'] @ A['wdy'])/(X['DY'] @ N['wdy']); rz = (X['ZG'] @ A['wzg'])/(X['ZG'] @ N['wzg'])
    out[alt] = np.stack([rd, rz])
    yd, yz = X['DY'] @ N['wdy'], X['ZG'] @ N['wzg']
    print(f'{alt:7s} DY  per bin [%]:', ' '.join(f'{100*(x-1):+5.1f}' for x in rd), f'| total {100*((yd*rd).sum()/yd.sum()-1):+.2f}%  bins15-19 {100*((yd*rd)[15:].sum()/yd[15:].sum()-1):+.2f}%')
    print(f'{alt:7s} ZG  per bin [%]:', ' '.join(f'{100*(x-1):+5.1f}' for x in rz), f'| total {100*((yz*rz).sum()/yz.sum()-1):+.2f}%  bins15-19 {100*((yz*rz)[15:].sum()/yz[15:].sum()-1):+.2f}%')
np.savez(OUT + 'rwmethod.npz', **out)
