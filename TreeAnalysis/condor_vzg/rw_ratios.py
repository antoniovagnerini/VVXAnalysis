"""Per-BDT-bin ratio new/published for DY and Zgamma in the wp80 SR (from the RW fills and the fitted weights)."""
import numpy as np
import os; os.environ.setdefault('VZG_RW_SIG', '1')   # round-1 closure/ratios use weights.npz (signal in the CR model)
import rw_load as L
from rw_fit import merge, OUT
W = np.load(OUT + 'weights.npz'); H = L.load()
def sr(p, w): return sum(merge(H[('T', 'SR', z, w)][p][0]) for z in ('on', 'off'))
r = {}
for p, k in (('DY', 'wdy'), ('ZG', 'wzg')):
    r[p] = (sr(p, 'w0')*W[k]).sum(axis=1)/sr(p, 'w1').sum(axis=1)
    print(p, np.round(r[p], 3))
np.savez(OUT + 'ratios.npz', DY=r['DY'], ZG=r['ZG'])
