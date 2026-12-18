"""Closure of the fitted DY/Zgamma weights in the wp80 SR (T_SR, not used in the fit): data vs prediction per BDT bin,
for MC without Z-pT weights (w0), with the published weights (w1), and with the new weights."""
import numpy as np
import os; os.environ.setdefault('VZG_RW_SIG', '1')   # round-1 closure/ratios use weights.npz (signal in the CR model)
import rw_load as L
from rw_fit import merge, OUT
W = np.load(OUT + 'weights.npz')
H = L.load()
def sr(p, w):
    return sum(merge(H[('T', 'SR', z, w)][p][0]) for z in ('on', 'off'))    # [20 BDT, 40]
data = sr('data', 'w0').sum(axis=1)
other = (sr('TT', 'w0') + sr('VZG', 'w0')).sum(axis=1)
preds = {
  'no Z-pT wts': (sr('DY', 'w0') + sr('ZG', 'w0')).sum(axis=1) + other,
  'published':   (sr('DY', 'w1') + sr('ZG', 'w1')).sum(axis=1) + other,
  'new (fit)':   (sr('DY', 'w0')*W['wdy'] + sr('ZG', 'w0')*W['wzg']).sum(axis=1) + other,
}
comp = {'DY': {}, 'ZG': {}}
comp['DY']['published'] = sr('DY', 'w1').sum(axis=1); comp['ZG']['published'] = sr('ZG', 'w1').sum(axis=1)
comp['DY']['new (fit)'] = (sr('DY', 'w0')*W['wdy']).sum(axis=1); comp['ZG']['new (fit)'] = (sr('ZG', 'w0')*W['wzg']).sum(axis=1)
sig = sr('VZG', 'w0').sum(axis=1)
rng = {'bins 0-10': slice(0, 11), 'bins 11-14': slice(11, 15), 'bins 15-19': slice(15, 20), 'bins 18-19': slice(18, 20), 'all': slice(0, 20)}
print('data / (B+S), wp80 SR:')
print(f"{'':14s}" + ''.join(f'{k:>12s}' for k in rng) + '   shape chi2/19   (data-B)/S bins 18-19')
for n, p in preds.items():
    sh = p*data.sum()/p.sum(); chi = np.sum((data - sh)**2/np.maximum(data, 1))
    x = rng['bins 18-19']
    print(f'{n:14s}' + ''.join(f'{data[s].sum()/p[s].sum():12.3f}' for s in rng.values()) + f'   {chi:8.1f}        {(data[x].sum()-(p[x].sum()-sig[x].sum()))/sig[x].sum():6.2f}')
print('\nper BDT bin data/(B+S):')
for n, p in preds.items(): print(f'{n:14s}', ' '.join(f'{a/b:.2f}' for a, b in zip(data, p)))
print('\nSR yields (all / bins 15-19):')
for proc in ('DY', 'ZG'):
    for n, v in comp[proc].items(): print(f'  {proc} {n:12s} {v.sum():9.1f} / {v[15:].sum():8.1f}')
