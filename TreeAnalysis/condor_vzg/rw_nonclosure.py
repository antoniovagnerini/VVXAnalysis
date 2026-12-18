"""Background non-closure shape from the wp80 on-Z m_jj sidebands (SBlo + SBhi, m_ll >= 80 GeV; not the SR):
r_b = data / prediction per BDT bin with the round-1 weights (weights.npz, the ones in the card), smoothed by a
quadratic in BDT-bin index (weights = Poisson errors), normalised to unit mean over the sideband prediction.
Output: rwfit/nonclosure.npz (raw, err, smooth)."""
import numpy as np, io, contextlib, os
os.environ['VZG_RW_SIG'] = '1'
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
H = L.load(); W = np.load(OUT + 'weights.npz')
d = np.zeros(20); p = np.zeros(20)
for reg in ('SBlo', 'SBhi'):
    k = ('T', reg, 'on', 'w0'); g = lambda q: merge(H[k][q][0])
    d += g('data').sum(1)
    p += (g('DY')*W['wdy'] + g('ZG')*W['wzg']).sum(1) + g('TT').sum(1) + g('VZG').sum(1)
raw = d/p; err = np.sqrt(d)/p
x = np.arange(20.)
c = np.polyfit(x, raw, 2, w=1/err)
sm = np.polyval(c, x)
norm = (sm*p).sum()/p.sum(); sm /= norm; rawn = raw/((raw*p).sum()/p.sum())
chi_raw = np.sum(((raw - np.polyval(c, x))/err)**2)
print('sideband data/pred (normalised):', ' '.join(f'{v:.2f}' for v in rawn))
print('quadratic fit (normalised)     :', ' '.join(f'{v:.2f}' for v in sm), f'   chi2 of fit {chi_raw:.1f}/17')
np.savez(OUT + 'nonclosure.npz', raw=rawn, err=err/((raw*p).sum()/p.sum()), smooth=sm)
