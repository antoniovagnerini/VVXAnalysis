"""SR (wp80, m_jj window, on+off Z) closure: current weights (weights_nosig) vs photon-MVA fit (weights_mva_nosig)."""
import numpy as np, io, contextlib, os
os.environ['VZG_RW_SIG'] = '0'
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
import rw2_load as L2
S = L2.load(); H = L.load()
W1 = np.load(OUT + 'weights_nosig.npz'); WM = np.load(OUT + 'weights_mva_nosig.npz')
SL = list(WM['slices']); SDY = dict(zip(SL, WM['sdy'])); SZG = dict(zip(SL, WM['szg_T']))
def g(k, p): return merge(S[k][p][0]) if k in S else np.zeros((20, 40))
D, P1, PM, SIG, ZGM, DYM = (np.zeros((len(SL), 20)) for _ in range(6))
for i, m in enumerate(SL):
    for z in ('on', 'off'):
        k = ('RWM', m, 'T', 'SR', z, 'w0')
        d, dy, zg, tt, sg = (g(k, p) for p in ('data', 'DY', 'ZG', 'TT', 'VZG'))
        D[i] += d.sum(1); SIG[i] += sg.sum(1)
        P1[i] += (dy*W1['wdy'] + zg*W1['wzg']).sum(1) + tt.sum(1) + sg.sum(1)
        ZGM[i] += (zg*WM['wzg']*SZG[m]).sum(1); DYM[i] += (dy*WM['wdy']*SDY[m]).sum(1)
        PM[i] += (dy*WM['wdy']*SDY[m] + zg*WM['wzg']*SZG[m]).sum(1) + tt.sum(1) + sg.sum(1)
rng = {'0-10': slice(0, 11), '11-14': slice(11, 15), '15-19': slice(15, 20), '18-19': slice(18, 20), 'all': slice(0, 20)}
d, s = D.sum(0), SIG.sum(0)
print('wp80 SR data/(B+S) per BDT range:' + ''.join(f'{k:>8s}' for k in rng) + '   shape chi2/19   (data-B)/S 18-19')
for nm, P in (('current weights', P1), ('+ photon-MVA SFs', PM)):
    p = P.sum(0); sh = p*d.sum()/p.sum(); chi = np.sum((d - sh)**2/np.maximum(d, 1)); x = rng['18-19']
    print(f'  {nm:31s}' + ''.join(f'{d[r].sum()/p[r].sum():8.3f}' for r in rng.values()) + f'   {chi:8.1f}        {(d[x].sum() - (p[x].sum() - s[x].sum()))/s[x].sum():6.2f}')
print('per BDT bin:')
for nm, P in (('current', P1), ('MVA SFs', PM)):
    print(f'  {nm:8s} ' + ' '.join(f'{a/b:.2f}' for a, b in zip(d, P.sum(0))))
print('\nper photon-MVA slice, BDT bins 15-19 (data / pred_current / pred_MVA):')
for i, m in enumerate(SL):
    if D[i].sum() == 0: continue
    x = slice(15, 20)
    print(f'  {m}  data {D[i][x].sum():6.0f}   cur {D[i][x].sum()/P1[i][x].sum():5.2f}   MVA {D[i][x].sum()/PM[i][x].sum():5.2f}   (all BDT: cur {D[i].sum()/P1[i].sum():5.2f}, MVA {D[i].sum()/PM[i].sum():5.2f})')
print(f'\nSR yields: Zgamma {ZGM.sum():.0f} (bins 15-19 {ZGM[:,15:].sum():.0f}), DY {DYM.sum():.0f} (bins 15-19 {DYM[:,15:].sum():.0f})')
np.savez(OUT + 'closure_mva.npz', data=d, p_cur=P1.sum(0), p_mva=PM.sum(0), sig=s, zg_mva=ZGM.sum(0), dy_mva=DYM.sum(0))
