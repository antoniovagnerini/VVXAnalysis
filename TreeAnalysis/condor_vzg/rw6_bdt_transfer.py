"""Pre-fit test of a BDT-shape transfer factor from the band validation region (photon wp90 && !wp80, 50<m_jj<120)
to the wp80 SR, on top of the 6-region weights. r(BDT) = band data / band background prediction, normalisation floated
(band signal subtracted at mu_sub). Variants: 4 BDT groups (step), pol2 in BDT bin index (all bins), pol2 on bins 0-14
held flat above. Tests: SR closure (pre-fit) and BDT shape of the wp80 m_jj sidebands (not used as BDT shapes in the fit)."""
import numpy as np, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
H = L.load(); W = np.load(OUT + 'weights6_nosig.npz'); aF = W['a'][0]
def comp(c, r, zs):
    g = lambda p: sum(merge(H[(c, r, z, 'w0')][p][0]) for z in zs)
    a = aF if c == 'F' else 1.
    return g('data').sum(1), a*(g('DY')*W['wdy']).sum(1) + (g('ZG')*W['wzg']).sum(1) + g('TT').sum(1), g('VZG').sum(1)
x = np.arange(20); G = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]
def ratio(mu_sub):
    d, b, s = comp('B', 'SR', ('on', 'off')); dd = d - mu_sub*s
    k = dd.sum()/b.sum(); r = dd/(b*k); e = np.sqrt(d)/(b*k)
    out = {'none': np.ones(20)}
    st = np.ones(20)
    for g in G: st[g] = dd[g].sum()/(b[g].sum()*k)
    out['4 groups'] = st
    c = np.polyfit(x, r, 2, w=1/e); out['pol2 all'] = np.polyval(c, x)
    c = np.polyfit(x[:15], r[:15], 2, w=1/e[:15]); p = np.polyval(c, x); p[15:] = p[14]; out['pol2 0-14, flat'] = p
    return out
def shape_test(d, b, s, r, label):
    p = b*r; p = p*(b.sum()/p.sum()) + s          # correction changes shape only
    k = d.sum()/p.sum(); sh = p*k
    chi = np.sum((d - sh)**2/np.maximum(d, 1))
    return ' '.join(f'{d[g].sum()/sh[g].sum():5.2f}' for g in G) + f' | chi2 {chi:6.1f}', p
dS, bS, sS = comp('T', 'SR', ('on', 'off'))
for mu in (0., 1., 2.):
    R = ratio(mu)
    print(f'\n=== band signal subtracted at mu = {mu:.0f}')
    for n, r in R.items():
        print(f'  {n:16s} r per group: ' + ' '.join(f'{r[g].mean():.3f}' for g in G) + f'  r(bins 18-19) {r[18:].mean():.3f}')
    print('  SR (wp80, 50<mjj<120) data/pred, norm floated, groups 0-5 6-10 11-14 15-19:')
    for n, r in R.items():
        t, p = shape_test(dS, bS, sS, r, n); x1 = slice(18, 20); x2 = slice(15, 20)
        # B in the top bins (after norm to the uncorrected B total): change in units of S
        bb = bS*r*(bS.sum()/(bS*r).sum())
        print(f'    {n:16s} {t} | B(15-19) change {bb[x2].sum()-bS[x2].sum():+6.1f} ev = {(bb[x2].sum()-bS[x2].sum())/sS[x2].sum():+.2f} S;  (data-B)/S 15-19 {(dS[x2].sum()-bb[x2].sum()*dS.sum()/(bb.sum()+sS.sum()))/sS[x2].sum():+.2f}')
    if mu == 1.:
        for reg in (('T', 'SBlo', ('on', 'off')), ('T', 'SBhi', ('on', 'off')), ('T', 'SBlo', ('on',)), ('T', 'SBhi', ('on',))):
            d, b, s = comp(*reg)
            print(f'  validation {reg[0]}_{reg[1]}_{"+".join(reg[2])} (data {d.sum():.0f}):')
            for n, r in R.items():
                print(f'    {n:16s} ' + shape_test(d, b, s, r, n)[0])
