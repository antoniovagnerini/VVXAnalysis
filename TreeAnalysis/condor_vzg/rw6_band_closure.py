"""Closure of the 6-region weights in the band validation region (CR2P_90P80F: photon wp90 && !wp80, 50 < m_jj < 120 GeV),
which is not in the 6-region fit and is orthogonal to the SR. DY scale in the band is not fitted: a_B = 1 (as wp80) or
a_B = a_F (as fails wp90); also with the band normalisation floated (shape-only test).
Usage: python3 rw6_band_closure.py <plot basename>"""
import numpy as np, sys, io, contextlib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
H = L.load(); W6 = np.load(OUT + 'weights6_nosig.npz'); W16 = np.load(OUT + 'weights.npz')
def reg(c, zs, p, w='w0'): return sum(merge(H[(c, 'SR', z, w)][p][0]) for z in zs)     # [20 BDT, 40]
G = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]
def table(c, zs, label):
    d = reg(c, zs, 'data').sum(1); tt = reg(c, zs, 'TT').sum(1); sg = reg(c, zs, 'VZG').sum(1)
    DY, ZG = reg(c, zs, 'DY'), reg(c, zs, 'ZG')
    dy6, zg6 = (DY*W6['wdy']).sum(1), (ZG*W6['wzg']).sum(1)
    P = {'no Z-pT weights': DY.sum(1) + ZG.sum(1) + tt + sg,
         'published': reg(c, zs, 'DY', 'w1').sum(1) + reg(c, zs, 'ZG', 'w1').sum(1) + tt + sg,
         '6 reg., a_B = 1': dy6 + zg6 + tt + sg,
         f'6 reg., a_B = a_F = {W6["a"][0]:.2f}': W6['a'][0]*dy6 + zg6 + tt + sg,
         '16 reg. (band in fit, a_B=%.2f)' % W16['a'][0]: W16['a'][0]*(DY*W16['wdy']).sum(1) + (ZG*W16['wzg']).sum(1) + tt + sg}
    print(f'\n== {label}: data {d.sum():.0f}; composition (6 reg., a_B=1): DY {100*dy6.sum()/P["6 reg., a_B = 1"].sum():.0f}%, ZG {100*zg6.sum()/P["6 reg., a_B = 1"].sum():.0f}%, tt {100*tt.sum()/P["6 reg., a_B = 1"].sum():.0f}%, VZG {100*sg.sum()/P["6 reg., a_B = 1"].sum():.2f}%')
    print(f"  {'prediction':32s} {'norm':>6s} |  data/pred  0-5   6-10  11-14 15-19 | shape (norm floated) 0-5 6-10 11-14 15-19 | shape chi2/19")
    for n, p in P.items():
        k = d.sum()/p.sum(); sh = p*k; chi = np.sum((d - sh)**2/np.maximum(d, 1))
        print(f'  {n:32s} {d.sum()/p.sum():6.3f} | ' + ' '.join(f'{d[s].sum()/p[s].sum():5.2f}' for s in G) +
              ' | ' + ' '.join(f'{d[s].sum()/sh[s].sum():5.2f}' for s in G) + f' | {chi:6.1f}')
    return d, P
d, P = table('B', ('on', 'off'), 'band, m_jj 50-120 (CR2P_90P80F), all m_ll')
table('B', ('on',), 'band, m_ll >= 80')
table('B', ('off',), 'band, m_ll < 80')
# reference: wp80 SR pattern (6 reg.)
ds = reg('T', ('on', 'off'), 'data').sum(1); ps = (reg('T', ('on', 'off'), 'DY')*W6['wdy']).sum(1) + (reg('T', ('on', 'off'), 'ZG')*W6['wzg']).sum(1) + reg('T', ('on', 'off'), 'TT').sum(1) + reg('T', ('on', 'off'), 'VZG').sum(1)
print('\nwp80 SR (6 reg., for comparison) data/pred: ' + ' '.join(f'{ds[s].sum()/ps[s].sum():.2f}' for s in G))
print('band per bin, 6 reg. a_B=1, norm floated:', ' '.join(f'{x:.2f}' for x in d/(P['6 reg., a_B = 1']*d.sum()/P['6 reg., a_B = 1'].sum())))
E = np.array(L.BDT); c = 0.5*(E[1:] + E[:-1])
fig, ax = plt.subplots(figsize=(7, 4.2))
for (n, col, off) in (('no Z-pT weights', '#999999', -0.012), ('published', '#e07b00', 0.), ('6 reg., a_B = 1', '#0052a0', 0.012)):
    p = P[n]; lab = {'no Z-pT weights': 'no Z-$p_T$ weights', 'published': 'published weights', '6 reg., a_B = 1': 'new weights, 6 regions'}[n]
    ax.errorbar(c + off, d/p, yerr=np.sqrt(d)/p, fmt='o', ms=4, color=col, label=lab)
ax.axhline(1, color='k', lw=0.8)
ax.set_xlabel('BDT score'); ax.set_ylabel('data / prediction'); ax.set_ylim(0.6, 1.6); ax.set_xlim(-1, 1)
ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, va='bottom')
ax.text(1.0, 1.01, r'138 fb$^{-1}$ (13 TeV), wp90$\wedge\neg$wp80, $50<m_{jj}<120$ GeV', transform=ax.transAxes, ha='right', va='bottom')
ax.legend(loc='upper left', frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1] + '.pdf'); fig.savefig(sys.argv[1] + '.png', dpi=110)
