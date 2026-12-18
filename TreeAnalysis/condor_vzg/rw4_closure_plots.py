"""Closure of the 4-region weights (CR2P_1F + merged wp80 SBlo+SBhi, m_ll split, DY grouping C; min dR(l,gamma) > 0.05) in the
wp80 SR and in the band VR (CR2P_90P80F, DY scale 1), from the per-event rwTree with the cut. Same layout as the 6-region plots.
Predictions: no Z-pT weights, published (gen pT(Z)) weights, new weights; signal at mu=1 included.
usage: python3 rw4_closure_plots.py <outdir>   -> vzg_rw4v3_closure.{pdf,png}, vzg_rw4v3_band_closure.{pdf,png}"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import rwt_inputs as R
out = sys.argv[1]; A = R.T + '/results_rwt/analysis/'
W = np.load(A + 'weights6cut_dr005_sbmerge_dyC.npz'); WC = np.load(A + 'weights6cutC_dr005_sbmerge_dyC.npz')
a = R.load(); isd = a['proc'] == 'data'; keep = a['dRlg_min'] > 0.05
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19)
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
w0 = a['w'].astype(float); w1 = w0.copy(); w1[dy | zg] *= a['rw'][dy | zg]
wn = w0.copy(); wn[dy] *= W['wdy'][ix[dy]]; wn[zg] *= W['wzg'][ix[zg]]
wc = wn.copy(); wc[zg] *= WC['m'][bx[zg]]
P = {'no Z-pT weights': w0, 'published weights': w1, 'new weights, 4 regions': wn, '4 regions + Z$\\gamma$ BDT-shape corr.': wc}
G = [slice(0, 6), slice(6, 11), slice(11, 15), slice(15, 20)]
E = np.array(R.EDGES); c = 0.5 * (E[1:] + E[:-1])
def closure(sel, tag, right, ylim, shade):
    d = np.bincount(bx[sel & isd], minlength=20).astype(float); s = np.bincount(bx[sel & sig], wn[sel & sig], 20)
    print(f'\n== {tag}: data {d.sum():.0f}')
    print(f"  {'prediction':42s} {'norm':>6s} | data/pred 0-5  6-10 11-14 15-19 | shape (norm floated) 0-5 6-10 11-14 15-19 | shape chi2/19 | (d-B)/S 18-19")
    pr = {}
    for n, w in P.items():
        p = np.bincount(bx[sel & ~isd], w[sel & ~isd], 20); pr[n] = p; k = d.sum() / p.sum(); sh = p * k
        chi = np.sum((d - sh)**2 / np.maximum(d, 1)); ex = (d[18:].sum() - (p[18:].sum() - s[18:].sum())) / s[18:].sum()
        print(f'  {n:42s} {1/k:6.3f} | ' + ' '.join(f'{d[g].sum()/p[g].sum():5.2f}' for g in G) + ' | ' + ' '.join(f'{d[g].sum()/sh[g].sum():5.2f}' for g in G) + f' | {chi:6.1f} | {ex:5.2f}')
    comp = {k: np.bincount(bx[sel & m], wn[sel & m], 20).sum() for k, m in (('DY', dy), ('ZG', zg), ('TT', a['proc'] == 'TT'))}
    tot = sum(comp.values()); print('  composition (new weights): ' + ', '.join(f'{k} {100*v/tot:.0f}%' for k, v in comp.items()) + f', S/B per group ' + ' '.join(f'{100*s[g].sum()/(pr["new weights, 4 regions"][g].sum()-s[g].sum()):.2f}%' for g in G))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (n, col, off, lab) in (('no Z-pT weights', '#999999', -0.012, 'no Z-$p_T$ weights'), ('published weights', '#e07b00', 0., 'published weights'),
                               ('new weights, 4 regions', '#0052a0', 0.012, r'new weights, 4 regions, $\Delta R(\ell,\gamma)>0.05$')):
        p = pr[n]; ax.errorbar(c + off, d / p, yerr=np.sqrt(d) / p, fmt='o', ms=4, color=col, label=lab)
    ax.axhline(1, color='k', lw=0.8)
    if shade: ax.axvspan(0.67, 1.0, color='0.9', zorder=0)
    ax.set_xlabel('BDT score'); ax.set_ylabel('data / (B+S)' if shade else 'data / prediction'); ax.set_ylim(*ylim); ax.set_xlim(-1, 1)
    ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, va='bottom')
    ax.text(1.0, 1.01, right, transform=ax.transAxes, ha='right', va='bottom')
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(f'{out}/{tag}.pdf'); fig.savefig(f'{out}/{tag}.png', dpi=110); plt.close(fig)
closure(R.REG['SR'](a) & keep, 'vzg_rw4v3_closure', r'138 fb$^{-1}$ (13 TeV), wp80 SR, $\Delta R(\ell,\gamma)>0.05$, pre-fit', (0.7, 1.45), True)
closure(R.REG['VR'](a) & keep, 'vzg_rw4v3_band_closure', r'138 fb$^{-1}$ (13 TeV), wp90$\wedge\neg$wp80, $50<m_{jj}<120$ GeV, $\Delta R>0.05$', (0.6, 1.6), False)
for z, lab in ((a['mll'] >= 80, 'VR on-Z'), (a['mll'] < 80, 'VR off-Z')):
    s = R.REG['VR'](a) & keep & z; d = np.bincount(bx[s & isd], minlength=20).astype(float); p = np.bincount(bx[s & ~isd], wn[s & ~isd], 20); sh = p * d.sum() / p.sum()
    print(f'  {lab}: norm {d.sum()/p.sum():.3f}, shape ' + ' '.join(f'{d[g].sum()/sh[g].sum():.2f}' for g in G))
