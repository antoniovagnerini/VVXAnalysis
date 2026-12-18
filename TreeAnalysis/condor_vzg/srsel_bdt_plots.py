"""BDT score distributions for BDTs trained on the SR selection (wp80, dR(l,g)>0.05), with/without HT, 30/100 trees,
compared with the deployed BDT and v5 (AN training sample, no HT, 30 trees).
Same rwTree events and v4 4-region weights for all; 20 uniform score bins in [-1, 1].
  sr_mc_shapes : SR, MC only (signal and background, unit area) -- no data
  closure_<reg>: data vs MC in signal-free regions (VR, fit sidebands), no signal drawn
usage: python3 srsel_bdt_plots.py <outdir>"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
A = R.T + '/results_rwt/analysis/'; W4 = np.load(A + 'weights6cut_dr005_sbmerge_dyC.npz'); M = A + 'bdt/models/'
a = R.load('rwt'); a5 = R.load('v5')
assert np.array_equal(a['idx'], a5['idx']) and np.array_equal(a['proc'], a5['proc'])
isd = a['proc'] == 'data'; ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'; keep = a['dRlg_min'] > 0.05
w = a['w'].astype(float).copy(); w[dy] *= W4['wdy'][ix[dy]]; w[zg] *= W4['wzg'][ix[zg]]
MOD = [('deployed', 'deployed (TMVA, AN sample, with $H_T$)', a['bdt'].astype(float)),
       ('v5', 'v5 (AN sample, no $H_T$, 30 trees)', a5['bdt'].astype(float))]
for drop, dl in (('all', 'with $H_T$'), ('HT', 'no $H_T$')):
    for hyp, nt in (('an_opt', 30), ('tmva_opt', 100)):
        MOD.append((f'sr_{drop}_{nt}', f'SR sel., {dl}, {nt} trees', np.load(f'{M}scan_srsel_{drop}_new_{hyp}_100_1.npy').astype(float)))
assert all(len(x) == len(w) for _, _, x in MOD)
E = np.linspace(-1, 1, 21); C = 0.5 * (E[1:] + E[:-1])
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
SR = R.REG['SR'](a) & keep
REG = {'VR_window': ('VR: photon wp90 but not wp80, 50 < m_jj < 120 GeV (not in the fit)', (a['cat'] == 1) & (a['reg'] == 1)),
       'fitCR_wp80_mjj_sidebands': ('fit regions: wp80 photon in the m_jj sidebands (merged)', (a['cat'] == 0) & np.isin(a['reg'], (0, 2))),
       'VR_mjj_sidebands': ('VR photon in the m_jj sidebands (not in the fit)', (a['cat'] == 1) & np.isin(a['reg'], (0, 2)))}
out = sys.argv[1]; os.makedirs(out, exist_ok=True); summ = []
h = lambda x, m, wt=None: np.histogram(np.clip(x[m], -1 + 1e-6, 1 - 1e-6), E, weights=None if wt is None else wt[m])[0].astype(float)


def asimov(s, b):
    b = np.clip(b, 1e-9, None); return np.sqrt(np.sum(2 * ((s + b) * np.log1p(s / b) - s)))


# --- SR MC shapes ----------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(18, 10), gridspec_kw={'hspace': 0.35, 'wspace': 0.22})
for ax, (k, lab, x) in zip(axs.flat, MOD):
    S = h(x, SR & sig, w); B = {p: h(x, SR & (a['proc'] == p), w) for p, _, _ in BKG}; Bt = sum(B.values())
    # stat-only expected Z with 20 equal-signal bins (binning-independent of the score scale)
    o = np.argsort(x[SR & sig]); cs = np.cumsum(w[SR & sig][o]); cs /= cs[-1]
    EQ = np.concatenate([[-2], np.interp(np.linspace(0, 1, 21)[1:-1], cs, x[SR & sig][o]), [2]])
    zs = np.histogram(x[SR & sig], EQ, weights=w[SR & sig])[0]; zb = np.histogram(x[SR & ~isd & ~sig], EQ, weights=w[SR & ~isd & ~sig])[0]
    z = asimov(zs, zb); f_low = Bt[:3].sum() / Bt.sum(); sb_top = S[-5:].sum() / Bt[-5:].sum()
    hep.histplot([B[p] / Bt.sum() for p, _, _ in BKG], E, stack=True, histtype='fill', color=[c for _, _, c in BKG], label=[l for _, l, _ in BKG], ax=ax)
    ax.stairs(S / S.sum(), E, color='#ff0000', lw=2.5, label='VZ$\\gamma$ signal')
    ax.set_yscale('log'); ax.set_ylim(1e-4, 3); ax.set_xlim(-1, 1); ax.set_xlabel('BDT score', fontsize=15); ax.set_ylabel('fraction / 0.1', fontsize=15)
    ax.tick_params(labelsize=12)
    ax.set_title(f'{lab}\nbkg < -0.7: {100 * f_low:.0f}%,  S/B score>0.5: {100 * sb_top:.1f}%,  Z$_{{exp}}$(stat) {z:.2f}', fontsize=13)
    summ.append(('SR_MC', k, f_low, sb_top, z))
axs[0, 0].legend(fontsize=11, loc='upper center', ncol=2)
hep.cms.label('Internal', data=False, rlabel='', ax=axs[0, 0], fontsize=14, loc=2)
fig.suptitle('SR selection (wp80, $\\Delta R(\\ell,\\gamma)>0.05$, 50 < m$_{jj}$ < 120 GeV), MC only, unit area', fontsize=16, y=0.99)
fig.savefig(f'{out}/sr_mc_shapes.pdf', bbox_inches='tight'); fig.savefig(f'{out}/sr_mc_shapes.png', dpi=80, bbox_inches='tight'); plt.close(fig)

# --- closure in signal-free regions -----------------------------------------
for rn, (title, rsel) in REG.items():
    s = rsel & keep
    fig = plt.figure(figsize=(18, 13.5)); GO = fig.add_gridspec(2, 1, hspace=0.32)
    GS = [GO[i].subgridspec(2, 3, height_ratios=[3, 1], hspace=0.06, wspace=0.22) for i in (0, 1)]
    for j, (k, lab, x) in enumerate(MOD):
        g = GS[j // 3]; ax = fig.add_subplot(g[0, j % 3]); rx = fig.add_subplot(g[1, j % 3], sharex=ax)
        H = {p: h(x, s & (a['proc'] == p), w) for p, _, _ in BKG}; V = sum(h(x, s & (a['proc'] == p), w ** 2) for p, _, _ in BKG)
        tot = sum(H.values()); d = h(x, s & isd)
        hep.histplot([H[p] for p, _, _ in BKG], E, stack=True, histtype='fill', color=[c for _, _, c in BKG], label=[l for _, l, _ in BKG], ax=ax)
        ax.errorbar(C, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
        nrm = d.sum() / tot.sum(); ok = (d + V) > 0
        chs = np.sum((d - nrm * tot)[ok] ** 2 / (d + nrm ** 2 * V)[ok]); top = d[-5:].sum() / tot[-5:].sum()
        r = np.divide(d, tot, out=np.ones_like(d), where=tot > 0); rel = np.divide(np.sqrt(V), tot, out=np.zeros_like(d), where=tot > 0)
        rx.errorbar(C, r, yerr=np.divide(np.sqrt(d), tot, out=np.zeros_like(d), where=tot > 0), fmt='ko', ms=3)
        rx.stairs(1 + rel, E, baseline=1 - rel, fill=True, color='0.8'); rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5)
        ax.set_yscale('log'); ax.set_ylim(max(0.5, 1e-3 * max(d.max(), tot.max())), 80 * max(d.max(), tot.max())); ax.set_xlim(-1, 1)
        ax.set_title(f'{lab}\ndata/MC {nrm:.2f}, shape $\\chi^2$ {chs:.0f}/{int(ok.sum())}, score>0.5 data/MC {top:.2f}', fontsize=12)
        plt.setp(ax.get_xticklabels(), visible=False); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
        ax.set_ylabel('events / 0.1', fontsize=13); rx.set_ylabel('data/MC', fontsize=12)
        rx.set_xlabel('BDT score', fontsize=14)
        if j == 0: ax.legend(fontsize=10, ncol=2, loc='upper right'); hep.cms.label('Internal', data=True, rlabel='', ax=ax, fontsize=13, loc=2)
        summ.append((rn, k, nrm, chs, top))
    fig.suptitle(title + ' -- v4 weights, no signal drawn, 138 fb$^{-1}$ (13 TeV)', fontsize=16, y=0.94)
    fig.savefig(f'{out}/closure_{rn}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/closure_{rn}.png', dpi=80, bbox_inches='tight'); plt.close(fig)

with open(f'{out}/summary.txt', 'w') as f:
    f.write('SR MC: model, bkg frac score<-0.7, S/B score>0.5, Z_exp stat-only (20 equal-signal bins)\n')
    for r in summ:
        if r[0] == 'SR_MC': f.write('  %-14s %6.3f %7.4f %6.2f\n' % r[1:])
    f.write('closure (signal-free): region, model, data/MC, shape chi2 (20 bins), data/MC score>0.5\n')
    for r in summ:
        if r[0] != 'SR_MC': f.write('  %-26s %-14s %6.3f %7.1f %6.3f\n' % r)
print(open(f'{out}/summary.txt').read())
