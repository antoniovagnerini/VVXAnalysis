"""pT(Z), number of jets and H_T = pT(lljjg) per region for three DY/Zgamma weight versions, from the per-event tree (round rwt).
Baseline everywhere: min dR(l,gamma) > 0.05; photon wp80 (VR regions: wp90-not-wp80 photon, by definition).
Versions: AN-like (wp90 photon, no dR cut, no DY/Zgamma weights; in VR regions the photon stays wp90-not-wp80), none (no DY/Zgamma weights), published (AN weights), 4-region (v4: dR>0.05, SB merged, DY grouping C).
Control/validation regions: data vs stacked MC, no signal. SR: blinded, MC only (total MC per version + VZgamma).
usage: python3 rwvers_plots.py <outdir>"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
A = R.T + '/results_rwt/analysis/'; W4 = np.load(A + 'weights6cut_dr005_sbmerge_dyC.npz')
a = R.load(); isd = a['proc'] == 'data'; ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'; keep = a['dRlg_min'] > 0.05
w0 = a['w'].astype(float)
w1 = w0.copy(); w1[dy | zg] *= a['rw'][dy | zg]
w4 = w0.copy(); w4[dy] *= W4['wdy'][ix[dy]]; w4[zg] *= W4['wzg'][ix[zg]]
VER = [('an', 'AN-like: wp90, no $\\Delta R(\\ell,\\gamma)$ cut, no weights', w0, 'tab:purple'),
       ('none', 'no DY/Z$\\gamma$ weights', w0, 'tab:gray'), ('pub', 'published (AN) weights', w1, 'tab:red'),
       ('4reg', '4-region weights (v4)', w4, 'k')]
VARS = {
 'ptZ': (r'$p_{\rm T}^{\rm Z}$ [GeV]', a['ptZ'].astype(float), [0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 650], True),
 'nJets': ('number of jets', np.minimum(a['nJ'], 8).astype(float), [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5], True),
 'HT': (r'$H_{\rm T}$ = $p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', a['in'][:, 12].astype(float), [0, 20, 40, 60, 80, 100, 130, 160, 200, 300, 500], True)}
fsrt = (a['mll'] > 85) & (a['mllg'] < 100)
wp80, vrph, win, sb = a['cat'] == 0, a['cat'] == 1, a['reg'] == 1, np.isin(a['reg'], (0, 2))
wp90 = wp80 | vrph
REGIONS = {
 '1_CRZON_FSRT': ('CRZON_FSRT: wp80, m_ll > 85 and m_llg < 100, 50 < m_jj < 120 GeV', win & fsrt, 'wp80', False),
 '2_Zgamma_CRZOFF_like_wp80': ('Zgamma-enriched: wp80, 60 < m_ll < 80 GeV, 50 < m_jj < 120 GeV', win & (a['mll'] < 80), 'wp80', False),
 '3_Zgamma_CRZOFF_like_band': ('Zgamma-enriched, VR photon, 60 < m_ll < 80 GeV, all m_jj', a['mll'] < 80, 'vr', False),
 '4_VR_window': ('VR: photon wp90 but not wp80, 50 < m_jj < 120 GeV', win, 'vr', False),
 '5_VR_mjj_sidebands': ('VR photon in the m_jj sidebands', sb, 'vr', False),
 '6_SR_blinded': ('SR: wp80, 50 < m_jj < 120 GeV (blinded, MC only)', win, 'wp80', True)}
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
out = sys.argv[1]; summ = []
for rn, (title, rsel, kind, blind) in REGIONS.items():
    os.makedirs(f'{out}/{rn}', exist_ok=True)
    SEL = {v[0]: rsel & ((wp90 if kind == 'wp80' else vrph) if v[0] == 'an' else ((wp80 if kind == 'wp80' else vrph) & keep)) for v in VER}
    s = SEL['4reg']
    for vn, (xl, xv, E, logy) in VARS.items():
        E = np.asarray(E, float); c = 0.5*(E[1:] + E[:-1]); xc = np.clip(xv, E[0] + 1e-6, E[-1] - 1e-6)
        hist = lambda m, w: np.histogram(xc[m], E, weights=None if w is None else w[m])[0].astype(float)
        if blind:
            fig, (ax, rx) = plt.subplots(2, 1, figsize=(7.5, 7.2), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05})
            T = {}
            for ver, lab, w, col in VER:
                T[ver] = sum(hist(SEL[ver] & (a['proc'] == p), w) for p, _, _ in BKG)
                ax.stairs(T[ver], E, color=col, lw=2, label=f'total bkg, {lab} ({T[ver].sum():.0f})' + (' [not in ratio]' if ver == 'an' else ''))
                summ.append((rn, vn, ver, np.nan, T[ver].sum(), np.nan, 0))
            sig = hist(s & (a['proc'] == 'VZG'), w0)
            ax.stairs(sig*20, E, color='tab:green', lw=2, ls='--', label=f'V Z$\\gamma$ $\\times$20 ({sig.sum():.0f})')
            V4 = sum(hist(s & (a['proc'] == p), w4**2) for p, _, _ in BKG)
            rel = np.divide(np.sqrt(V4), T['4reg'], out=np.zeros_like(c), where=T['4reg'] > 0)
            rx.stairs(1 + rel, E, baseline=1 - rel, fill=True, color='0.85', label='MC stat. (4-region)')
            for ver, lab, w, col in VER[1:3]:   # AN-like has a different selection: not in the ratio
                rx.stairs(np.divide(T[ver], T['4reg'], out=np.ones_like(c), where=T['4reg'] > 0), E, color=col, lw=2)
            rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_ylabel('ratio to 4-reg.', fontsize=13)
            ymax = max(t.max() for t in T.values())
            ax.set_ylim(1 if logy else 0, ymax*(80 if logy else 1.6)); ax.set_yscale('log' if logy else 'linear')
            ax.legend(fontsize=10, loc='upper right'); ax.set_xticklabels([]); ax.set_ylabel('events / bin', fontsize=14)
            ax.set_xlim(E[0], E[-1]); rx.set_xlim(E[0], E[-1]); rx.set_xlabel(xl, fontsize=14)
            ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
            hep.cms.label('Internal', data=False, ax=ax, fontsize=13, loc=2, rlabel='')
            fig.suptitle(title + r'        138 fb$^{-1}$ (13 TeV)', fontsize=13, y=0.95)
        else:
            fig, axs = plt.subplots(2, 4, figsize=(24.8, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.25}); ymax = 0
            for j, (ver, lab, w, col) in enumerate(VER):
                ax, rx = axs[0, j], axs[1, j]; s = SEL[ver]; d = hist(s & isd, None)
                H = {p: hist(s & (a['proc'] == p), w) for p, _, _ in BKG}
                V = sum(hist(s & (a['proc'] == p), w**2) for p, _, _ in BKG); tot = sum(H.values())
                hep.histplot([H[p] for p, _, _ in BKG], E, stack=True, histtype='fill', color=[cc for _, _, cc in BKG], label=[l for _, l, _ in BKG], ax=ax)
                ax.stairs(tot + np.sqrt(V), E, baseline=tot - np.sqrt(V), fill=True, color='none', hatch='////', edgecolor='0.4', lw=0, label='MC stat.')
                ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
                m = tot > 0; rx.errorbar(c[m], d[m]/tot[m], yerr=np.sqrt(d[m])/tot[m], fmt='ko', ms=4)
                rel = np.divide(np.sqrt(V), tot, out=np.zeros_like(c), where=tot > 0); rx.stairs(1 + rel, E, baseline=1 - rel, fill=True, color='0.8')
                rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_xlabel(xl, fontsize=14); rx.set_ylabel('data/MC', fontsize=13)
                ok = (d + V) > 0; nrm = d.sum()/tot.sum(); ch = np.sum((d - tot)[ok]**2/(d + V)[ok]); chs = np.sum((d - nrm*tot)[ok]**2/(d + nrm**2*V)[ok]); nb = int(ok.sum())
                ax.set_title(f'{lab}\ndata/MC {nrm:.2f}, $\\chi^2$/ndf = {ch/nb:.2f}', fontsize=12, pad=6)
                ymax = max(ymax, d.max(), tot.max()); ax.set_ylabel('events / bin', fontsize=14); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
                ax.set_yscale('log' if logy else 'linear'); ax.set_xticklabels([]); ax.set_xlim(E[0], E[-1]); rx.set_xlim(E[0], E[-1])
                summ.append((rn, vn, ver, d.sum(), tot.sum(), ch, nb, chs))
            for j in range(4):
                axs[0, j].set_ylim(1 if logy else 0, ymax*(80 if logy else 1.6))
            axs[0, 0].legend(fontsize=10, ncol=2, loc='upper right')
            hep.cms.label('Internal', data=True, ax=axs[0, 0], fontsize=13, loc=2, rlabel='')
            fig.suptitle(title + r'        138 fb$^{-1}$ (13 TeV)', fontsize=14, y=1.03)
        fig.savefig(f'{out}/{rn}/{vn}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{rn}/{vn}.png', dpi=90, bbox_inches='tight'); plt.close(fig)
with open(f'{out}/summary.txt', 'w') as f:
    f.write('baseline: dR(l,g) > 0.05; wp80 photon (VR regions: wp90-not-wp80). an = AN-like: wp90 photon (VR regions: wp90-not-wp80), no dR cut, no weights. SR blinded: MC totals only.\n')
    f.write('%-28s %-6s %-5s %8s %10s %7s %8s %8s\n' % ('region', 'var', 'ver', 'data', 'MC', 'dat/MC', 'chi2/ndf', ''))
    for r in summ:
        if len(r) == 7: f.write('%-28s %-6s %-5s %8s %10.1f %7s %8s %8s\n' % (r[0], r[1], r[2], '-', r[4], '-', '-', ''))
        else: f.write('%-28s %-6s %-5s %8.0f %10.1f %7.3f %8.2f\n' % (r[0], r[1], r[2], r[3], r[4], r[3]/r[4], r[5]/r[6]))
print(open(f'{out}/summary.txt').read())
