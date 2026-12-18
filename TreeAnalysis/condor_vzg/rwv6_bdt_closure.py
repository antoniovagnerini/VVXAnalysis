"""BDT-score closure per control region on the v4 validation page: v4 BDT (deployed, with HT), v5 BDT (XGBoost, no HT, AN sample), v6 BDT (XGBoost, no HT, SR selection).
Same events and same v4 4-region weights (dR(l,gamma)>0.05, DY grouping C) in both columns; only the BDT score differs.
Writes <out>/<region>/BDT_v6closure.png|pdf and <out>/summary_bdt_closure.txt.
usage: python3 rwv6_bdt_closure.py <outdir>"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
A = R.T + '/results_rwt/analysis/'; W4 = np.load(A + 'weights6cut_dr005_sbmerge_dyC.npz')
a4 = R.load('rwt'); a5 = R.load('v5'); a6 = R.load('v6')
for b in (a5, a6):
    assert np.array_equal(a4['idx'], b['idx']) and np.array_equal(a4['proc'], b['proc']) and np.array_equal(a4['cat'], b['cat'])
a = a4; isd = a['proc'] == 'data'; ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'; keep = a['dRlg_min'] > 0.05
w = a['w'].astype(float).copy(); w[dy] *= W4['wdy'][ix[dy]]; w[zg] *= W4['wzg'][ix[zg]]
fsrt = (a['mll'] > 85) & (a['mllg'] < 100)   # AN CRZON_FSRT, no dR(l,g) condition
REGIONS = {
 '1_VR_window': ('VR: photon wp90 but not wp80, 50 < m_jj < 120 GeV (not in the fit)', (a['cat'] == 1) & (a['reg'] == 1)),
 '2_CRZON_FSRT': ('CRZON_FSRT: wp80, m_ll > 85 and m_llg < 100, 50 < m_jj < 120 GeV', (a['cat'] == 0) & (a['reg'] == 1) & fsrt),
 '3_Zgamma_CRZOFF_like_wp80': ('Zgamma-enriched: wp80, 60 < m_ll < 80 GeV, 50 < m_jj < 120 GeV (not in the fit)', (a['cat'] == 0) & (a['reg'] == 1) & (a['mll'] < 80)),
 '4_Zgamma_CRZOFF_like_band': ('Zgamma-enriched, VR photon, 60 < m_ll < 80 GeV, all m_jj (not in the fit)', (a['cat'] == 1) & (a['mll'] < 80)),
 '5_VR_mjj_sidebands': ('VR photon in the m_jj sidebands (not in the fit)', (a['cat'] == 1) & np.isin(a['reg'], (0, 2))),
 '8_fitCR_wp80_mjj_sidebands': ('fit regions: wp80 photon in the m_jj sidebands (merged)', (a['cat'] == 0) & np.isin(a['reg'], (0, 2)))}
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
VER = [('v4', 'v4 BDT (deployed, with $H_T$)', a4['bdt'].astype(float)), ('v5', 'v5 BDT (AN sample, no $H_T$)', a5['bdt'].astype(float)),
       ('v6', 'v6 BDT (SR selection, no $H_T$)', a6['bdt'].astype(float))]
E = np.asarray(R.EDGES, float)
# cosmetic: v5 score has few events at very low values -> first two card bins merged (-1 to -0.7)
EV = {'v4': E, 'v5': np.delete(E, 1), 'v6': E}
TOP = E[15]   # high-score closure: card bins 15-19
mcb = np.isin(a['proc'], ('DY', 'ZG', 'TT'))

def merge_top(E, x, sel, w, nmin=1.0):
    # merge high-score bins from the top until each holds >= nmin expected MC events
    h = np.histogram(np.clip(x[sel], E[0] + 1e-6, E[-1] - 1e-6), E, weights=w[sel])[0]
    new, acc = [E[-1]], 0.0
    for i in range(len(E) - 2, -1, -1):
        acc += h[i]
        if acc >= nmin or E[i] < 0 or i == 0:
            new.append(E[i]); acc = 0.0
    return np.array(new[::-1])

out = sys.argv[1]; summ = []
for rn, (title, rsel) in REGIONS.items():
    os.makedirs(f'{out}/{rn}', exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(18.6, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.25}); ymax = 0
    for j, (ver, lab, x) in enumerate(VER):
        s = rsel & keep; ax, rx = axs[0, j], axs[1, j]
        E = merge_top(EV[ver], x, s & mcb, w) if ver == 'v6' else EV[ver]; c = 0.5 * (E[1:] + E[:-1])
        xc = np.clip(x, E[0] + 1e-6, E[-1] - 1e-6)
        H = {p: np.histogram(xc[s & (a['proc'] == p)], E, weights=w[s & (a['proc'] == p)])[0] for p in ('DY', 'ZG', 'TT')}
        V = sum(np.histogram(xc[s & (a['proc'] == p)], E, weights=w[s & (a['proc'] == p)]**2)[0] for p in ('DY', 'ZG', 'TT'))
        d = np.histogram(xc[s & isd], E)[0].astype(float)
        hep.histplot([H[p] for p, _, _ in BKG], E, stack=True, histtype='fill', color=[col for _, _, col in BKG], label=[l for _, l, _ in BKG], ax=ax)
        tot = sum(H.values())   # control/validation regions: no signal drawn
        ax.stairs(tot + np.sqrt(V), E, baseline=tot - np.sqrt(V), fill=True, color='none', hatch='////', edgecolor='0.4', lw=0, label='MC stat.')
        ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
        m = tot > 0; rx.errorbar(c[m], d[m]/tot[m], yerr=np.sqrt(d[m])/tot[m], fmt='ko', ms=4)
        rel = np.divide(np.sqrt(V), tot, out=np.zeros_like(d), where=tot > 0); rx.stairs(1 + rel, E, baseline=1 - rel, fill=True, color='0.8')
        rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_xlabel('BDT score', fontsize=14); rx.set_ylabel('data/MC', fontsize=13)
        ok = (d + V) > 0; nrm = d.sum()/tot.sum(); ch = np.sum((d - tot)[ok]**2/(d + V)[ok]); chs = np.sum((d - nrm*tot)[ok]**2/(d + nrm**2*V)[ok]); nb = int(ok.sum())
        hs = s & (x > TOP); mt = w[hs & mcb].sum(); top = hs[isd].sum()/mt if mt > 0 else np.nan
        tt = f'{top:.3f}' if mt > 0 else 'n/a (MC $\\leq$ 0)'
        ax.set_title(f'{lab}\ndata/MC {nrm:.2f}, $\\chi^2$/ndf = {ch/nb:.2f}\nscore > {TOP:.2f}: data/MC {tt}', fontsize=12, pad=6)
        ymax = max(ymax, d.max(), tot.max()); ax.set_ylabel('events / bin', fontsize=14); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
        ax.set_yscale('log'); ax.set_xticklabels([]); ax.set_xlim(-1, 1); rx.set_xlim(-1, 1)
        summ.append((rn, ver, nrm, ch, chs, nb, top))
    for j in range(3):
        axs[0, j].set_ylim(1, ymax*80)
    axs[0, 0].legend(fontsize=10, ncol=2, loc='upper right')
    hep.cms.label('Internal', data=True, ax=axs[0, 0], fontsize=13, loc=2, rlabel='')
    fig.suptitle(title + r'        138 fb$^{-1}$ (13 TeV)', fontsize=14, y=1.08)
    fig.savefig(f'{out}/{rn}/BDT_v6closure.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{rn}/BDT_v6closure.png', dpi=90, bbox_inches='tight'); plt.close(fig)
with open(f'{out}/summary_bdt_closure.txt', 'w') as f:
    f.write('%-28s %-4s %7s %8s %12s\n' % ('region', 'ver', 'dat/MC', 'chi2/ndf', f'score>{TOP:.2f} d/MC'))
    for s in summ: f.write('%-28s %-4s %7.3f %8.2f %12.3f\n' % (s[0], s[1], s[2], s[3]/s[5], s[6]))
print(open(f'{out}/summary_bdt_closure.txt').read())
