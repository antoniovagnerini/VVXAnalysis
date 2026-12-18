"""Data/MC validation plots v3 vs v4 from the per-event tree (round rwt); both with min dR(l,gamma) > 0.05.
v3 = wp80 + dR cut + 6-region weights (CR2P_1F + wp80 SBlo, SBhi, each split at m_ll = 80);
v4 = wp80 + dR cut + 4-region weights (SBlo+SBhi merged; DY 4 and >=5 jets one weight per pT(Z) group). Also writes chi2_v3_vs_v4.txt.
Regions available in the tree (wp80 and wp90-not-wp80 photons only). VR DY fake scale not fitted (=1). Band: MC stat only.
usage: python3 rwv3_plots.py <outdir>"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
A = R.T + '/results_rwt/analysis/'; W3 = np.load(A + 'weights6cut_dr005.npz'); W4 = np.load(A + 'weights6cut_dr005_sbmerge_dyC.npz')
a = R.load(); isd = a['proc'] == 'data'; ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'; keep = a['dRlg_min'] > 0.05
def wts(W):
    w = a['w'].astype(float).copy(); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]; return w
WV = {'v3': (wts(W3), keep), 'v4': (wts(W4), keep)}
I = lambda k: a['in'][:, k].astype(float)
VARS = {  # name: (label, values, edges, log)
 'BDT': ('BDT score', a['bdt'].astype(float), R.EDGES, True),
 'ptVZG': (r'$p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', I(12), [0,20,40,60,80,100,130,160,200,300,500], True),
 'nJets': ('number of jets', np.minimum(a['nJ'], 8).astype(float), [1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5], False),
 'ptG': (r'photon $p_{\rm T}$ [GeV]', I(2), [20,30,40,50,65,80,100,130,170,250,400], True),
 'phMVA': ('photon ID MVA', I(9), [-0.6,-0.26,-0.02,0.14,0.28,0.42,0.51,0.6,0.68,0.75,0.83,0.9,0.95,1.0], False),
 'dRlg': (r'min $\Delta R(\ell,\gamma)$', a['dRlg_min'].astype(float), [0,0.05,0.2,0.4,0.6,0.8,1.0,1.5,2.0,2.5,3.0,4.0,6.0], False),
 'mllg': (r'$m_{\ell\ell\gamma}$ [GeV]', a['mllg'].astype(float), [60,80,90,100,110,120,140,170,200,250,350,600], True),
 'dPhiZG': (r'$\Delta\phi$(Z,$\gamma$)', I(6), [0,0.4,0.8,1.2,1.6,2.0,2.4,2.8,3.1416], False),
 'mjj': (r'$m_{jj}$ [GeV]', I(7), [30,40,50,60,70,80,90,100,110,120,140,160,200], False),
 'ptZ': (r'$p_{\rm T}^{\rm Z}$ [GeV]', a['ptZ'].astype(float), [0,25,50,75,100,125,150,200,250,300,400,650], True),
 'qgJ1': ('jet 1 DeepJet q/(q+g)', I(13), [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0], False),
 'qgJ2': ('jet 2 DeepJet q/(q+g)', I(14), [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0], False),
 'ptJ2': (r'jet 2 $p_{\rm T}$ [GeV]', I(0), [30,40,50,60,80,100,130,170,250,400], True),
 'ptjj': (r'$p_{\rm T}(jj)$ [GeV]', I(1), [0,25,50,75,100,125,150,200,250,300,450,700], True),
 'dRJ1G': (r'$\Delta R$(jet 1,$\gamma$)', I(4), [0.4,0.8,1.2,1.6,2.0,2.4,2.8,3.2,3.6,4.0,5.0,6.0], False),
 'dRJ2G': (r'$\Delta R$(jet 2,$\gamma$)', I(5), [0.4,0.8,1.2,1.6,2.0,2.4,2.8,3.2,3.6,4.0,5.0,6.0], False),
 'girthJ1': ('jet 1 girth', I(10), [0,0.02,0.04,0.06,0.08,0.1,0.13,0.16,0.2,0.3], False),
 'girthJ2': ('jet 2 girth', I(11), [0,0.02,0.04,0.06,0.08,0.1,0.13,0.16,0.2,0.3], False)}
fsrt = (a['mll'] > 85) & (a['mllg'] < 100)   # AN CRZON_FSRT, no dR(l,g) condition
REGIONS = {
 '1_VR_window': ('VR: photon wp90 but not wp80, 50 < m_jj < 120 GeV (not in the fit; its DY fake scale is not fitted)', (a['cat'] == 1) & (a['reg'] == 1)),
 '2_CRZON_FSRT': ('CRZON_FSRT: wp80, m_ll > 85 and m_llg < 100, 50 < m_jj < 120 GeV', (a['cat'] == 0) & (a['reg'] == 1) & fsrt),
 '3_Zgamma_CRZOFF_like_wp80': ('Zgamma-enriched: wp80, 60 < m_ll < 80 GeV, 50 < m_jj < 120 GeV (not in the fit)', (a['cat'] == 0) & (a['reg'] == 1) & (a['mll'] < 80)),
 '4_Zgamma_CRZOFF_like_band': ('Zgamma-enriched, VR photon, 60 < m_ll < 80 GeV, all m_jj (not in the fit)', (a['cat'] == 1) & (a['mll'] < 80)),
 '5_VR_mjj_sidebands': ('VR photon in the m_jj sidebands (not in the fit)', (a['cat'] == 1) & np.isin(a['reg'], (0, 2))),
 '8_fitCR_wp80_mjj_sidebands': ('fit regions: wp80 photon in the m_jj sidebands (v3: SBlo, SBhi separately; v4: merged)', (a['cat'] == 0) & np.isin(a['reg'], (0, 2)))}
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
LAB = {'v3': r'v3: $\Delta R(\ell,\gamma)$ > 0.05, 6-region weights', 'v4': r'v4: $\Delta R(\ell,\gamma)$ > 0.05, 4-region weights'}
out = sys.argv[1]; summ = []
for rn, (title, rsel) in REGIONS.items():
    os.makedirs(f'{out}/{rn}', exist_ok=True)
    for vn, (xl, x, e, logy) in VARS.items():
        e = np.asarray(e, float); xc = np.clip(x, e[0] + 1e-6, e[-1] - 1e-6)
        fig, axs = plt.subplots(2, 2, figsize=(12.4, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.25}); ymax = 0
        for j, ver in enumerate(('v3', 'v4')):
            w, k = WV[ver]; s = rsel & k; ax, rx = axs[0, j], axs[1, j]
            H = {p: np.histogram(xc[s & (a['proc'] == p)], e, weights=w[s & (a['proc'] == p)])[0] for p in ('DY', 'ZG', 'TT')}
            V = sum(np.histogram(xc[s & (a['proc'] == p)], e, weights=w[s & (a['proc'] == p)]**2)[0] for p in ('DY', 'ZG', 'TT'))
            d = np.histogram(xc[s & isd], e)[0].astype(float)
            hep.histplot([H[p] for p, _, _ in BKG], e, stack=True, histtype='fill', color=[c for _, _, c in BKG], label=[l for _, l, _ in BKG], ax=ax)
            tot = sum(H.values())   # control/validation regions: no signal drawn
            ax.stairs(tot + np.sqrt(V), e, baseline=tot - np.sqrt(V), fill=True, color='none', hatch='////', edgecolor='0.4', lw=0, label='MC stat.')
            c = 0.5*(e[1:] + e[:-1]); ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
            r = np.divide(d, tot, out=np.ones_like(d), where=tot > 0)
            rx.errorbar(c, r, yerr=np.divide(np.sqrt(d), tot, out=np.zeros_like(d), where=tot > 0), fmt='ko', ms=4)
            rel = np.divide(np.sqrt(V), tot, out=np.zeros_like(d), where=tot > 0); rx.stairs(1 + rel, e, baseline=1 - rel, fill=True, color='0.8')
            rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_xlabel(xl, fontsize=14); rx.set_ylabel('data/MC', fontsize=13)
            ok = (d + V) > 0; nrm = d.sum()/tot.sum(); ch = np.sum((d - tot)[ok]**2/(d + V)[ok]); chs = np.sum((d - nrm*tot)[ok]**2/(d + nrm**2*V)[ok]); nb = int(ok.sum())
            ax.set_title(f'{LAB[ver]}\ndata/MC {nrm:.2f}, $\\chi^2$/nbins {ch:.0f}/{nb} (shape {chs:.0f})', fontsize=12, pad=18)
            ymax = max(ymax, d.max(), tot.max()); ax.set_ylabel('events / bin', fontsize=14); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
            if logy: ax.set_yscale('log')
            summ.append((rn, vn, ver, nrm, ch, chs, nb))
        for j in range(2):
            axs[0, j].set_ylim(*((max(0.5, 1e-3*ymax), ymax*80) if logy else (0, ymax*1.6))); axs[0, j].set_xticklabels([])
        axs[0, 0].legend(fontsize=10, ncol=2, loc='upper right')
        hep.cms.label('Internal', data=True, lumi=138, ax=axs[0, 0], fontsize=13, loc=2)
        axs[0, 1].text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=axs[0, 1].transAxes, ha='right', va='bottom', fontsize=11)
        fig.suptitle(title, fontsize=14, y=1.06)
        fig.savefig(f'{out}/{rn}/{vn}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{rn}/{vn}.png', dpi=90, bbox_inches='tight'); plt.close(fig)
with open(f'{out}/summary_chi2.txt', 'w') as f:
    f.write('%-28s %-8s %-4s %7s %8s %8s %5s\n' % ('region', 'var', 'ver', 'dat/MC', 'chi2', 'chi2sh', 'nbins'))
    for s in summ: f.write('%-28s %-8s %-4s %7.3f %8.1f %8.1f %5d\n' % s)
T = {(r, v, ver): (n, c, cs, nb) for r, v, ver, n, c, cs, nb in summ}
with open(f'{out}/chi2_v3_vs_v4.txt', 'w') as f:
    f.write('chi2 = sum (data-MC)^2/(data+MC stat^2); shape = MC normalised to data. Negative delta = v4 better.\n')
    f.write('%-28s %-8s %6s %6s %8s %8s %7s %8s %8s %7s\n' % ('region', 'var', 'nbins', 'dMC3', 'chi2_v3', 'chi2_v4', 'delta', 'shp_v3', 'shp_v4', 'delta'))
    tot = {}
    for rn in REGIONS:
        for vn in VARS:
            n3, c3, s3, nb = T[(rn, vn, 'v3')]; n4, c4, s4, _ = T[(rn, vn, 'v4')]
            f.write('%-28s %-8s %6d %6.3f %8.1f %8.1f %+7.1f %8.1f %8.1f %+7.1f\n' % (rn, vn, nb, n3, c3, c4, c4 - c3, s3, s4, s4 - s3))
            t = tot.setdefault(rn, [0, 0, 0, 0, 0]); t[0] += c3; t[1] += c4; t[2] += s3; t[3] += s4; t[4] += nb
        f.write('%-28s %-8s %6d %6s %8.1f %8.1f %+7.1f %8.1f %8.1f %+7.1f\n\n' % (rn, 'SUM', t[4], '', t[0], t[1], t[1] - t[0], t[2], t[3], t[3] - t[2]))
    f.write('data/MC normalisation per region (BDT variable): ' + ', '.join(f"{rn} v3 {T[(rn, 'BDT', 'v3')][0]:.3f} v4 {T[(rn, 'BDT', 'v4')][0]:.3f}" for rn in REGIONS) + '\n')
print('done', len(summ)//2, 'plots')
