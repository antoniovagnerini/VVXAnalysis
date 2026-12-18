"""Weekly-report plots (control/validation regions only, no signal drawn, no SR data):
 vr_<var>:    VR (photon wp90 not wp80, 50<m_jj<120, dR(l,g)>0.05): published weights vs new 4-region 2D (pT(Z) x n_jets) weights
 sb_ptG_wp:   m_jj sidebands (30-50, 120-200), published weights: photon wp90 vs wp80
usage: python3 weekly_v5_plots.py <outdir>"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
import rwt_inputs as R
hep.style.use(hep.style.CMS)
W4 = np.load(R.T + '/results_rwt/analysis/weights6cut_dr005_sbmerge_dyC.npz')
a = R.load(); isd = a['proc'] == 'data'; ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'; keep = a['dRlg_min'] > 0.05
wpub = R.weights(a, 'v1')
w4 = a['w'].astype(float).copy(); w4[dy] *= W4['wdy'][ix[dy]]; w4[zg] *= W4['wzg'][ix[zg]]
I = lambda k: a['in'][:, k].astype(float)
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
def panel(ax, rx, x, e, s, w, lab, xl, logy):
    xc = np.clip(x, e[0] + 1e-6, e[-1] - 1e-6); c = 0.5*(e[1:] + e[:-1])
    H = {p: np.histogram(xc[s & (a['proc'] == p)], e, weights=w[s & (a['proc'] == p)])[0] for p, _, _ in BKG}
    V = sum(np.histogram(xc[s & (a['proc'] == p)], e, weights=w[s & (a['proc'] == p)]**2)[0] for p, _, _ in BKG)
    d = np.histogram(xc[s & isd], e)[0].astype(float); tot = sum(H.values())
    hep.histplot([H[p] for p, _, _ in BKG], e, stack=True, histtype='fill', color=[col for _, _, col in BKG], label=[l for _, l, _ in BKG], ax=ax)
    ax.stairs(tot + np.sqrt(V), e, baseline=tot - np.sqrt(V), fill=True, color='none', hatch='////', edgecolor='0.4', lw=0, label='MC stat.')
    ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
    r = np.divide(d, tot, out=np.ones_like(d), where=tot > 0)
    rx.errorbar(c, r, yerr=np.divide(np.sqrt(d), tot, out=np.zeros_like(d), where=tot > 0), fmt='ko', ms=4)
    rel = np.divide(np.sqrt(V), tot, out=np.zeros_like(d), where=tot > 0); rx.stairs(1 + rel, e, baseline=1 - rel, fill=True, color='0.8')
    rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_xlabel(xl, fontsize=14); rx.set_ylabel('data/MC', fontsize=13)
    ok = (d + V) > 0; nrm = d.sum()/tot.sum(); chs = np.sum((d - nrm*tot)[ok]**2/(d + nrm**2*V)[ok])
    ax.set_title(f'{lab}\ndata/MC {nrm:.2f}, shape $\\chi^2$/nbins {chs:.0f}/{int(ok.sum())}', fontsize=12, pad=22)
    ax.set_ylabel('events / bin', fontsize=14); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11); ax.set_xticklabels([])
    if logy: ax.set_yscale('log')
    return max(d.max(), tot.max()), (nrm, chs, int(ok.sum()), d, tot)
def fig2(cols, x, e, xl, logy, title, name, out, summ):
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.25}); ym = 0
    for j, (lab, s, w) in enumerate(cols):
        m, st = panel(axs[0, j], axs[1, j], x, np.asarray(e, float), s, w, lab, xl, logy); ym = max(ym, m); summ.append((name, lab, st))
    for j in range(2): axs[0, j].set_ylim(*((max(0.5, 1e-3*ym), ym*80) if logy else (0, ym*1.6)))
    axs[0, 0].legend(fontsize=10, ncol=2, loc='upper right')
    hep.cms.label('Internal', data=True, lumi=138, ax=axs[0, 0], fontsize=13, loc=2)
    axs[0, 1].text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=axs[0, 1].transAxes, ha='right', va='bottom', fontsize=11)
    fig.suptitle(title, fontsize=14, y=1.07)
    fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{name}.png', dpi=90, bbox_inches='tight'); plt.close(fig)
out = sys.argv[1]; os.makedirs(out, exist_ok=True); summ = []
VR = (a['cat'] == 1) & (a['reg'] == 1) & keep
VT = 'VR: photon wp90 but not wp80, 50 < m_jj < 120 GeV, min dR(l,g) > 0.05 (not in the fit)'
for vn, (xl, x, e, logy) in {
        'ptVZG': (r'$H_{\rm T}=p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', I(12), [0,20,40,60,80,100,130,160,200,300,500], True),
        'nJets': ('number of jets', np.minimum(a['nJ'], 8).astype(float), [1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5], True),
        'ptG': (r'photon $p_{\rm T}$ [GeV]', I(2), [20,30,40,50,65,80,100,130,170,250,400], True),
        'BDT': ('BDT score (deployed)', a['bdt'].astype(float), R.EDGES, True)}.items():
    fig2([('published Z-$p_{\\rm T}$ weights', VR, wpub), ('new weights: 4 CRs, 2D $p_{\\rm T}^{\\rm Z}\\times n_{\\rm jets}$', VR, w4)], x, e, xl, logy, VT, f'vr_{vn}', out, summ)
def fig1(lab, s, w, x, e, xl, logy, title, name, out):   # single column (published weights only)
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05})
    m, _ = panel(axs[0], axs[1], x, np.asarray(e, float), s, w, lab, xl, logy)
    axs[0].set_ylim(*((max(0.5, 1e-3*m), m*80) if logy else (0, m*1.6))); axs[0].legend(fontsize=10, ncol=2, loc='upper right')
    hep.cms.label('Internal', data=True, lumi=138, ax=axs[0], fontsize=13, loc=2); fig.suptitle(title, fontsize=11, y=1.03)
    fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{name}.png', dpi=90, bbox_inches='tight'); plt.close(fig)
fig1('published Z-$p_{\\rm T}$ weights', VR, wpub, I(12), [0,20,40,60,80,100,130,160,200,300,500], r'$H_{\rm T}=p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', True, 'VR (wp90 not wp80, 50 < m_jj < 120 GeV)', 'vr_ptVZG_pub', out)
fig1('published Z-$p_{\\rm T}$ weights', VR, wpub, np.minimum(a['nJ'], 8).astype(float), [1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5], 'number of jets', True, 'VR (wp90 not wp80, 50 < m_jj < 120 GeV)', 'vr_nJets_pub', out)
SB = np.isin(a['reg'], (0, 2))
fig2([('photon MVA wp90', SB & np.isin(a['cat'], (0, 1)), wpub), ('photon MVA wp80', SB & (a['cat'] == 0), wpub)], I(2),
     [20,25,30,35,40,50,65,80,100,130,170,250,400], r'photon $p_{\rm T}$ [GeV]', True,
     'm_jj sidebands (30-50, 120-200 GeV), published weights, no dR(l,g) cut', 'sb_ptG_wp', out, summ)

# backup: effect of the lepton-photon cleaning in the wp80 m_jj sidebands: v2 (no dR cut, 6-region weights) vs v4 (dR > 0.05, 4-region weights)
W2 = np.load(R.T + '/results_rw/rwfit/weights6_nosig.npz')
w2 = a['w'].astype(float).copy(); w2[dy] *= W2['wdy'][ix[dy]]; w2[zg] *= W2['wzg'][ix[zg]]
SBW = (a['cat'] == 0) & np.isin(a['reg'], (0, 2))
ST = 'wp80 photon, m_jj sidebands (30-50, 120-200 GeV): fit regions'
for vn, (xl, x, e, logy) in {
        'dRlg': (r'min $\Delta R(\ell,\gamma)$', a['dRlg_min'].astype(float), [0,0.05,0.2,0.4,0.6,0.8,1.0,1.5,2.0,2.5,3.0,4.0,6.0], True),
        'ptG': (r'photon $p_{\rm T}$ [GeV]', I(2), [20,30,40,50,65,80,100,130,170,250,400], True),
        'mllg': (r'$m_{\ell\ell\gamma}$ [GeV]', a['mllg'].astype(float), [60,80,90,100,110,120,140,170,200,250,350,600], True),
        'BDT': ('BDT score (deployed)', a['bdt'].astype(float), R.EDGES, True)}.items():
    fig2([('no $\\Delta R(\\ell,\\gamma)$ cut', SBW, w2), ('$\\Delta R(\\ell,\\gamma)>0.05$ (weights refitted with the cut)', SBW & keep, w4)],
         x, e, xl, logy, ST, f'sbdr_{vn}', out, summ)
for n, l, (nrm, chs, nb, d, t) in summ:
    print(f'{n:10s} {l[:45]:45s} data/MC {nrm:.3f} shape chi2 {chs:6.1f}/{nb}  per-bin d/MC ' + ' '.join(f'{x:.2f}' for x in d/np.where(t > 0, t, 1)))
