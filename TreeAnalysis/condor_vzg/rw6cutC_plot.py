"""Illustration of the Zgamma BDT-shape correction (variant C, dR(l,gamma) > 0.05):
(a) the correction m(BDT) with its +-1 sigma band; (b) what it is fitted to: data / prediction in the wp80 m_jj sidebands;
(c), (d) its effect in the SR and in the VR (both not used). Ratios are shapes: prediction normalised to data in each region."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mplhep as hep, sys
import rwt_inputs as R
hep.style.use('CMS')
OUT = sys.argv[1]; A = R.T + '/results_rwt/analysis/'
W = np.load(A + 'weights6cut_dr005.npz'); C = np.load(A + 'weights6cutC.npz')
a = R.load(); isd = a['proc'] == 'data'; wraw = a['w'].astype(float); NX = 20
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = np.where(a['mll'] < 80, 'off', 'on')
bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, NX - 1); keep = a['dRlg_min'] > 0.05
E = R.EDGES; X = 0.5*(E[1:] + E[:-1]); dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'
w = wraw.copy(); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
m = C['m']; wc = w.copy(); wc[zg] *= m[bx[zg]]
# +-1 sigma band of m from the two parameters (Hessian refit not stored: use the per-parameter errors, uncorrelated)
def mraw(p): return np.clip(1 + p[0]*X + p[1]*0.5*(3*X**2 - 1), 0.05, None)
norm = mraw(C['p']) / m
band = np.array([mraw(C['p'] + np.array([s1*C['err'][0], s2*C['err'][1]]))/norm for s1 in (-1, 1) for s2 in (-1, 1)])
def ratio(sel, ww):
    d = np.bincount(bx[sel & isd], minlength=NX).astype(float)
    mc = np.bincount(bx[sel & ~isd], ww[sel & ~isd], NX); s = d.sum()/mc.sum()
    return d/(s*mc), np.sqrt(d)/(s*mc), np.bincount(bx[sel & zg], ww[sel & zg], NX)/mc
SB = (a['cat'] == 0) & np.isin(a['reg'], (0, 2)) & keep
SRs = R.REG['SR'](a) & keep; VR = R.REG['VR'](a) & keep
fig, ax = plt.subplots(2, 2, figsize=(20, 14)); fig.subplots_adjust(hspace=0.42, wspace=0.42)
A0 = ax[0, 0]
A0.fill_between(X, band.min(0), band.max(0), step=None, color='#ffcc00', alpha=0.5, label=r'$\pm1\sigma$ ($p_1$, $p_2$)')
A0.plot(X, m, 'o-', color='k', label=r'$m(x) \propto 1 + p_1 x + p_2 \frac{3x^2-1}{2}$')
A0.axhline(1, color='gray', ls='--'); A0.set_ylim(0.8, 1.35); A0.set_xlim(-1, 1)
A0.set_xlabel('BDT score'); A0.set_ylabel(r'Z$\gamma$ correction factor')
A0.text(0.03, 0.80, f'$p_1$ = {C["p"][0]:+.3f} $\\pm$ {C["err"][0]:.3f}\n$p_2$ = {C["p"][1]:+.3f} $\\pm$ {C["err"][1]:.3f}\nZ$\\gamma$ yield in the sidebands unchanged',
        transform=A0.transAxes, fontsize=17, va='top')
A0.legend(fontsize=17, loc='lower right'); A0.set_title('(a) Z$\\gamma$ BDT-shape correction', fontsize=22, loc='left', pad=34)
for axx, sel, title in ((ax[0, 1], SB, '(b) wp80 $m_{jj}$ sidebands: where it is fitted'), (ax[1, 0], SRs, '(c) SR (not used)'), (ax[1, 1], VR, '(d) VR (not used)')):
    r0, e0, f0 = ratio(sel, w); r1, e1, f1 = ratio(sel, wc)
    ch0 = np.sum(((r0 - 1)/np.where(e0 > 0, e0, 1))**2); ch1 = np.sum(((r1 - 1)/np.where(e1 > 0, e1, 1))**2)
    axx.errorbar(X - 0.008, r0, e0, fmt='o', color='#999999', label=f'before correction ($\\chi^2$ = {ch0:.0f}/19)')
    axx.errorbar(X + 0.008, r1, e1, fmt='o', color='#e42536', label=f'after correction ($\\chi^2$ = {ch1:.0f}/19)')
    axx.axhline(1, color='gray', ls='--'); axx.set_ylim(0.6, 1.5); axx.set_xlim(-1, 1)
    axx.set_xlabel('BDT score'); axx.set_ylabel('data / prediction (shape)')
    tw = axx.twinx(); tw.step(E, np.r_[f0, f0[-1]], where='post', color='#ffcc00', lw=2); tw.set_ylim(0, 2.0)
    tw.set_ylabel(r'Z$\gamma$ fraction of the prediction', color='#b08d00', fontsize=18); tw.tick_params(axis='y', colors='#b08d00')
    axx.legend(fontsize=16, loc='upper left'); axx.set_title(title, fontsize=22, loc='left', pad=34)
for axx in ax.ravel(): hep.cms.label('Preliminary', data=True, lumi=138, ax=axx, fontsize=16, loc=0)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight', dpi=80)
print('saved', OUT)
