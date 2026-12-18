"""Validation plots for the three VZgamma strategies (no SR data at high BDT used):
  v0 = wp90 photon, published Z-pT weights;  v1 = wp80 photon, published weights;  v2 = wp80 photon, 6-region 2D weights.
Input: RWV_<var>_<cat>_<reg>_<zc>_<w0|w1> fills (var x (Z pT, n_jets) index) from wt_rw results_rwv.
Regions: band (photon wp90 && !wp80, 50<m_jj<120) = part of the v0 SR removed in v1, v2 validation (not in the fit);
CRZON_FSRT-like (m_ll>85, m_llgamma<100 or dR(l,gamma)<0.4, m_jj window): v0 with wp90, v1/v2 with wp80 photons;
plus regions not in the v2 fit (band and fails-wp90 m_jj sidebands) and the v2 fit regions (sanity).
Band DY fake scale is not fitted in v2 (a_B = 1). Uncertainty band: MC statistics only.
Usage: python3 rwv_plots.py <outdir>"""
import sys, os, io, contextlib, numpy as np, uproot, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
with contextlib.redirect_stdout(io.StringIO()):
    from rw_load import PROCS
    from rw_fit import merge, OUT
hep.style.use(hep.style.CMS)
BASE = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwv/Run2/VZGAnalyzer_SR2P/'
W = np.load(OUT + 'weights6_nosig.npz'); aF = float(W['a'][0])
F = {p: uproot.open(BASE + fn + '.root') for p, fn in PROCS.items()}
KEYS = {p: set(F[p].keys(cycle=False)) for p in F}
VARS = {'ptVZG': r'$p_{\rm T}(\ell\ell jj\gamma)$ [GeV]', 'nJets': 'number of jets', 'ptG': r'photon $p_{\rm T}$ [GeV]',
        'BDT': 'BDT score', 'phMVA': 'photon ID MVA', 'dRlg': r'min $\Delta R(\ell,\gamma)$', 'mllg': r'$m_{\ell\ell\gamma}$ [GeV]',
        'dPhiZG': r'$\Delta\phi$(Z,$\gamma$)', 'mjj': r'$m_{jj}$ [GeV]', 'ptZ': r'$p_{\rm T}^{\rm Z}$ [GeV]',
        'qgJ1': 'jet 1 DeepJet q/(q+g)', 'qgJ2': 'jet 2 DeepJet q/(q+g)'}
BKG = [('TT', r't$\bar{t}$', '#0000ff'), ('ZG', r'Z$\gamma$', '#ffcc00'), ('DY', 'Drell-Yan', '#3399ff')]
def h2(p, var, cat, reg, zc, wt):
    k = f'RWV_{var}_{cat}_{reg}_{zc}_{wt}'
    if k not in KEYS[p]: return None
    h = F[p][k]; return h.values(), h.variances(), h.axes[0].edges()
def proj(var, cats, reg, zcs, ver):
    """per-process 1D (values, variances) for a version; ver in v0/v1 (published) or v2 (new)."""
    out, edges = {}, None
    for p in PROCS:
        v = e = 0.
        for c in cats:
            for z in zcs:
                wt = 'w1' if ver in ('v0', 'v1') else 'w0'
                r = h2(p, var, c, reg, z, wt)
                if r is None: continue
                vals, vrs, edges = r
                if ver == 'v2' and p in ('DY', 'ZG'):
                    w = W['wdy'] if p == 'DY' else W['wzg']
                    if p == 'DY' and c == 'F': w = aF*w
                    vals, vrs = merge(vals) @ w, merge(vrs) @ (w*w)
                else:
                    vals, vrs = vals.sum(1), vrs.sum(1)
                v = v + vals; e = e + vrs
        out[p] = (np.asarray(v, float), np.asarray(e, float))
    return out, edges
def chi2(o):
    d = o['data'][0]; mc = sum(o[p][0] for p in ('DY', 'ZG', 'TT', 'VZG')); vm = sum(o[p][1] for p in ('DY', 'ZG', 'TT', 'VZG'))
    m = (d + mc) > 0
    c = np.sum((d - mc)[m]**2/(np.maximum(d, 1) + vm)[m])
    k = d.sum()/mc.sum(); cs = np.sum((d - k*mc)[m]**2/(np.maximum(d, 1) + k*k*vm)[m])
    return d.sum()/mc.sum(), c, cs, int(m.sum())
REGIONS = {   # name: (title, [(version label, version, cats)], reg, zcs)
 'band':     ('band: wp90$\\wedge\\neg$wp80, $50<m_{jj}<120$', [('v0 = v1 (published)', 'v1', 'B'), ('v2 (6-region weights)', 'v2', 'B')], 'SR', ('on', 'off')),
 'fsrt':     ('CRZON\\_FSRT: $m_{\\ell\\ell}>85$, ($m_{\\ell\\ell\\gamma}<100$ or $\\Delta R(\\ell,\\gamma)<0.4$), $50<m_{jj}<120$', [('v0 (wp90, published)', 'v0', 'TB'), ('v1 (wp80, published)', 'v1', 'T'), ('v2 (wp80, 6-region)', 'v2', 'T')], 'SR', ('fsrt',)),
 'bandSB':   ('band, $m_{jj}$ sidebands (not in v2 fit)', [('published', 'v1', 'B'), ('v2', 'v2', 'B')], None, ('on', 'off')),
 'failSB':   ('fails wp90, $m_{jj}$ sidebands (not in v2 fit)', [('published', 'v1', 'F'), ('v2', 'v2', 'F')], None, ('on', 'off')),
 'fitSB':    ('wp80, $m_{jj}$ sidebands (v2 fit region)', [('published', 'v1', 'T'), ('v2', 'v2', 'T')], None, ('on', 'off')),
 'zoff':     ('Z$\\gamma$ VR (CRZOFF-like): $60<m_{\\ell\\ell}<80$, $50<m_{jj}<120$ (not in v2 fit)', [('v0 (wp90, published)', 'v0', 'TB'), ('v1 (wp80, published)', 'v1', 'T'), ('v2 (wp80, 6-region)', 'v2', 'T')], 'SR', ('off',)),
 'zoffB':    ('Z$\\gamma$ VR, band: wp90$\\wedge\\neg$wp80, $60<m_{\\ell\\ell}<80$, $30<m_{jj}<200$ (not in v2 fit)', [('v0 = v1 (published)', 'v1', 'B'), ('v2 (6-region weights)', 'v2', 'B')], ['SBlo', 'SR', 'SBhi'], ('off',)),
 'fitCR2P1F':('fails wp90, $50<m_{jj}<120$ (CR2P\\_1F, v2 fit region)', [('published', 'v1', 'F'), ('v2', 'v2', 'F')], 'SR', ('on', 'off')),
}
def get(rname, var, ver, cats):
    t, vs, reg, zcs = REGIONS[rname]
    regs = reg if isinstance(reg, list) else ([reg] if reg else ['SBlo', 'SBhi'])
    tot, edges = None, None
    for r in regs:
        o, e = proj(var, cats, r, zcs, ver)
        if e is None: continue
        edges = e
        tot = o if tot is None else {p: (tot[p][0] + o[p][0], tot[p][1] + o[p][1]) for p in o}
    return tot, edges
outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
summary = []
ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else None
for rname, (title, vers, reg, zcs) in REGIONS.items():
    if ONLY and rname not in ONLY: continue
    for var, xl in VARS.items():
        n = len(vers)
        fig, axs = plt.subplots(2, n, figsize=(6.2*n, 6.6), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05, 'wspace': 0.25}, squeeze=False)
        ymax = 0
        for j, (vl, ver, cats) in enumerate(vers):
            o, e = get(rname, var, ver, cats)
            if o is None: continue
            ax, rx = axs[0, j], axs[1, j]
            hep.histplot([o[p][0] for p, _, _ in BKG], e, stack=True, histtype='fill', color=[c for _, _, c in BKG], label=[l for _, l, _ in BKG], ax=ax)
            mc = sum(o[p][0] for p, _, _ in BKG)
            ax.stairs(mc + o['VZG'][0], e, color='#ff0000', lw=1.5, label=r'+ VZ$\gamma$ ($\mu$=1)')
            tot = mc + o['VZG'][0]; vm = sum(o[p][1] for p in ('DY', 'ZG', 'TT', 'VZG'))
            ax.stairs(tot + np.sqrt(vm), e, baseline=tot - np.sqrt(vm), fill=True, color='none', hatch='////', edgecolor='0.4', lw=0, label='MC stat.')
            c = 0.5*(e[1:] + e[:-1]); d = o['data'][0]
            ax.errorbar(c, d, yerr=np.sqrt(d), fmt='ko', ms=4, label='data')
            r = np.divide(d, tot, out=np.ones_like(d), where=tot > 0)
            rx.errorbar(c, r, yerr=np.divide(np.sqrt(d), tot, out=np.zeros_like(d), where=tot > 0), fmt='ko', ms=4)
            rel = np.divide(np.sqrt(vm), tot, out=np.zeros_like(d), where=tot > 0)
            rx.stairs(1 + rel, e, baseline=1 - rel, fill=True, color='0.8')
            rx.axhline(1, color='k', lw=0.8); rx.set_ylim(0.5, 1.5); rx.set_xlabel(xl, fontsize=14); rx.set_ylabel('data/MC', fontsize=13)
            nrm, ch, chs, nb = chi2(o)
            ax.set_title(f'{vl}\ndata/MC {nrm:.2f}, $\\chi^2$/nbins {ch:.0f}/{nb} (shape {chs:.0f})', fontsize=12, pad=18)
            ymax = max(ymax, max(d.max(), tot.max()))
            ax.set_ylabel('events / bin', fontsize=14); ax.tick_params(labelsize=11); rx.tick_params(labelsize=11)
            if var in ('ptVZG', 'ptG', 'ptZ', 'mllg'): ax.set_yscale('log')
            summary.append((rname, var, ver, vl, nrm, ch, chs, nb))
        for j in range(n):
            if axs[0, j].get_yscale() == 'log': axs[0, j].set_ylim(max(0.5, 1e-3*ymax), ymax*80)
            else: axs[0, j].set_ylim(0, ymax*1.6)
            axs[0, j].set_xticklabels([])
        axs[0, 0].legend(fontsize=10, ncol=2, loc='upper right')
        for j in range(n): hep.cms.label('Internal' if j == 0 else '', data=True, lumi=138, ax=axs[0, j], fontsize=13, loc=2) if j == 0 else axs[0, j].text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=axs[0, j].transAxes, ha='right', va='bottom', fontsize=11)
        if var == 'mllg':
            for j in range(n): axs[0, j].set_xlim(60, 300); axs[1, j].set_xlim(60, 300)
        fig.suptitle(title, fontsize=15, y=1.06)
        fig.savefig(f'{outdir}/{rname}_{var}.pdf', bbox_inches='tight'); fig.savefig(f'{outdir}/{rname}_{var}.png', dpi=90, bbox_inches='tight'); plt.close(fig)
with open(f'{outdir}/summary.txt', 'w') as f:
    f.write('%-10s %-7s %-4s %-24s %7s %8s %8s %5s\n' % ('region', 'var', 'ver', 'label', 'dat/MC', 'chi2', 'chi2sh', 'nbins'))
    for s in summary: f.write('%-10s %-7s %-4s %-24s %7.3f %8.1f %8.1f %5d\n' % s)
print(open(f'{outdir}/summary.txt').read())
