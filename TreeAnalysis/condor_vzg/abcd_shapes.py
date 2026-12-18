"""Charged isolation and sigma_ietaieta of SR photons (MVA wp90): prompt vs non-prompt MC vs data, unit-normalised.
Usage: python3 abcd_shapes.py results_abcd"""
import pickle, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mplhep as hep
plt.style.use(hep.style.CMS)
base = sys.argv[1]
d = pickle.load(open(f'{base}/abcd_merged.pkl', 'rb'))
def get(var, det, truth, sl=None):
    v = None
    for (a, c, dd, p, t), (vals, _, x, y) in d.items():
        if a != var or c != 'P' or dd != det or t != truth: continue
        v = vals.copy() if v is None else v + vals; xe, ye = x, y
    return v, xe, ye
fig, axs = plt.subplots(1, 2, figsize=(20, 8))
# charged isolation (EB+EE), from chIsoBDT, all BDT scores
ax = axs[0]
for t, lab, st in (('prompt', r'prompt $\gamma$ (MC)', dict(color='#ffcc00', lw=3)), ('fake', r'non-prompt $\gamma$ (MC)', dict(color='#3399ff', lw=3))):
    v = sum(get('chIsoBDT', det, t)[0].sum(1) for det in ('EB', 'EE')); xe = get('chIsoBDT', 'EB', t)[1]
    ax.stairs(v/v.sum()/np.diff(xe), xe, label=f'{lab}', **st)
v = sum(get('chIsoBDT', det, 'data')[0].sum(1) for det in ('EB', 'EE')); xe = get('chIsoBDT', 'EB', 'data')[1]
c = 0.5*(xe[1:] + xe[:-1]); ax.errorbar(c, v/v.sum()/np.diff(xe), yerr=np.sqrt(v)/v.sum()/np.diff(xe), fmt='ko', label='Data')
ax.set_yscale('log'); ax.set_xlabel(r'Photon charged isolation [GeV]'); ax.set_ylabel('Fraction / GeV'); ax.set_xlim(0, 30)
ax.legend(fontsize=17, title=r'SR photons (MVA wp90), all BDT', title_fontsize=17)
hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=18)
# sigma_ietaieta barrel, from sieieChIso
ax = axs[1]
for t, lab, st in (('prompt', r'prompt $\gamma$ (MC)', dict(color='#ffcc00', lw=3)), ('fake', r'non-prompt $\gamma$ (MC)', dict(color='#3399ff', lw=3))):
    v, xe, _ = get('sieieChIso', 'EB', t); v = v.sum(1)
    ax.stairs(v/v.sum(), xe, label=lab, **st)
v, xe, _ = get('sieieChIso', 'EB', 'data'); v = v.sum(1); c = 0.5*(xe[1:] + xe[:-1])
ax.errorbar(c, v/v.sum(), yerr=np.sqrt(v)/v.sum(), fmt='ko', label='Data')
ax.set_xlim(0.004, 0.016); ax.set_xlabel(r'Photon $\sigma_{i\eta i\eta}$ (barrel)'); ax.set_ylabel('Fraction / bin')
ax.legend(fontsize=17, title=r'SR photons (MVA wp90), all BDT', title_fontsize=17)
hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=18)
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(f'{base}/plots/ABCD_isoSieie.{ext}')
