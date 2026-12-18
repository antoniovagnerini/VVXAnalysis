"""Plot round-1 fake factor vs photon pT in fixed-MVA BDT ranges, data vs MC, EB/EE."""
import pickle, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
hep.style.use('CMS')
base, out = sys.argv[1], sys.argv[2]
res = pickle.load(open(f'{base}/ff_r1_res.pkl', 'rb'))
ptE = np.array([20, 30, 40, 60, 100, 500.]); x = np.array([25, 35, 50, 80, 150.]); xe = [x - ptE[:-1], ptE[1:] - x]
fig, axs = plt.subplots(1, 2, figsize=(16, 7))
cols = {'lo': '#1f77b4', 'mid': '#2ca02c', 'hi': '#d62728'}
labs = {'lo': 'BDT$_{\\rm ref}<0.33$', 'mid': '0.33–0.67', 'hi': '$>0.67$'}
for ax, det in zip(axs, ('EB', 'EE')):
    for i, rg in enumerate(('lo', 'mid', 'hi')):
        r = res[('L', det, rg)]; dx = (i - 1) * 0.04
        yd, ed = r['ffd'], r['effd']; ym, em = r['ffm'], r['effm']
        okd = yd > 0; okm = ym > 0
        ax.errorbar(x[okd] * (1 + dx), yd[okd], yerr=np.minimum(ed[okd], yd[okd] * 0.999), xerr=None, fmt='o', color=cols[rg], label=f'data, {labs[rg]}')
        ax.errorbar(x[okm] * (1 + dx), ym[okm], yerr=np.minimum(em[okm], ym[okm] * 0.999), fmt='s', mfc='none', color=cols[rg], label=f'MC, {labs[rg]}')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(5e-4, 300); ax.set_xlim(18, 520)
    ax.set_xlabel('photon $p_{\\rm T}$ [GeV]'); ax.set_ylabel('fake factor  T / L')
    ax.text(0.04, 0.93, 'barrel' if det == 'EB' else 'endcap', transform=ax.transAxes, fontsize=20)
    ax.legend(fontsize=12, ncol=2, loc='upper right')
    hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=16)
plt.tight_layout(); plt.savefig(out + '.pdf'); plt.savefig(out + '.png', dpi=110)
