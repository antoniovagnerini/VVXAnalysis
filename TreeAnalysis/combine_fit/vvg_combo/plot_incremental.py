"""Plot expected/observed significance and mu vs cumulative lnN->shape steps for wp90 and wp80."""
import re, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
hep.style.use('CMS')
def read(fn):
    rows = []
    for l in open(fn):
        m = re.match(r'(\d+)\s+(.+?)\s+exp\s+([\d.]+)\s+obs\s+([\d.]+)\s+mu\s+\+?([-\d.]+)\s+-([\d.]+)/\+([\d.]+)', l)
        rows.append((m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(7))))
    return rows
A = read('vzg_allshape_wp90/incremental.txt'); B = read('vzg_allshape_wp80/incremental.txt')
x = np.arange(len(A)); labs = [r[0] for r in A]
fig, axs = plt.subplots(1, 2, figsize=(20, 8))
for rows, c, lab, dx in ((A, '#1f77b4', 'MVA wp90 (SR)', -0.08), (B, '#d62728', 'MVA wp80', 0.08)):
    axs[0].plot(x + dx, [r[2] for r in rows], 'o-', color=c, label=f'{lab}, observed')
    axs[0].plot(x + dx, [r[1] for r in rows], 's--', mfc='none', color=c, label=f'{lab}, expected')
    axs[1].errorbar(x + dx, [r[3] for r in rows], yerr=[[r[4] for r in rows], [r[5] for r in rows]], fmt='o', color=c, label=lab)
axs[0].set_ylabel('significance [$\\sigma$]'); axs[0].set_ylim(0, 7.5)
axs[1].set_ylabel('$\\mu_{\\rm obs}$'); axs[1].axhline(1, color='gray', ls=':'); axs[1].set_ylim(0, 6.5)
for ax in axs:
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=50, ha='right', fontsize=15)
    ax.legend(fontsize=14, loc='upper right'); hep.cms.label('Internal', data=True, lumi=137.6, ax=ax, fontsize=16)
plt.tight_layout(); plt.savefig(sys.argv[1] + '.pdf'); plt.savefig(sys.argv[1] + '.png', dpi=100)
