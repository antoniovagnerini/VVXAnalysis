"""Plot data/(B+S) per BDT bin in the wp80 SR for no Z-pT weights, published weights and the new fitted weights."""
import sys, io, contextlib, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT
W = np.load(OUT + 'weights.npz'); H = L.load()
def sr(p, w): return sum(merge(H[('T', 'SR', z, w)][p][0]) for z in ('on', 'off'))
data = sr('data', 'w0').sum(axis=1); oth = (sr('TT', 'w0') + sr('VZG', 'w0')).sum(axis=1)
P = {'no Z-$p_T$ weights': (sr('DY', 'w0') + sr('ZG', 'w0')).sum(axis=1) + oth,
     'published weights': (sr('DY', 'w1') + sr('ZG', 'w1')).sum(axis=1) + oth,
     'new weights (simultaneous fit)': (sr('DY', 'w0')*W['wdy'] + sr('ZG', 'w0')*W['wzg']).sum(axis=1) + oth}
E = np.array(L.BDT); c = 0.5*(E[1:] + E[:-1])
fig, ax = plt.subplots(figsize=(7, 4.2))
for (n, p), col, off in zip(P.items(), ('#999999', '#e07b00', '#0052a0'), (-0.012, 0, 0.012)):
    ax.errorbar(c + off, data/p, yerr=np.sqrt(data)/p, fmt='o', ms=4, color=col, label=n)
ax.axhline(1, color='k', lw=0.8); ax.axvspan(0.67, 1.0, color='0.9', zorder=0)
ax.set_xlabel('BDT score'); ax.set_ylabel('data / (B+S)'); ax.set_ylim(0.7, 1.45); ax.set_xlim(-1, 1)
ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, va='bottom')
ax.text(1.0, 1.01, r'138 fb$^{-1}$ (13 TeV), wp80 SR, pre-fit', transform=ax.transAxes, ha='right', va='bottom')
ax.legend(loc='upper left', frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1] + '.pdf'); fig.savefig(sys.argv[1] + '.png', dpi=110)
