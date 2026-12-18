"""v3 version (min dR(l,gamma) > 0.05, weights6cut_dr005.npz): wp80 sidebands and VR from the per-event rwTree with the cut,
CR2P_1F from the fills (cut neglected there, as in the v3 fit). Output names vzg_rw6v3_*.
Slide plots for the 6-region DY/Zgamma reweighting (CMS style, AN-25-026 colours):
 - <out>/vzg_rw6v3_composition.pdf : DY / Zgamma / ttbar fractions in the 6 fit regions and the validation region (new weights)
 - <out>/vzg_rw6v3_wdy.pdf, vzg_rw6v3_wzg.pdf : fitted weights vs reco pT(Z), one colour per n_jets
 - <out>/vzg_rw6v3_w2d.pdf, vzg_rw6v3_lego.pdf : the same as 2D maps (pT(Z) x n_jets) and lego plots
usage: python3 rw6_slide_plots.py <outdir>"""
import sys, io, contextlib, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, mplhep as hep
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
hep.style.use(hep.style.CMS)
out = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else 'dr005'; MERGE = 'sbmerge' in TAG
PFX = 'vzg_rw4v3_' if MERGE else 'vzg_rw6v3_'; NFIT = 4 if MERGE else 6
import rwt_inputs as R
W = np.load(R.T + f'/results_rwt/analysis/weights6cut_{TAG}.npz'); aF = float(W['a'][0])
def merge(a):
    a = a.reshape(a.shape[:-1] + (11, 4))
    a = np.concatenate([a[..., :9, :], a[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return a.reshape(a.shape[:-2] + (40,))
PT = np.array([0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 650.])
COL = {'DY': '#3399ff', 'ZG': '#ffcc00', 'TT': '#0000ff'}
LAB = {'DY': 'Drell-Yan', 'ZG': r'Z$\gamma$', 'TT': r't$\bar{t}\to2\ell2\nu$'}
def label(ax, right=r'138 fb$^{-1}$ (13 TeV)'):
    hep.cms.text('Internal', ax=ax, fontsize=20); ax.text(1.0, 1.005, right, transform=ax.transAxes, ha='right', va='bottom', fontsize=17)

# ---------------- composition ----------------
with contextlib.redirect_stdout(io.StringIO()):
    H = L.load()
REG = [('F', 'SR', 'on', r'CR2P_1F, $m_{\ell\ell}\geq80$'), ('F', 'SR', 'off', r'CR2P_1F, $m_{\ell\ell}<80$'),
       ('T', 'SBlo', 'on', r'wp80 SBlo, $m_{\ell\ell}\geq80$'), ('T', 'SBlo', 'off', r'wp80 SBlo, $m_{\ell\ell}<80$'),
       ('T', 'SBhi', 'on', r'wp80 SBhi, $m_{\ell\ell}\geq80$'), ('T', 'SBhi', 'off', r'wp80 SBhi, $m_{\ell\ell}<80$'),
       ] if not MERGE else [('F', 'SR', 'on', r'CR2P_1F, $m_{\ell\ell}\geq80$'), ('F', 'SR', 'off', r'CR2P_1F, $m_{\ell\ell}<80$'),
       ('T', 'SB', 'on', r'wp80 SBlo+SBhi, $m_{\ell\ell}\geq80$'), ('T', 'SB', 'off', r'wp80 SBlo+SBhi, $m_{\ell\ell}<80$'),
       ]
REG += [('B', 'SR', 'on', r'VR (band), $m_{\ell\ell}\geq80$'), ('B', 'SR', 'off', r'VR (band), $m_{\ell\ell}<80$')]
rows = []
A = R.load(); AIX = np.where(A['idx'] >= 40, A['idx'] - 4, A['idx']); AW = A['w'].astype(float); KEEP = A['dRlg_min'] > 0.05
CAT = {'T': 0, 'B': 1}; RG = {'SBlo': [0], 'SR': [1], 'SBhi': [2], 'SB': [0, 2]}
for c, r, z, lab in REG:
    if c == 'F':
        g = lambda p: merge(H[(c, r, z, 'w0')][p][0].sum(axis=0))
    else:
        sel = (A['cat'] == CAT[c]) & np.isin(A['reg'], RG[r]) & ((A['mll'] >= 80) if z == 'on' else (A['mll'] < 80)) & KEEP
        g = lambda p, sel=sel: np.bincount(AIX[sel & (A['proc'] == p)], AW[sel & (A['proc'] == p)], 40)
    dy = (g('DY') * W['wdy']).sum() * (aF if c == 'F' else 1.0); zg = (g('ZG') * W['wzg']).sum(); tt = g('TT').sum(); sg = g('VZG').sum()
    tot = dy + zg + tt
    rows.append((lab, dy / tot, zg / tot, tt / tot, sg / (tot + sg), g('data').sum(), tot))
    print(f'{lab:40s} DY {100*dy/tot:5.1f}%  ZG {100*zg/tot:5.1f}%  TT {100*tt/tot:5.1f}%  VZG {100*sg/(tot+sg):.2f}%  data {g("data").sum():8.0f}  pred {tot+sg:9.1f}')
fig, ax = plt.subplots(figsize=(12, 7.5))
y = np.arange(len(rows))[::-1].astype(float); y[:NFIT] += 0.6        # gap between fit regions and VR
left = np.zeros(len(rows))
for k, i in (('DY', 1), ('ZG', 2), ('TT', 3)):
    v = np.array([rw[i] for rw in rows]); ax.barh(y, v, left=left, color=COL[k], edgecolor='k', lw=0.6, label=LAB[k], height=0.75)
    for yy, l, vv in zip(y, left, v):
        if vv > 0.06: ax.text(l + vv / 2, yy, f'{100*vv:.0f}%', ha='center', va='center', fontsize=14, color='white' if k != 'ZG' else 'k')
    left += v
ax.set_yticks(y); ax.set_yticklabels([rw[0] for rw in rows], fontsize=15)
for yy, rw in zip(y, rows): ax.text(1.01, yy, f'{rw[5]:.0f}', va='center', fontsize=13)
ax.text(1.01, y[0] + 0.65, 'data', fontsize=13, va='center')
ax.axhline((y[NFIT - 1] + y[NFIT]) / 2, color='grey', ls='--', lw=1)
ax.text(0.5, y[0] + 0.62, f'fit regions ({NFIT})', ha='center', fontsize=14, color='#b35900')
ax.text(0.5, y[NFIT] + 0.62, 'validation region (not in the fit)', ha='center', fontsize=14, color='#1b7a1b')
ax.set_xlim(0, 1); ax.set_xlabel(('background fraction (' + ('4-region' if MERGE else 'v3') + r' weights, $\Delta R(\ell,\gamma)>0.05$)')); ax.set_ylim(y[-1] - 0.6, y[0] + 1.0)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=16)
ax.minorticks_off(); ax.tick_params(axis='y', length=0)
ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Internal}$', transform=ax.transAxes, ha='left', va='bottom', fontsize=22)
ax.text(1.0, 1.005, r'138 fb$^{-1}$ (13 TeV)', transform=ax.transAxes, ha='right', va='bottom', fontsize=17)
fig.tight_layout(); fig.savefig(f'{out}/{PFX}composition.pdf'); fig.savefig(f'{out}/{PFX}composition.png', dpi=100); plt.close(fig)

# ---------------- weights vs pT(Z) ----------------
NJC = ['#5790fc', '#f89c20', '#e42536', '#964a8b']
NJL = [r'$n_{\rm jets}=2$', r'$n_{\rm jets}=3$', r'$n_{\rm jets}=4$', r'$n_{\rm jets}\geq5$']
cen = 0.5 * (PT[1:] + PT[:-1]); hw = 0.5 * (PT[1:] - PT[:-1])
def wplot(w, e, name, title, groups=False):
    w, e = w.reshape(10, 4), e.reshape(10, 4)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    if groups == 'dyC':                                              # DY: 2/3 jets per bin, 4 and >=5 jets one weight per pT(Z) group
        for j in range(2):
            off = (j - 0.5) * 0.06 * hw
            ax.errorbar(cen + off, w[:, j], yerr=e[:, j], xerr=hw, fmt='o', ms=7, color=NJC[j], label=NJL[j], lw=1.6)
        for j in (2, 3):
            for a, b in ((0, 3), (3, 6), (6, 10)):
                x0, x1 = PT[a], PT[b]; v, ev = w[a, j], e[a, j]
                ax.fill_between([x0, x1], v - ev, v + ev, color=NJC[j], alpha=0.25, lw=0)
                ax.plot([x0, x1], [v, v], color=NJC[j], lw=2.2, label=NJL[j] + ' (grouped)' if a == 0 else None)
    elif not groups:
        for j in range(4):
            off = (j - 1.5) * 0.05 * hw
            ax.errorbar(cen + off, w[:, j], yerr=e[:, j], xerr=hw, fmt='o', ms=7, color=NJC[j], label=NJL[j], capsize=0, lw=1.6)
    else:
        for j in range(2):
            off = (j - 0.5) * 0.06 * hw
            ax.errorbar(cen + off, w[:, j], yerr=e[:, j], xerr=hw, fmt='o', ms=7, color=NJC[j], label=NJL[j], lw=1.6)
        for a, b in ((0, 3), (3, 6), (6, 10)):                       # >=4 jets: one weight per pT(Z) group
            x0, x1 = PT[a], PT[b]; v, ev = w[a, 2], e[a, 2]
            ax.fill_between([x0, x1], v - ev, v + ev, color=NJC[2], alpha=0.25, lw=0)
            ax.plot([x0, x1], [v, v], color=NJC[2], lw=2.2, label=r'$n_{\rm jets}\geq4$ (grouped)' if a == 0 else None)
    ax.axhline(1, color='k', ls='--', lw=1)
    ax.set_xscale('log'); ax.set_xlim(10, 650); ax.set_xticks([10, 25, 50, 100, 200, 300, 650]); ax.set_xticklabels(['10', '25', '50', '100', '200', '300', '650'])
    ax.text(0.02, 0.045, '0-25 GeV bin drawn from 10 GeV (log scale)', transform=ax.transAxes, fontsize=12, color='grey')
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]'); ax.set_ylabel(f'{title} weight')
    ax.set_ylim(0, 3.2 if groups is True else 4.0)
    ax.legend(loc='upper left', frameon=False, fontsize=16, ncol=2)
    label(ax); fig.tight_layout(); fig.savefig(f'{out}/{name}.pdf'); fig.savefig(f'{out}/{name}.png', dpi=100); plt.close(fig)
wplot(W['wdy'], W['edy'], PFX + 'wdy', 'Drell-Yan', groups='dyC' if 'dyC' in TAG else False)
wplot(W['wzg'], W['ezg'], PFX + 'wzg', r'Z$\gamma$', groups=True)

# ---------------- 2D maps and lego plots ----------------
from matplotlib import cm, colors
fig, axs = plt.subplots(1, 2, figsize=(18, 7.5))
norm = colors.Normalize(0.4, 3.1); cmap = cm.get_cmap('viridis')
for ax, k, t in zip(axs, ('dy', 'zg'), ('Drell-Yan', r'Z$\gamma$')):
    w, e = W['w' + k].reshape(10, 4), W['e' + k].reshape(10, 4)
    im = ax.pcolormesh(np.arange(11), np.arange(5), w.T, cmap=cmap, norm=norm, edgecolors='w', linewidth=0.5)
    for i in range(10):
        for j in range(4):
            ax.text(i + 0.5, j + 0.5, f'{w[i, j]:.2f}\n±{e[i, j]:.2f}', ha='center', va='center', fontsize=10.5,
                    color='w' if w[i, j] < 1.9 else 'k')
    ax.set_xticks(np.arange(11)); ax.set_xticklabels([f'{p:.0f}' for p in PT], fontsize=13)
    ax.set_yticks(np.arange(4) + 0.5); ax.set_yticklabels(['2', '3', '4', r'$\geq$5']); ax.minorticks_off()
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]'); ax.set_ylabel(r'$n_{\rm jets}$')
    ax.text(0.99, 1.08, f'{t} weights', transform=ax.transAxes, ha='right', fontsize=18)
    hep.cms.text('Internal', ax=ax, fontsize=18)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label('weight')
fig.savefig(f'{out}/{PFX}w2d.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{PFX}w2d.png', dpi=90, bbox_inches='tight'); plt.close(fig)

fig = plt.figure(figsize=(18, 8))
for n, (k, t) in enumerate((('dy', 'Drell-Yan'), ('zg', r'Z$\gamma$'))):
    ax = fig.add_subplot(1, 2, n + 1, projection='3d')
    w = W['w' + k].reshape(10, 4)
    X, Y = np.meshgrid(np.arange(10), np.arange(4), indexing='ij')
    ax.bar3d(X.ravel(), Y.ravel(), np.zeros(40), 0.8, 0.8, w.ravel(), color=cmap(norm(w.ravel())), edgecolor='k', linewidth=0.3, shade=True)
    ax.set_xticks(np.arange(10) + 0.4); ax.set_xticklabels([f'{a:.0f}-{b:.0f}' for a, b in zip(PT[:-1], PT[1:])], fontsize=9, rotation=0)
    ax.set_yticks(np.arange(4) + 0.4); ax.set_yticklabels(['2', '3', '4', r'$\geq$5'], fontsize=12)
    ax.set_xlabel(r'reco $p_{\rm T}^{\rm Z}$ [GeV]', fontsize=14, labelpad=14); ax.set_ylabel(r'$n_{\rm jets}$', fontsize=14)
    ax.set_zlabel('weight', fontsize=14); ax.set_zlim(0, 3.2); ax.tick_params(axis='z', labelsize=11)
    ax.view_init(elev=28, azim=-55)
    ax.set_title(r'$\bf{CMS}$ $\it{Internal}$' + f'          {t} weights', fontsize=17, loc='left')
sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
cb = fig.colorbar(sm, ax=fig.axes, fraction=0.02, pad=0.03); cb.set_label('weight')
fig.savefig(f'{out}/{PFX}lego.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{PFX}lego.png', dpi=90, bbox_inches='tight'); plt.close(fig)
print('done')
