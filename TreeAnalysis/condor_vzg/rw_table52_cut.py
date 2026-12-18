"""Rows for the 'choice of control regions' slide table, with min dR(l,gamma) > 0.05 (per-event tree), same definitions as
rw_closure.py: SR data/(B+S) per BDT group, shape chi2 = sum (d - p*D/P)^2 / max(d,1), (data-B)/S in bins 18-19, median rel. weight error."""
import numpy as np, rwt_inputs as R
A = R.T + '/results_rwt/analysis/'
a = R.load(); isd = a['proc'] == 'data'; keep = a['dRlg_min'] > 0.05
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); bx = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19)
dy, zg, sig = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'VZG'
sr = R.REG['SR'](a) & keep
G = [(0, 6), (6, 11), (11, 15), (15, 20)]
for lab, tag, ctag in (('6 regions (v3)', 'dr005', None), ('4 regions (SBlo+SBhi merged)', 'dr005_sbmerge', None), ('4 regions, DY grouping C', 'dr005_sbmerge_dyC', None),
                       ('6 regions + Zg BDT-shape corr.', 'dr005', 'weights6cutC.npz'), ('4 regions + Zg BDT-shape corr.', 'dr005_sbmerge', 'weights6cutC_dr005_sbmerge.npz'), ('4 regions C + Zg BDT-shape corr.', 'dr005_sbmerge_dyC', 'weights6cutC_dr005_sbmerge_dyC.npz')):
    W = np.load(A + f'weights6cut_{tag}.npz'); w = a['w'].astype(float); w[dy] *= W['wdy'][ix[dy]]; w[zg] *= W['wzg'][ix[zg]]
    if ctag: w[zg] *= np.load(A + ctag)['m'][bx[zg]]
    d = np.bincount(bx[sr & isd], minlength=20).astype(float); p = np.bincount(bx[sr & ~isd], w[sr & ~isd], 20); s = np.bincount(bx[sr & sig], w[sr & sig], 20)
    sh = p * d.sum() / p.sum(); chi = np.sum((d - sh)**2 / np.maximum(d, 1))
    ex = (d[18:].sum() - (p[18:].sum() - s[18:].sum())) / s[18:].sum()
    edy = np.median(W['edy'] / W['wdy']); u = np.unique(np.round(W['wzg'], 8), return_index=True)[1]; ezg = np.median((W['ezg'] / W['wzg'])[u])
    print(f'{lab:32s} chi2/ndf {W["chi2"]:.0f}/{int(W["ndf"])}  a_F {W["a"][0]:.2f}  ' + ' '.join(f'{d[x:y].sum()/p[x:y].sum():.2f}' for x, y in G)
          + f'  shape {chi:.0f}  excess18-19 {ex:.2f}  err DY/Zg {100*edy:.1f} / {100*ezg:.0f}%')
