"""6-region DY/Zgamma weight fit with a lepton-photon cleaning cut min dR(l,gamma) > CUT.
wp80 sideband regions from the per-event rwTree (round rwt) with the cut; CR2P_1F (fails wp90) from the round-rw fills
(not in the tree; photons there are ~98% far from the leptons, so the cut is neglected there).
CUT = 0 must reproduce weights6_nosig.npz. Also: closure in SBhi/SBlo/VR/SR with the cut, and SR inputs for the card
(data histogram, per-process per-BDT-bin factors new/old).  usage: python3 rw6cut.py <cut> <tag>"""
import numpy as np, sys
from scipy.optimize import least_squares
import rw_load as L, rwt_inputs as R
CUT = float(sys.argv[1]); TAG = sys.argv[2]
SBS = tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 and sys.argv[3] != '-' else (0, 2)
FLAGS = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else set()
NJ2 = 'nj2' in FLAGS
MERGE = 'merge' in FLAGS   # SBlo + SBhi summed into one sideband region (m_ll split kept)
# DY weight grouping: dyA = 4 and >=5 jets merged per pT(Z) bin; dyB = >=4 jets one weight per pT(Z) group (0-75/75-150/>150, as Zgamma);
#                     dyC = 4 and >=5 jets separately, each one weight per pT(Z) group; dyD = one weight per n_jets; dyE = per n_jets x pT(Z) group   # exactly two jets   # wp80 sidebands used in the fit: 0 = low, 2 = high m_jj
import os
OUT = R.T + '/results_rwt/analysis/' if os.environ.get('VZG_RWT_TAG', 'rwt') == 'rwt' else '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_v5/TreeAnalysis/results_' + os.environ['VZG_RWT_TAG'] + '/analysis/'
os.makedirs(OUT, exist_ok=True)
W6 = np.load(R.T + '/results_rw/rwfit/weights6_nosig.npz'); NB = 40
a = R.load(); isd = a['proc'] == 'data'
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx']); zc = np.where(a['mll'] < 80, 'off', 'on')
keep = a['dRlg_min'] > CUT
if NJ2: keep &= a['nJ'] == 2
def h1(sel, w):
    v = np.bincount(ix[sel], w[sel], NB); e = np.bincount(ix[sel], w[sel]**2, NB); return v, e
wraw = a['w'].astype(float)
REGS = []
for r in ([SBS] if MERGE else SBS):
    for z in ('on', 'off'):
        s = (a['cat'] == 0) & np.isin(a['reg'], r) & (zc == z) & keep
        d = {'data': h1(s & isd, wraw)[0], 'F': False}
        for p in ('DY', 'ZG', 'TT'): d[p], d['v' + p] = h1(s & (a['proc'] == p), wraw)
        REGS.append(d)
H = L.load()
def merge(x):
    x = x.reshape(x.shape[:-1] + (11, 4)); x = np.concatenate([x[..., :9, :], x[..., 9:, :].sum(axis=-2, keepdims=True)], axis=-2)
    return x.reshape(x.shape[:-2] + (40,))
for z in ('on', 'off'):
    k = ('F', 'SR', z, 'w0'); d = {'data': merge(H[k]['data'][0].sum(0)), 'F': True}
    for p in ('DY', 'ZG', 'TT'): d[p], d['v' + p] = merge(H[k][p][0].sum(0)), merge(H[k][p][1].sum(0))
    if NJ2:
        for kk in ('data', 'DY', 'ZG', 'TT', 'vDY', 'vZG', 'vTT'): d[kk] = np.where(np.arange(NB) % 4 == 0, d[kk], 0.)
    REGS.append(d)
GZ = np.zeros(NB, int)
for b in range(NB):
    iz, ij = divmod(b, 4); GZ[b] = iz*2 + ij if ij < 2 else 20 + (0 if iz < 3 else (1 if iz < 6 else 2))
NZ = 23
GD = np.arange(NB)
def pg(iz): return 0 if iz < 3 else (1 if iz < 6 else 2)
if FLAGS & {'dyA', 'dyB', 'dyC', 'dyD', 'dyE'}:
    for b in range(NB):
        iz, ij = divmod(b, 4)
        if 'dyD' in FLAGS: GD[b] = ij                          # one DY weight per n_jets (4 in total)
        elif 'dyE' in FLAGS: GD[b] = 3*ij + pg(iz)             # one DY weight per n_jets x pT(Z) group (12)
        elif ij < 2: GD[b] = iz*2 + ij
        elif 'dyA' in FLAGS: GD[b] = 20 + iz
        elif 'dyB' in FLAGS: GD[b] = 20 + pg(iz)
        else: GD[b] = 20 + 3*(ij - 2) + pg(iz)
_, GD = np.unique(GD, return_inverse=True)
ND = GD.max() + 1
NT = 1 if FLAGS & {'ttN', 'ttF'} else (4 if FLAGS & {'ttJ', 'ttFJ'} else (2 if 'ttFW' in FLAGS else 0))
TT_FONLY = bool(FLAGS & {'ttF', 'ttFJ'})   # ttbar scale applied only in CR2P_1F (fake-photon ttbar), wp80/SR ttbar = simulation    # free ttbar scale: overall (ttN), per n_jets (ttJ), or separately in CR2P_1F and wp80 (ttFW)
GT = np.zeros(NB, int) if NT == 1 else np.arange(NB) % 4
def ttsc(par, F=False):
    if 'ttFW' in FLAGS: return np.full(NB, par[ND+NZ+1] if F else par[ND+NZ+2])
    if TT_FONLY and not F: return np.ones(NB)
    return par[ND+NZ+1:ND+NZ+1+NT][GT] if NT else np.ones(NB)
def resid(par):
    wdy, wzg, aF = par[:ND][GD], par[ND:ND+NZ][GZ], par[ND+NZ]; out = []
    for d in REGS:
        s = aF if d['F'] else 1.
        tt = ttsc(par, d['F']); pr = s*wdy*d['DY'] + wzg*d['ZG'] + tt*d['TT']
        var = np.maximum(d['data'], 1.) + (s*wdy)**2*d['vDY'] + wzg**2*d['vZG'] + tt**2*d['vTT']
        out.append((d['data'] - pr)/np.sqrt(var))
    return np.concatenate(out)
p0 = np.concatenate([np.full(ND, 0.85), np.ones(NZ), [1.], np.ones(NT)])
res = least_squares(resid, p0, bounds=(np.concatenate([np.zeros(ND+NZ), [0.1], np.full(NT, 0.1)]), np.concatenate([np.full(ND+NZ, 5.), [5.], np.full(NT, 5.)])))
par = res.x; J = res.jac; kp = np.abs(J).sum(0) > 0
cov = np.zeros((len(par), len(par))); cov[np.ix_(kp, kp)] = np.linalg.pinv(J[:, kp].T @ J[:, kp]); err = np.sqrt(np.clip(np.diag(cov), 0, None))
wdy, wzg, aF = par[:ND][GD], par[ND:ND+NZ][GZ], par[ND+NZ]; TTS = ttsc(par)   # wp80 value for the per-event (wp80/VR) weights
chi2 = (res.fun**2).sum(); ndf = res.fun.size - kp.sum()
_lab = [f'SB{"merged" if MERGE else r} {z}' for r in ([SBS] if MERGE else SBS) for z in ('on', 'off')] + ['CR2P_1F on', 'CR2P_1F off']
print('per-region chi2/40: ' + ', '.join(f'{l} {np.sum(res.fun[i*NB:(i+1)*NB]**2):.1f}' for i, l in enumerate(_lab)))
print(f'cut dR(l,g) > {CUT}: chi2/ndf {chi2:.1f}/{ndf}   a_F {aF:.3f} +- {err[ND+NZ]:.3f}   max|wDY-w6| {np.max(np.abs(wdy-W6["wdy"])):.3f}  max|wZG-w6| {np.max(np.abs(wzg-W6["wzg"])):.3f}')
if NT: print('ttbar scale' + (' (n_jets 2/3/4/>=5)' if NT == 4 else (' (CR2P_1F / wp80)' if NT == 2 else '')) + ': ' + '  '.join(f'{par[ND+NZ+1+i]:.3f} +- {err[ND+NZ+1+i]:.3f}' for i in range(NT)))
print('mean weights by n_jets (2/3/4/>=5):  DY ' + ' '.join(f'{wdy.reshape(10,4)[:, j].mean():.2f}' for j in range(4)) +
      '   Zgamma ' + ' '.join(f'{wzg.reshape(10,4)[:, j].mean():.2f}' for j in range(4)) + '   (6-region: DY ' +
      ' '.join(f'{W6["wdy"].reshape(10,4)[:, j].mean():.2f}' for j in range(4)) + ', Zgamma ' + ' '.join(f'{W6["wzg"].reshape(10,4)[:, j].mean():.2f}' for j in range(4)) + ')')
def evw(wd, wz, ts=None):
    w = wraw.copy(); dy, zg, tt = a['proc'] == 'DY', a['proc'] == 'ZG', a['proc'] == 'TT'; w[dy] *= wd[ix[dy]]; w[zg] *= wz[ix[zg]]
    if ts is not None: w[tt] *= ts[ix[tt]]
    return w
w_old, w_new = evw(W6['wdy'], W6['wzg']), evw(wdy, wzg, TTS if NT else None)
print('closure  shape chi2/19, data/MC (MC normalised) in BDT 0-5 / 6-10 / 11-14 / 15-19  [absolute data/MC]')
for rn, rf in R.REG.items():
    s0 = rf(a); row = []
    for lab, s, w in (('no cut, old w', s0, w_old), (f'cut, new w', s0 & keep, w_new)):
        ch, g = R.bdt_shape(a, s, w); row.append(f'{ch:5.1f}  ' + ' '.join(f'{x:.3f}' for x in g) + f'  [{s[isd].sum()/w[s & ~isd].sum():.3f}]')
    print(f'  {rn:5s} no cut: {row[0]}    cut: {row[1]}')
s = R.REG['SR'](a); bins = np.clip(np.digitize(a['bdt'], R.EDGES) - 1, 0, 19); sig = a['proc'] == 'VZG'
for lab, ss, w in (('no cut', s, w_old), ('cut', s & keep, w_new)):
    t = bins >= 15; d = (ss & isd & t).sum(); b = w[ss & ~isd & ~sig & t].sum(); sg = w[ss & sig & t].sum()
    print(f'  SR bins 15-19 {lab:6s}: data {d}  B {b:.1f}  S {sg:.1f}  (data-B)/S {(d-b)/sg:.2f}   all bins: data {(ss&isd).sum()}  B {w[ss&~isd&~sig].sum():.1f}  S {w[ss&sig].sum():.1f}')
out = {'wdy': wdy, 'wzg': wzg, 'a': np.array([aF]), 'ftt': TTS, 'ett': err[ND+NZ+1:ND+NZ+1+NT], 'edy': err[:ND][GD], 'ezg': err[ND:ND+NZ][GZ], 'chi2': chi2, 'ndf': ndf}
out['data_SR'] = np.histogram(a['bdt'][s & keep & isd], R.EDGES)[0].astype(float)
for p in ('VZG', 'TT', 'ZG', 'DY'):
    sp = s & (a['proc'] == p)
    o = np.histogram(a['bdt'][sp], R.EDGES, weights=w_old[sp])[0]; n = np.histogram(a['bdt'][sp & keep], R.EDGES, weights=w_new[sp & keep])[0]
    out['R_' + p] = np.where(o > 0, n / np.where(o > 0, o, 1), 1.); out['old_' + p] = o
    print(f'  card factor {p:3s}: total {n.sum()/o.sum():.3f}   bins 0-5 {n[:6].sum()/o[:6].sum():.3f}  6-14 {n[6:15].sum()/o[6:15].sum():.3f}  15-19 {n[15:].sum()/o[15:].sum():.3f}')
np.savez(OUT + f'weights6cut_{TAG}.npz', **out)
