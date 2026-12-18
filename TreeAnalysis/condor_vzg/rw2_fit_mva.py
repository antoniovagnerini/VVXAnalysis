"""Round-2 weight fit with a photon-MVA dimension (factorised):
    pred = wDY[idx] * sDY[m] * DY + wZG[idx] * sZG[m] * ZG + TT        (TT fixed, no signal in the model)
idx = (reco Z pT x n_jets) as in rw_fit.py (Z gamma >=4 jets in 3 Z-pT groups); m = photon-MVA slice (barrel/endcap).
The per-category scale a_c of rw_fit.py is absorbed in sDY (the MVA slices of the three photon categories are disjoint).
References: sDY = sZG = 1 in the barrel slice MVA > 0.9. sZG shared over the B slices and over the F slices (little Z gamma there).
Fit regions: the 16 CRs (all but the wp80 SR), BDT-summed, Poisson likelihood. Output: rwfit/weights_mva_nosig.npz"""
import numpy as np, io, contextlib, os
from scipy.optimize import minimize
os.environ['VZG_RW_SIG'] = '0'
with contextlib.redirect_stdout(io.StringIO()):
    import rw_load as L
    from rw_fit import merge, OUT, GZ, NZ
import rw2_load as L2
S = L2.load()
NB = 40
regs = [(c, r, z) for c in 'TBF' for r in ('SBlo', 'SR', 'SBhi') for z in ('on', 'off') if (c, r) != ('T', 'SR')]
SL = sorted({k[1] for k in S if k[0] == 'RWM'})
cells = []                                           # (region, slice, data[40], DY[40], ZG[40], TT[40])
for r in regs:
    for m in SL:
        k = ('RWM', m, r[0], r[1], r[2], 'w0')
        if k not in S: continue
        g = lambda p: merge(S[k][p][0].sum(0))
        if g('data').sum() + g('DY').sum() + g('ZG').sum() <= 0: continue
        cells.append((r, m, g('data'), g('DY'), g('ZG'), g('TT')))
catof = {}
for r, m, *_ in cells: catof.setdefault(m, set()).add(r[0])
REF = 'b8'
sdy_list = [m for m in SL if m != REF]
szg_T = [m for m in SL if m != REF and catof.get(m) == {'T'}]
iDY = {m: i for i, m in enumerate(sdy_list)}
iZG = {m: i for i, m in enumerate(szg_T)}
NDY, NZT = len(sdy_list), len(szg_T)
o_wdy, o_wzg, o_sdy, o_szg = 0, NB, NB + NZ, NB + NZ + NDY
NP = o_szg + NZT + 2                               # + sZG(B slices), sZG(F slices)
def unpack(p):
    wdy, wzg = p[:NB], p[o_wzg:o_wzg+NZ][GZ]
    def sdy(m): return 1. if m == REF else p[o_sdy + iDY[m]]
    def szg(m, c):
        if m == REF: return 1.
        if m in iZG: return p[o_szg + iZG[m]]
        return p[o_szg + NZT + (0 if c == 'B' else 1)] if c in 'BF' else 1.
    return wdy, wzg, sdy, szg
def preds(p):
    wdy, wzg, sdy, szg = unpack(p)
    return [(d, sdy(m)*wdy*dy + szg(m, r[0])*wzg*zg + tt) for r, m, d, dy, zg, tt in cells]
def nll(p):
    s = 0.
    for d, pr in preds(p):
        pr = np.maximum(pr, 1e-3); s += np.sum(pr - d*np.log(pr))
    return s
p0 = np.concatenate([np.full(NB, 0.8), np.ones(NZ), np.ones(NDY), np.ones(NZT + 2)])
res = minimize(nll, p0, method='L-BFGS-B', bounds=[(0.01, 10)]*NP, options={'maxiter': 50000, 'maxfun': 500000})
p = res.x
dev = 2*sum(np.sum(np.maximum(pr, 1e-3) - d + np.where(d > 0, d*np.log(np.where(d > 0, d, 1)/np.maximum(pr, 1e-3)), 0)) for d, pr in preds(p))
ncell = sum(int((d > 0).sum()) for _, _, d, *_ in cells)
print(f'fit success {res.success}; deviance {dev:.1f} for {ncell} non-empty cells, {NP} parameters')
wdy, wzg, sdy, szg = unpack(p)
lab = lambda m: f"{'barrel' if m[0]=='b' else 'endcap'} {L2.MVAE[int(m[1])]:+.2f}-{L2.MVAE[int(m[1])+1]:+.2f}"
print('photon-MVA scale factors (relative to barrel >0.9):')
for m in SL:
    c = ''.join(sorted(catof.get(m, '')))
    print(f'  {m} {lab(m):24s} cat {c:3s} sDY {sdy(m):5.2f}   sZG {szg(m, c[:1] if c else "T"):5.2f}')
print('wDY avg per nJ', np.round(wdy.reshape(10, 4).mean(0), 3), '  wZG avg per nJ', np.round(wzg.reshape(10, 4).mean(0), 3))
np.savez(OUT + 'weights_mva_nosig.npz', wdy=wdy, wzg=wzg, slices=np.array(SL),
         sdy=np.array([sdy(m) for m in SL]), szg_T=np.array([szg(m, 'T') for m in SL]), dev=dev, ncell=ncell, npar=NP)
