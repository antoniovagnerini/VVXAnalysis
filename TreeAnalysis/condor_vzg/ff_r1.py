"""Round-1 tight-to-loose fake factor inside the VZgamma SR selection.
T = wp90 photon (SR), L = fail-wp90 photon (CR2P_1VL), LVL = L passing cut-based VeryLoose.
FF_ref histograms: x = photon pT, y = BDT score with photon-MVA input fixed (EB 0.85 / EE 0.65)."""
import pickle, sys, numpy as np
base = sys.argv[1]
d = pickle.load(open(f'{base}/ff_merged.pkl', 'rb'))
PROCS = ('DY', 'ZG', 'TT', 'SIG')
def card_ok(p, lab):            # card-consistent MC: DY = events w/o prompt photon, ZG = with
    return not ((p == 'DY' and lab.endswith('EP')) or (p == 'ZG' and lab.endswith('EN')))
def get(name, comp):
    """comp: data | prompt | fake (MC, card-consistent). returns (values, variances)"""
    v = e = None
    for (n, p, lab), (vv, ee, _, _) in d.items():
        if n != name: continue
        if comp == 'data':
            if p != 'data': continue
        else:
            if p == 'data' or not card_ok(p, lab): continue
            if (comp == 'prompt') != lab.startswith('gm'): continue
        v = vv.copy() if v is None else v + vv
        e = ee.copy() if e is None else e + ee
    return v, e
yE = d[('FF_ref_T_EB', 'data', 'data')][3]; ptE = d[('FF_ref_T_EB', 'data', 'data')][2]
lo = yE[1:] <= 0.331          # BDTref < 0.33  (bins 0-10)
mid = (yE[:-1] >= 0.329) & (yE[1:] <= 0.671)
hi = yE[:-1] >= 0.669         # BDTref > 0.67  (bins 15-19)
top = yE[:-1] >= 0.879
R = {'lo': lo, 'mid': mid, 'hi': hi, 'top': top}
def proj(h, mask):            # sum over BDT bins in mask -> per pT bin
    return h[0][:, mask].sum(1), h[1][:, mask].sum(1)
def ratio(n, dn2, m, dm2):
    r = np.divide(n, m, out=np.full_like(n, np.nan), where=m > 0)
    er = np.abs(r) * np.sqrt(np.divide(dn2, n**2, out=np.zeros_like(n), where=n != 0) + np.divide(dm2, m**2, out=np.zeros_like(m), where=m != 0))
    return r, er
fmt = lambda r, e: ' '.join(f'{a:6.3f}±{b:5.3f}' for a, b in zip(r, e))
print('pT bins', ptE)
res = {}
for den in ('L', 'LVL'):
    print(f'\n######## denominator {den}')
    for det in ('EB', 'EE'):
        T = {c: get(f'FF_ref_T_{det}', c) for c in ('data', 'prompt', 'fake')}
        L = {c: get(f'FF_ref_{den}_{det}', c) for c in ('data', 'prompt', 'fake')}
        print(f'--- {det}')
        for rg, m in R.items():
            Td, Tde = proj(T['data'], m); Tp, Tpe = proj(T['prompt'], m); Tf, Tfe = proj(T['fake'], m)
            Ld, Lde = proj(L['data'], m); Lp, Lpe = proj(L['prompt'], m); Lf, Lfe = proj(L['fake'], m)
            ffd, effd = ratio(Td - Tp, Tde + Tpe, Ld - Lp, Lde + Lpe)
            ffm, effm = ratio(Tf, Tfe, Lf, Lfe)
            res[(den, det, rg)] = dict(ffd=ffd, effd=effd, ffm=ffm, effm=effm, Td=Td, Tp=Tp, Tf=Tf, Ld=Ld, Lp=Lp, Lf=Lf)
            print(f'  {rg:4s} data: T {Td.sum():7.0f} (prompt MC {Tp.sum():7.1f}, {100*Tp.sum()/max(Td.sum(),1):4.0f}%)  L {Ld.sum():7.0f} (prompt MC {Lp.sum():6.1f}, {100*Lp.sum()/max(Ld.sum(),1):4.1f}%)')
            print(f'        FF data {fmt(ffd, effd)}')
            print(f'        FF MC   {fmt(ffm, effm)}   (MC fakes T {Tf.sum():.1f}, L {Lf.sum():.1f})')
        # MC closure: FF_MC measured at lo, applied to L fakes in each region
        f0, ef0 = res[(den, det, 'lo')]['ffm'], res[(den, det, 'lo')]['effm']
        f0 = np.nan_to_num(f0)
        for rg in ('lo', 'mid', 'hi', 'top'):
            r = res[(den, det, rg)]
            Lf, Lfe = proj(get(f'FF_ref_{den}_{det}', 'fake'), R[rg]); Tf, Tfe = proj(get(f'FF_ref_T_{det}', 'fake'), R[rg])
            pred = (f0 * Lf).sum(); epred = np.sqrt((f0**2 * Lfe).sum() + (ef0**2 * Lf**2).sum())
            print(f'  closure {rg:4s}: MC fakes T {Tf.sum():7.1f}±{np.sqrt(Tfe.sum()):5.1f}  predicted {pred:7.1f}±{epred:5.1f}  ratio {Tf.sum()/pred if pred else np.nan:5.2f}')
pickle.dump(res, open(f'{base}/ff_r1_res.pkl', 'wb'))
