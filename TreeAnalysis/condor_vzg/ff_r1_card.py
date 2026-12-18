"""Card-binned fake template: MC non-prompt (pT x card-BDT, FF_nat_T fake) reweighted by k(pT,det) = FF_data/FF_MC at BDTref<0.33."""
import pickle, sys, numpy as np
sys.argv += ['']
base = sys.argv[1]
exec(open(__file__.replace('ff_r1_card.py', 'ff_r1.py')).read().split("yE = d[")[0])   # reuse loader/get()
res = pickle.load(open(f'{base}/ff_r1_res.pkl', 'rb'))
den = 'L'
tot = None
for det in ('EB', 'EE'):
    lo = res[(den, det, 'lo')]
    k = np.divide(lo['ffd'], lo['ffm'], out=np.ones_like(lo['ffd']), where=lo['ffm'] > 0)
    ek = np.abs(k) * np.sqrt((lo['effd']/lo['ffd'])**2 + (lo['effm']/lo['ffm'])**2)
    Tf, Tfe = get(f'FF_nat_T_{det}', 'fake'); Tp, _ = get(f'FF_nat_T_{det}', 'prompt'); Td, _ = get(f'FF_nat_T_{det}', 'data')
    corr = (k[:, None] * Tf).sum(0); ecorr = np.sqrt(((k[:, None]**2) * Tfe).sum(0) + ((ek[:, None] * Tf)**2).sum(0))
    arr = np.array([Td.sum(0), Tp.sum(0), Tf.sum(0), corr, ecorr**2])
    tot = arr if tot is None else tot + arr
bE = d[('FF_nat_T_EB', 'data', 'data')][3]
print('bin  BDT range        data   prompt   MCfake  corrFake±err    data-(prompt+corrFake)')
for i in range(len(bE) - 1):
    D, P, F, C, E2 = tot[:, i]
    print(f'{i:3d} [{bE[i]:5.2f},{bE[i+1]:5.2f}] {D:8.0f} {P:8.1f} {F:8.1f} {C:8.1f}±{np.sqrt(E2):5.1f}  {D-P-C:8.1f}')
for nm, s in (('bins 15-19', slice(15, 20)), ('bins 18-19', slice(18, 20)), ('bins 0-10', slice(0, 11))):
    D, P, F, C, E2 = tot[:, s].sum(1)
    print(f'{nm}: data {D:.0f}  prompt MC {P:.1f}  MC fakes {F:.1f}  corrected fakes {C:.1f}±{np.sqrt(E2):.1f} (shift {C-F:+.1f})  data-(prompt+MC fakes) {D-P-F:+.1f}  data-(prompt+corr) {D-P-C:+.1f}')
