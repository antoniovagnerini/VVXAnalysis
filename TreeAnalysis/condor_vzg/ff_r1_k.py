"""Fake estimate per BDTref region: N = sum_pt FF_MC(region,pt) * k(pt) * (L_data - L_prompt)(region,pt),
k(pt) = FF_data/FF_MC measured at BDTref<0.33. Compared with MC fakes and with data - prompt MC."""
import pickle, sys, numpy as np
res = pickle.load(open(f'{sys.argv[1]}/ff_r1_res.pkl', 'rb'))
for den in ('L', 'LVL'):
    print(f'#### denominator {den}')
    tot = {}
    for det in ('EB', 'EE'):
        lo = res[(den, det, 'lo')]
        k = np.divide(lo['ffd'], lo['ffm'], out=np.ones_like(lo['ffd']), where=lo['ffm'] > 0)
        ek = np.abs(k) * np.sqrt((lo['effd']/lo['ffd'])**2 + (lo['effm']/lo['ffm'])**2)
        print(f'  {det} k(pT) = ' + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(k, ek)))
        for rg in ('mid', 'hi', 'top'):
            r = res[(den, det, rg)]
            Lsub = r['Ld'] - r['Lp']
            pred = (r['ffm'] * k * Lsub).sum()
            epred = np.sqrt(((r['effm'] * k * Lsub)**2).sum() + ((r['ffm'] * ek * Lsub)**2).sum())
            mcf = r['Tf'].sum(); dmp = (r['Td'] - r['Tp']).sum()
            t = tot.setdefault(rg, np.zeros(4)); t += [pred, epred**2, mcf, dmp]
            print(f'    {rg:4s}: data-driven fakes {pred:7.1f}±{epred:5.1f} | MC fakes {mcf:7.1f} | data - prompt MC {dmp:7.1f}')
    for rg, t in tot.items():
        print(f'  EB+EE {rg:4s}: data-driven {t[0]:7.1f}±{np.sqrt(t[1]):5.1f} | MC fakes {t[2]:7.1f} | data - prompt MC {t[3]:7.1f}')
