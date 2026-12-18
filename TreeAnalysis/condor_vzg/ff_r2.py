"""Round 2: fake factor in the m_jj sidebands vs the SR (low BDTref), k = FF_data/FF_MC per pT, for L / LM / LVL."""
import pickle, sys, numpy as np
d = pickle.load(open(f'{sys.argv[1]}/ff_merged.pkl', 'rb'))
def card_ok(p, lab): return not ((p == 'DY' and lab.endswith('EP')) or (p == 'ZG' and lab.endswith('EN')))
def get(name, comp):
    v = e = None
    for (n, p, lab), (vv, ee, _, _) in d.items():
        if n != name: continue
        if comp == 'data':
            if p != 'data': continue
        else:
            if p == 'data' or not card_ok(p, lab): continue
            if (comp == 'prompt') != lab.startswith('gm'): continue
        v = vv.copy() if v is None else v + vv; e = ee.copy() if e is None else e + ee
    return (v, e) if v is not None else (0, 0)
ref = d[('FF2_ref_SR_off_T_EB', 'data', 'data')]; yE = ref[3]
masks = {'all': np.ones(len(yE) - 1, bool), 'lo': yE[1:] <= 0.331, 'hi': yE[:-1] >= 0.669}
def yields(reg, cat, det, comp, m):
    t = [get(f'FF2_ref_{reg}_{ml}_{cat}_{det}', comp) for ml in ('off', 'on')]
    v = sum(x[0] for x in t); e = sum(x[1] for x in t)
    return v[:, m].sum(1), e[:, m].sum(1)
def ff(reg, cat, det, m):
    Td, Tde = yields(reg, 'T', det, 'data', m); Tp, Tpe = yields(reg, 'T', det, 'prompt', m); Tf, Tfe = yields(reg, 'T', det, 'fake', m)
    Ld, Lde = yields(reg, cat, det, 'data', m); Lp, Lpe = yields(reg, cat, det, 'prompt', m); Lf, Lfe = yields(reg, cat, det, 'fake', m)
    with np.errstate(all='ignore'):
        fd = (Td - Tp) / (Ld - Lp); efd = np.abs(fd) * np.sqrt((Tde + Tpe) / (Td - Tp)**2 + (Lde + Lpe) / (Ld - Lp)**2)
        fm = Tf / Lf; efm = np.abs(fm) * np.sqrt(Tfe / Tf**2 + Lfe / Lf**2)
        k = fd / fm; ek = np.abs(k) * np.sqrt((efd / fd)**2 + (efm / fm)**2)
    return dict(fd=fd, efd=efd, fm=fm, efm=efm, k=k, ek=ek, Td=Td.sum(), Tp=Tp.sum(), Ld=Ld.sum(), Lp=Lp.sum(), Tf=Tf.sum())
f = lambda a, b: ' '.join(f'{x:5.2f}±{y:4.2f}' for x, y in zip(a, b))
out = {}
for cat in ('L', 'LM', 'LVL'):
    print(f'######## denominator {cat}   (pT bins 20,30,40,60,100,500)')
    for det in ('EB', 'EE'):
        for reg, rg in (('SR', 'lo'), ('SBlo', 'all'), ('SBhi', 'all'), ('SBhi', 'lo'), ('SBhi', 'hi')):
            r = ff(reg, cat, det, masks[rg]); out[(cat, det, reg, rg)] = r
            print(f' {det} {reg:4s} BDTref {rg:3s}: data T {r["Td"]:7.0f} ({100*r["Tp"]/max(r["Td"],1):3.0f}% prompt) L {r["Ld"]:7.0f} | k = {f(r["k"], r["ek"])}')
pickle.dump(out, open(f'{sys.argv[1]}/ff_r2_res.pkl', 'wb'))
