"""Data only: ee (electron-trigger streams) vs mumu (muon streams) event counts vs min Delta R(lepton, photon)."""
import uproot, glob, re, numpy as np, rwt_inputs as R
E = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 6.0])
st = {}
for fn in sorted(glob.glob(f'{R.T}/results_rwt/*/VZGAnalyzer_SR2P/pieces/*.root')):
    m = re.match(r'(DoubleMu|SingleMuon|DoubleEG|EGamma|SingleEle)', fn.split('/')[-1])
    if not m: continue
    g = 'mm' if m.group(1) in ('DoubleMu', 'SingleMuon') else 'ee'
    f = uproot.open(fn)
    if 'rwTree' in f: st.setdefault(g, []).append(f['rwTree'].arrays(['cat', 'reg', 'dRlg_min', 'bdt', 'mll'], library='np'))
A = {g: {k: np.concatenate([x[k] for x in v]) for k in v[0]} for g, v in st.items()}
for lab, cat, regs in (('wp80, all m_jj', 0, (0, 1, 2)), ('wp80, m_jj sidebands only', 0, (0, 2)), ('VR photon (wp90 not wp80), all m_jj', 1, (0, 1, 2))):
    print(f'\n== {lab}:  dR bin   N(ee)   N(mumu)   ee/mumu')
    for lo, hi in zip(E[:-1], E[1:]):
        n = {g: int(((A[g]['cat'] == cat) & np.isin(A[g]['reg'], regs) & (A[g]['dRlg_min'] >= lo) & (A[g]['dRlg_min'] < hi)).sum()) for g in ('ee', 'mm')}
        r = n['ee'] / n['mm'] if n['mm'] else float('nan'); e = r * np.sqrt(1 / max(n['ee'], 1) + 1 / max(n['mm'], 1))
        print(f'  {lo:4.2f}-{hi:4.2f}  {n["ee"]:7d} {n["mm"]:8d}   {r:6.2f} +- {e:.2f}')
