"""Summarise combineTool impacts json (Asimov r=1 and observed) per card.
usage: python3 summarise_impacts.py <tag> ...   (reads impacts_<tag>_{asimov,obs}.json)
Asimov: constraint = post-fit width / pre-fit width (flag < 0.5), impact on r ranking.
Observed: pull = (best - prefit)/prefit width (flag |pull| > 1), constraint as above."""
import sys, json


def load(fn):
    d = json.load(open(fn))
    out = {}
    for p in d['params']:
        lo, c, hi = p['prefit']; flo, fc, fhi = p['fit']
        pw = 0.5 * (hi - lo) if hi > lo else 1.0
        r = p['r']
        out[p['name']] = dict(pull=(fc - c) / pw, con=0.5 * (fhi - flo) / pw, imp=0.5 * (r[2] - r[0]),
                              hi=r[2] - r[1], lo=r[1] - r[0])
    poi = d['POIs'][0]['fit']
    return out, poi


rows = []
for t in sys.argv[1:]:
    A, ra = load(f'impacts_{t}_asimov.json'); O, ro = load(f'impacts_{t}_obs.json')
    print(f'===== {t}:  Asimov r = 1 {ra[0] - ra[1]:+.2f}/{ra[2] - ra[1]:+.2f}   observed r = {ro[1]:.2f} {ro[0] - ro[1]:+.2f}/{ro[2] - ro[1]:+.2f}')
    top = sorted(A, key=lambda n: -A[n]['imp'])[:8]
    print('  top Asimov impacts on r (±):  ' + ', '.join(f"{n} {A[n]['imp']:.3f}" for n in top))
    con = sorted([n for n in A if A[n]['con'] < 0.5], key=lambda n: A[n]['con'])
    print('  Asimov constraints < 0.5:     ' + (', '.join(f"{n} {A[n]['con']:.2f}" for n in con) or 'none'))
    con7 = [n for n in A if 0.5 <= A[n]['con'] < 0.7]
    print('  Asimov constraints 0.5-0.7:   ' + (', '.join(f"{n} {A[n]['con']:.2f}" for n in con7) or 'none'))
    pl = sorted([n for n in O if abs(O[n]['pull']) > 1], key=lambda n: -abs(O[n]['pull']))
    print('  observed |pull| > 1:          ' + (', '.join(f"{n} {O[n]['pull']:+.2f} (con {O[n]['con']:.2f})" for n in pl) or 'none'))
    otop = sorted(O, key=lambda n: -O[n]['imp'])[:5]
    print('  top observed impacts:         ' + ', '.join(f"{n} {O[n]['imp']:.3f} (pull {O[n]['pull']:+.2f})" for n in otop))
    rows.append((t, 0.5 * (ra[2] - ra[0]), A[top[0]]['imp'], top[0], len(con), len(pl), max(abs(O[n]['pull']) for n in O)))
print('\n%-22s %8s %22s %8s %8s %8s' % ('card', 'sig_r(A)', 'largest impact (A)', 'n_con<.5', 'n|pull|>1', 'max|pull|'))
for t, s, i, n, nc, npl, mp in rows:
    print('%-22s %8.3f %8.3f %-14s %6d %8d %9.2f' % (t, s, i, n[:14], nc, npl, mp))
