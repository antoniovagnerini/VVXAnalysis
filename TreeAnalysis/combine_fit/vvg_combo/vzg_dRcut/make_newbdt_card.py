"""v4 card (card_dr005_sbmerge_dyC: 4-region weights, DY grouping C, min dR(l,gamma) > 0.05) re-binned in a NEW BDT score.
Nominal templates and data_obs: filled from the per-event rwTree (wp80 SR, dR>0.05, v4 weights) in the new score.
Bin errors: card convention carried over (DY 5% of content; others card var/raw sumw2 per old bin).
Systematic templates: per-event transfer - each event gets the ratio template/nominal of its OLD-BDT bin (from the v4 card),
then is filled in the new score (exact for weight-type systematics that depend on the old score only; approximate otherwise,
e.g. JES/JER migrations and per-event theory weights).
Binning: 20 bins with equal expected signal in the new score.
usage: python3 make_newbdt_card.py <tag> <scores.npy|bdt> [cardbins|eqsigN|hybridN]   (cardbins: AN card edges; eqsigN: N equal-signal bins, default 20; hybridN: card edges at low score + eqsigN above; 'bdt' = rwTree bdt branch)
env: VZG_NB_DYSPLIT=1 (DY: card template per old bin split with the Zgamma shape), VZG_RWT_TAG (rwTree round, e.g. v5), VZG_NB_BASE (base card tag, default dr005_sbmerge_dyC)   -> SR2P_<tag>.root, card_<tag>.txt  (+ validation printout)"""
import os, sys, re, io, contextlib, numpy as np, uproot
from uproot.writing.identify import to_TH1x, to_TAxis
sys.path.insert(0, '/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg')
import rwt_inputs as R
TAG, SCORES = sys.argv[1], sys.argv[2]
OUT = '/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo/vzg_dRcut/'
BASE = os.environ.get('VZG_NB_BASE', 'dr005_sbmerge_dyC')
RT = os.environ.get('VZG_RWT_TAG', 'rwt')
WD = ('/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_v5/TreeAnalysis' if RT in ('v5', 'v6', 'v7') else R.T) + f'/results_{RT}/analysis'
W = np.load(WD + '/weights6cut_dr005_sbmerge_dyC.npz')
with contextlib.redirect_stdout(io.StringIO()):
    a = R.load()
isd = a['proc'] == 'data'; keep = a['dRlg_min'] > 0.05
ix = np.where(a['idx'] >= 40, a['idx'] - 4, a['idx'])
dy, zg = a['proc'] == 'DY', a['proc'] == 'ZG'
wn = a['w'].astype(float).copy(); wn[dy] *= W['wdy'][ix[dy]]; wn[zg] *= W['wzg'][ix[zg]]
SR = R.REG['SR'](a) & keep
snew = (a['bdt'] if SCORES == 'bdt' else np.load(SCORES)).astype(float); assert len(snew) == len(wn)
OLD = np.array(R.EDGES); bold = np.clip(np.digitize(a['bdt'], OLD) - 1, 0, 19)
P = {'VZG': 'VZG', 'TTTo2L2Nu': 'TT', 'ZGToLLG': 'ZG', 'DYJetsToLL_M50': 'DY'}
PX = dict(P, WZG='VZG', ZZG='VZG')
fin = uproot.open(OUT + f'SR2P_{BASE}.root')
# --- validation: rwTree nominal in the old binning vs the v4 card nominal
print('validation (old binning, rwTree vs v4 card):')
for k, p in P.items():
    m = SR & (a['proc'] == p); mine = np.bincount(bold[m], wn[m], 20); card = fin[f'BDTScore/{k}'].values()
    print(f'  {k:16s} total {mine.sum():9.2f} vs {card.sum():9.2f}   max |bin ratio-1| {np.nanmax(np.abs(mine / np.where(card > 0, card, np.nan) - 1)):.4f}')
dd = np.bincount(bold[SR & isd], minlength=20); print(f'  data_obs total {dd.sum()} vs {fin["BDTScore/data_obs"].values().sum():.0f}, identical bins: {np.allclose(dd, fin["BDTScore/data_obs"].values())}')
# --- new binning: 20 bins with equal expected signal
MODE = sys.argv[3] if len(sys.argv) > 3 else 'eqsig20'
ms = SR & (a['proc'] == 'VZG'); o = np.argsort(snew[ms]); c = np.cumsum(wn[ms][o]); c /= c[-1]
if MODE == 'cardbins':
    E = OLD.copy()
else:   # eqsigN: N equal-signal bins; hybridN: AN card edges below the first eqsigN edge (keeps the low-score bins), eqsigN above
    n = int(MODE.replace('eqsig', '').replace('hybrid', '') or 20)
    E = np.concatenate([[-1.], np.interp(np.linspace(0, 1, n + 1)[1:-1], c, snew[ms][o]), [1.]])
    if MODE.startswith('hybrid'):
        E = np.concatenate([OLD[OLD < E[1] - 0.02], E[1:]])
NB = len(E) - 1
bnew = np.clip(np.digitize(snew, E) - 1, 0, NB - 1)
def th1(name, v, w2):
    v = np.concatenate([[0.], v, [0.]]).astype('f4'); w2 = np.concatenate([[0.], w2, [0.]]).astype('f8')
    ax = to_TAxis('xaxis', '', NB, E[0], E[-1], E)
    return to_TH1x(name, name, v, float(v.sum()), float(v.sum()), float(w2.sum()), 0., 0., w2, ax)
rates = {}
DYSPLIT = os.environ.get('VZG_NB_DYSPLIT') == '1'   # DY MC is sparse (1235 SR events): avoid its per-event noise in fine bins
mz = SR & (a['proc'] == 'ZG'); zgold = np.bincount(bold[mz], wn[mz], 20)
with uproot.recreate(OUT + f'SR2P_{TAG}.root') as fo:
    d = np.bincount(bnew[SR & isd], minlength=NB).astype(float); fo['BDTScore/data_obs'] = th1('data_obs', d, d); rates['data_obs'] = d.sum()
    for k in fin['BDTScore'].keys(cycle=False):
        if k == 'data_obs': continue
        p = next(pp for pp in sorted(PX, key=len, reverse=True) if k == pp or k.startswith(pp + '_'))
        nom = fin[f'BDTScore/{p}'].values(); t = fin[f'BDTScore/{k}'].values()
        f = np.where(nom > 0, t / np.where(nom > 0, nom, 1), 1.0)
        m = SR & (a['proc'] == PX[p]); we = wn[m] * f[bold[m]]
        v = np.bincount(bnew[m], we, NB)
        if DYSPLIT and PX[p] == 'DY':   # card DY template per old bin, spread over the new bins with the Zgamma score shape inside it
            v = np.bincount(bnew[mz], wn[mz] * (t / np.where(zgold > 0, zgold, 1))[bold[mz]], NB)
        # bin errors: keep the card's error convention per old bin (DY: 5% of content, smoothed templates) by scaling the
        # per-event w^2 with card variance / raw sumw2 of the old bin; DY set to 5% of the new-bin content
        rv = np.bincount(bold[m], we**2, 20); cv = fin[f'BDTScore/{k}'].variances()
        rr = np.where(rv > 0, cv / np.where(rv > 0, rv, 1), 1.0)
        v2 = np.bincount(bnew[m], we**2 * rr[bold[m]], NB)
        if PX[p] == 'DY': v2 = (0.05 * v)**2
        fo['BDTScore/' + k] = th1(k, v, v2)
        if k == p: rates[p] = v.sum()
card = open(OUT + f'card_{BASE}.txt').read().replace(f'SR2P_{BASE}.root', f'SR2P_{TAG}.root')
card = re.sub(r'^rate .*$', 'rate   ' + '  '.join(f'{rates[p]:.4f}' for p in P), card, flags=re.M)
card = f'# {TAG}: {BASE} card re-binned ({MODE}) in a new BDT score ({SCORES}); systematics transferred per event from the old-BDT bin (make_newbdt_card.py)\n' + card
open(OUT + f'card_{TAG}.txt', 'w').write(card)
print('new edges:', np.round(E, 4).tolist())
print(TAG, 'yields:', {k: round(float(v), 1) for k, v in rates.items()})
S = np.bincount(bnew[ms], wn[ms], NB); B = sum(np.bincount(bnew[SR & (a['proc'] == p)], wn[SR & (a['proc'] == p)], NB) for p in ('TT', 'ZG', 'DY'))
print('signal fraction in bins >= k:', ' '.join(f'{k}:{S[k:].sum() / S.sum():.2f}' for k in range(NB)))
print('per bin S/B (%):', ' '.join(f'{100 * s / b:.1f}' for s, b in zip(S, B)))
