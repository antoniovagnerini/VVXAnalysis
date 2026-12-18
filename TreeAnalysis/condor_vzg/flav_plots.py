#!/usr/bin/env python3
"""VZgamma SR: BDT response and DeepFlavour inputs split by jet parton flavour (study, wt_flav build).

Input: results_flav/Run2/VZGAnalyzer_SR2P/{DYJetsToLL_M50,ZGToLLG,TTTo2L2Nu,VZG,data_obs}.root
       histograms FLAV[noSF]_BDTScore_<evt cat>, FLAV[noSF]_J<k>_<var>_<all|hi>_<jet cat>
       (filled next to SYS_BDTScore_central with the card weight; noSF = without the QG scale factor)
Output: results_flav/plots/*.pdf|png and flavour_tables.txt
Usage:  python3 condor_vzg/flav_plots.py [results_flav]   (from TreeAnalysis/)
"""
import os
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

hep.style.use(hep.style.CMS)
R = sys.argv[1] if len(sys.argv) > 1 else 'results_flav'
IN = R + '/Run2/VZGAnalyzer_SR2P/%s.root'
OUT = R + '/plots'
os.makedirs(OUT, exist_ok=True)
LUMI = 138
BKG = {'DYJetsToLL_M50': 'DY', 'ZGToLLG': r'Z$\gamma$', 'TTTo2L2Nu': r't$\bar{t}$'}
SIG = 'VZG'
JETCAT = [('l', 'light quark (uds)', '#5790fc'), ('g', 'gluon', '#f89c20'),
          ('c', 'charm', '#964a8b'), ('b', 'bottom', '#e42536'), ('u', 'unmatched', '#9c9ca1')]
EVTCAT = [('ll', 'light + light', '#5790fc'), ('lg', 'light + gluon', '#7a21dd'), ('gg', 'gluon + gluon', '#f89c20'),
          ('c', r'$\geq$1 charm (no b)', '#964a8b'), ('b', r'$\geq$1 bottom', '#e42536'), ('u', r'$\geq$1 unmatched', '#9c9ca1')]
HI_FIRST_BIN = 15   # bins 15-19 (0-based) = BDT score > 0.67
VARS = {'qvg': 'DeepJet q/(q+g)', 'btag': 'DeepJet b+bb+lepb', 'cvl': 'DeepJet c/(c+uds+g)',
        'probc': 'DeepJet P(c)', 'probg': 'DeepJet P(g)', 'probuds': 'DeepJet P(uds)', 'pt': r'jet $p_{\rm T}$ [GeV]'}

files = {s: uproot.open(IN % s) for s in list(BKG) + [SIG, 'data_obs']}


def get(sample, name):
    f = files[sample]
    if name not in f:
        return None
    h = f[name]
    return h.values(flow=False).astype(float), h.variances(flow=False).astype(float), h.axis().edges()


def zero_like(edges):
    return np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)


def summed(samples, name, edges):
    v, e = zero_like(edges)
    for s in samples:
        r = get(s, name)
        if r is not None:
            v += r[0]; e += r[1]
    return v, e


def edges_of(name):
    for s in files:
        r = get(s, name)
        if r is not None:
            return r[2]
    return None


def stack_plot(pfx, base, cats, xlabel, fname, catkey, logy=False):
    """base: name without the trailing _<cat>; cats: list of (key, label, colour)."""
    edges = edges_of('%s_%s' % (base, 'data')) if edges_of('%s_%s' % (base, 'data')) is not None else edges_of('%s_%s' % (base, cats[0][0]))
    if edges is None:
        return None
    comps, labels, colours = [], [], []
    for k, lab, col in cats:
        v, _ = summed(BKG, '%s_%s' % (base, k), edges)
        comps.append(v); labels.append(lab); colours.append(col)
    sig = sum(summed([SIG], '%s_%s' % (base, k), edges)[0] for k, _, _ in cats)
    bkg_var = sum(summed(BKG, '%s_%s' % (base, k), edges)[1] for k, _, _ in cats)
    data = get('data_obs', '%s_data' % base)
    dv = data[0] if data is not None else np.zeros(len(edges) - 1)
    tot = sum(comps) + sig

    fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={'height_ratios': (3, 1)}, sharex=True)
    base = sig.copy()   # VZgamma at the bottom, red hatched as in AN-25-026
    ax.stairs(base, edges, baseline=0, fill=True, facecolor='white', edgecolor='#ff0000', hatch='////', linewidth=1.5,
              label=r'VZ$\gamma$ signal ($\mu$=1)')
    for v, l, col in zip(comps, labels, colours):
        ax.stairs(base + v, edges, baseline=base, fill=True, color=col, label='bkg: ' + l)
        base = base + v
    ax.stairs(tot + np.sqrt(bkg_var), edges, baseline=tot - np.sqrt(bkg_var), fill=True, color='none',
              hatch='///', edgecolor='grey', linewidth=0, label='MC stat.')
    centres = 0.5 * (edges[1:] + edges[:-1])
    ax.errorbar(centres, dv, yerr=np.sqrt(dv), fmt='ko', label='Data')
    ax.set_ylabel('Events / bin')
    ymax = max(np.max(tot), np.max(dv + np.sqrt(dv)))
    if logy:
        ax.set_yscale('log'); ax.set_ylim(30, 30000)
    else:
        ax.set_ylim(0, 1.45 * ymax)
    ax.legend(fontsize=14, ncol=2, loc='upper right')
    hep.cms.label('Private work', data=True, lumi=LUMI, com=13, ax=ax, loc=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        rat = np.where(tot > 0, dv / tot, np.nan)
        rerr = np.where(tot > 0, np.sqrt(dv) / tot, np.nan)
        mcrel = np.where(tot > 0, np.sqrt(bkg_var) / tot, 0)
    rax.stairs(1 + mcrel, edges, baseline=1 - mcrel, fill=True, color='none', hatch='///', edgecolor='grey', linewidth=0)
    rax.errorbar(centres, rat, yerr=rerr, fmt='ko')
    rax.axhline(1, color='k', lw=1)
    rax.set_ylim(*((0.75, 1.25) if logy else (0, 2.5))); rax.set_ylabel('Data / MC'); rax.set_xlabel(xlabel)
    fig.savefig('%s/%s.pdf' % (OUT, fname)); fig.savefig('%s/%s.png' % (OUT, fname), dpi=80)
    plt.close(fig)
    return comps, sig, dv, edges


def shape_plot(base, cats, xlabel, fname):
    """Unit-normalised background shapes per flavour category (no data)."""
    edges = edges_of('%s_%s' % (base, cats[0][0]))
    fig, ax = plt.subplots(figsize=(10, 8))
    for k, lab, col in cats:
        v, _ = summed(BKG, '%s_%s' % (base, k), edges)
        if v.sum() > 0:
            hep.histplot(v / v.sum() / np.diff(edges), edges, label=lab, color=col, lw=2, ax=ax)
    s = sum(summed([SIG], '%s_%s' % (base, k), edges)[0] for k, _, _ in cats)
    hep.histplot(s / s.sum() / np.diff(edges), edges, label=r'VZ$\gamma$ signal', color='k', ls='--', lw=2, ax=ax)
    ax.set_xlabel(xlabel); ax.set_ylabel('Unit-normalised density')
    ax.legend(fontsize=15)
    hep.cms.label('Private work', data=False, lumi=LUMI, com=13, ax=ax, loc=0)
    fig.savefig('%s/%s.pdf' % (OUT, fname)); fig.savefig('%s/%s.png' % (OUT, fname), dpi=80)
    plt.close(fig)


lines = []
for pfx in ('FLAV', 'FLAVnoSF'):
    # ---- BDT score by event flavour category
    r = stack_plot(pfx, pfx + '_BDTScore', EVTCAT, 'BDT score', pfx + '_BDTScore', 'evt', logy=True)
    shape_plot(pfx + '_BDTScore', EVTCAT, 'BDT score', pfx + '_BDTScore_shapes')
    if pfx == 'FLAV' and r is not None:
        comps, sig, dv, edges = r
        hi = slice(HI_FIRST_BIN, None)
        lines.append('Event flavour composition of the background (Run 2, card weights incl. QG SF)')
        lines.append('%-22s %10s %7s %10s %7s' % ('category', 'all bins', 'frac', 'bins 15-19', 'frac'))
        tb_all = sum(c.sum() for c in comps); tb_hi = sum(c[hi].sum() for c in comps)
        for (k, lab, _), c in zip(EVTCAT, comps):
            lines.append('%-22s %10.1f %6.1f%% %10.1f %6.1f%%' % (k, c.sum(), 100 * c.sum() / tb_all, c[hi].sum(), 100 * c[hi].sum() / tb_hi))
        lines.append('%-22s %10.1f %7s %10.1f' % ('total background', tb_all, '', tb_hi))
        lines.append('%-22s %10.1f %7s %10.1f' % ('signal (mu=1)', sig.sum(), '', sig[hi].sum()))
        lines.append('%-22s %10.1f %7s %10.1f' % ('data', dv.sum(), '', dv[hi].sum()))
        lines.append('')
        lines.append('Per process, bins 15-19: fraction of each event category')
        lines.append('%-10s ' % 'process' + ' '.join('%7s' % k for k, _, _ in EVTCAT) + '   total')
        for s, lab in BKG.items():
            vals = [get(s, '%s_BDTScore_%s' % (pfx, k)) for k, _, _ in EVTCAT]
            vh = [v[0][hi].sum() if v is not None else 0. for v in vals]
            t = sum(vh)
            lines.append('%-10s ' % s[:10] + ' '.join('%6.1f%%' % (100 * x / t if t else 0) for x in vh) + '  %7.1f' % t)
        lines.append('')
    # ---- inputs by jet flavour
    for j in (0, 1):
        for var, xl in VARS.items():
            for rng in ('all', 'hi'):
                base = '%s_J%d_%s_%s' % (pfx, j, var, rng)
                lab = 'jet %d (V candidate): %s%s' % (j, xl, ', BDT > 0.67' if rng == 'hi' else '')
                rr = stack_plot(pfx, base, JETCAT, lab, base, 'jet')
                if pfx == 'FLAV' and rr is not None and var == 'qvg':
                    comps, sig, dv, edges = rr
                    tb = sum(c.sum() for c in comps)
                    lines.append('Jet %d flavour fractions, background, %s: ' % (j, 'all bins' if rng == 'all' else 'BDT > 0.67') +
                                 ', '.join('%s %.1f%%' % (k, 100 * c.sum() / tb) for (k, _, _), c in zip(JETCAT, comps)) +
                                 '   | data/MC = %.3f' % (dv.sum() / (tb + sig.sum())))
            if pfx == 'FLAV':
                shape_plot('%s_J%d_%s_all' % (pfx, j, var), JETCAT, 'jet %d: %s' % (j, xl), '%s_J%d_%s_shapes' % (pfx, j, var))

with open(OUT + '/flavour_tables.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('plots in', OUT)
