#!/usr/bin/env python3
"""Add one background process to an existing VZG Run-2 SR2P card (study only, qualitative).

Usage (from TreeAnalysis/):
  python3 condor_vzg/add_bkg_to_card.py <base card> <new card> <process> <results ROOT file> <xsec lnN> [hist]

- the template is the SYS_BDTScore_central histogram (the same one prepareVZGHistoCombine copies to
  BDTScore/<process>) of the given results file, written to <new card stem>.shapes.root as BDTScore/<process>;
- the new process gets the lumi lnN values of the other processes, a new CMS_xsec_<process> lnN,
  and '-' for every other nuisance (no JES/JER/SF variations: qualitative check only);
- autoMCStats in the card covers its MC statistical uncertainty.
"""
import sys, re, os
import uproot, numpy as np

base, new, proc, resfile, xs_lnN = sys.argv[1:6]
hname = sys.argv[6] if len(sys.argv) > 6 else 'SYS_BDTScore_central'

h = uproot.open(resfile)[hname]
vals, var, edges = h.values(), h.variances(), h.axis().edges()
ref = uproot.open(re.search(r'^shapes \* \* (\S+)', open(base).read(), re.M).group(1))['BDTScore/VZG']
assert np.allclose(ref.axis().edges(), edges), 'binning differs from the card'
vals = np.clip(vals, 0, None)          # no negative bins in a template
shapes = os.path.splitext(new)[0] + '.shapes.root'
import ROOT   # TH1 with sumw2, so autoMCStats sees the real MC statistical uncertainty
fr = ROOT.TFile.Open(shapes, 'RECREATE'); fr.mkdir('BDTScore').cd()
th = ROOT.TH1D(proc, proc, len(edges) - 1, np.asarray(edges, dtype='d'))
th.Sumw2()
for i, (v, e2) in enumerate(zip(vals, var), start=1):
    th.SetBinContent(i, v); th.SetBinError(i, np.sqrt(max(e2, 0)))
th.Write(); fr.Close()

out = []
shapes_abs = os.path.abspath(shapes)
for line in open(base):
    s = line.rstrip('\n'); tok = s.split()
    if not tok:
        out.append(s); continue
    if tok[0] == 'jmax':
        s = 'jmax %d number of backgrounds' % (int(tok[1]) + 1)
    elif tok[0] == 'kmax':
        s = 'kmax * number of nuisance parameters'
    elif tok[0] == 'shapes' and tok[1] == '*':
        out.append('shapes %s * %s $CHANNEL/$PROCESS' % (proc, shapes_abs))
    elif tok[0] == 'bin' and len(tok) > 2:
        s += '  %s' % tok[1]
    elif tok[0] == 'process' and re.match(r'^-?\d+$', tok[1]):
        s += '  %d' % (max(int(t) for t in tok[1:]) + 1)
    elif tok[0] == 'process':
        s += '  %s' % proc
    elif tok[0] == 'rate':
        s += '  %f' % vals.sum()
    elif len(tok) > 2 and tok[1] in ('lnN', 'shape'):
        s += '  %s' % (tok[-1] if tok[0].startswith('CMS_lumi') else '-')
        if tok[0] == 'CMS_lumi_13TeV_1718':   # last lnN row: append the new xsec nuisance after it
            out.append(s)
            ncol = len(tok) - 2
            s = '%-26s lnN  %s  %s' % ('CMS_xsec_' + proc, '  '.join(['-'] * ncol), xs_lnN)
    out.append(s)
assert any(l.startswith('CMS_xsec_' + proc) for l in out), 'xsec row not added'
open(new, 'w').write('\n'.join(out) + '\n')
print('%s: %s rate %.2f, bins 15-19 %.2f, bins 18-19 %.2f' % (new, proc, vals.sum(), vals[15:].sum(), vals[18:].sum()))
