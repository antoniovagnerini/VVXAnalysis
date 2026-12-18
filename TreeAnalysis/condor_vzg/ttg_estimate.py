#!/usr/bin/env python3
"""ttgamma yield estimate in the VZgamma SR (BDTScore) from the partially produced ttgamma ntuples.

Per sample, the years with finished chunks are summed and scaled by Run-2 lumi / lumi of those years
(eras without finished chunks are extrapolated). Compared with the full ttbar, its prompt-photon part
(what ttgamma would replace), the signal, and data - pre-fit background.
"""
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
W = '/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_ttg/TreeAnalysis/results_%s/%s/VZGAnalyzer_SR2P/%s.root'
M = '/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/histogramsForCombine_step1/Run2/SR2P.root'
LUMI = {'2016preVFP': 19500, '2016postVFP': 16800, '2017': 41480, '2018': 59830}
RUN2 = sum(LUMI.values())
TT_FILES = {'2016preVFP': ['TTTo2L2Nu'], '2016postVFP': ['TTTo2L2Nu'],
            '2017': ['TTTo2L2Nu_part1of2', 'TTTo2L2Nu_part2of2'],
            '2018': ['TTTo2L2Nu_part%dof4' % i for i in range(1, 5)]}


def get(path, name='SYS_BDTScore_central'):
    import os
    if not os.path.exists(path):
        return None
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        return None
    h = f.Get(name)
    if not h:
        return None
    h = h.Clone(); h.SetDirectory(0)
    return h


def ttg(tag, sample):
    tot, lumi = None, 0
    for y in LUMI:
        h = get(W % (tag, y, sample))
        if h is None:
            continue
        lumi += LUMI[y]
        if tot is None: tot = h
        else: tot.Add(h)
    if tot is not None:
        tot.Scale(RUN2 / lumi)
    return tot, lumi


def tt_prompt():
    tot = None
    for y, files in TT_FILES.items():
        for s in files:
            h = get(W % ('ttg_prompt', y, s))
            if h is None:
                return None
            if tot is None: tot = h
            else: tot.Add(h)
    return tot


fm = ROOT.TFile.Open(M)
H = {p: fm.Get('BDTScore/' + p) for p in ['VZG', 'DYJetsToLL_M50', 'ZGToLLG', 'TTTo2L2Nu', 'data_obs']}
bkg = H['DYJetsToLL_M50'].Clone(); bkg.Add(H['ZGToLLG']); bkg.Add(H['TTTo2L2Nu'])

rows = {}
for tag in ('ttg_prompt', 'ttg_all'):
    for s in ('TTGamma_Dilept', 'TTGamma_SingleLept'):
        rows[(tag, s)] = ttg(tag, s)
ttp = tt_prompt()

n = H['VZG'].GetNbinsX()
top = list(range(n - 4, n + 1))   # last 5 bins (BDT bins 15-19)
last2 = [n - 1, n]


def s(h, bins):
    v = sum(h.GetBinContent(i) for i in bins)
    err = sum(h.GetBinError(i) ** 2 for i in bins) ** 0.5
    return v, err


print('Lumi used (pb-1): ' + ', '.join('%s %s: %d' % (t, x, rows[(t, x)][1]) for (t, x) in rows))
print('%-34s %16s %16s %16s' % ('', 'total', 'BDT bins 15-19', 'bins 18-19'))
def line(label, h):
    a = s(h, range(1, n + 1)); b = s(h, top); c = s(h, last2)
    print('%-34s %8.1f +- %5.1f %8.1f +- %5.1f %8.1f +- %5.1f' % (label, a[0], a[1], b[0], b[1], c[0], c[1]))
for (t, x), (h, l) in rows.items():
    if h is not None:
        line('%s (%s)' % (x, t.replace('ttg_', '')), h)
sumtt = rows[('ttg_prompt', 'TTGamma_Dilept')][0].Clone(); sumtt.Add(rows[('ttg_prompt', 'TTGamma_SingleLept')][0])
line('ttgamma prompt, Dilept+SingleLept', sumtt)
if ttp is not None:
    line('ttbar 2l2nu prompt part (to remove)', ttp)
    net = sumtt.Clone(); net.Add(ttp, -1)
    line('net change (ttg prompt - tt prompt)', net)
line('ttbar 2l2nu all (in the card)', H['TTTo2L2Nu'])
line('VZG signal (pre-fit)', H['VZG'])
line('total background (pre-fit)', bkg)
d = H['data_obs'].Clone(); d.Add(bkg, -1)
line('data - background (pre-fit)', d)
print('\nPer bin (last 5): ttg prompt | ttbar prompt | ttbar all | signal | data-bkg')
for i in top:
    print('  bin %2d  %7.2f  %7.2f  %7.2f  %7.2f  %8.1f' % (i - 1, sumtt.GetBinContent(i), ttp.GetBinContent(i) if ttp else float('nan'),
          H['TTTo2L2Nu'].GetBinContent(i), H['VZG'].GetBinContent(i), d.GetBinContent(i)))
