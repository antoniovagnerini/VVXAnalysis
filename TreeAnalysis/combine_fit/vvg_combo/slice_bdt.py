"""slice_bdt.py <in.root> <out.root> <first bin index>: keep BDTScore bins [k, end) of every histogram
(contents and errors), so the fit only sees BDT score above edge k. Prints the nominal yields per process."""
import sys, ROOT
ROOT.gROOT.SetBatch(True)
fin, fout, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
f = ROOT.TFile.Open(fin); o = ROOT.TFile(fout, 'RECREATE'); d = o.mkdir('BDTScore')
src = f.Get('BDTScore'); rates = {}
for key in src.GetListOfKeys():
    h = key.ReadObj()
    if not h.InheritsFrom('TH1'): continue
    n = h.GetNbinsX(); edges = [h.GetXaxis().GetBinLowEdge(i) for i in range(k + 1, n + 2)]
    import array
    g = ROOT.TH1D(h.GetName(), h.GetTitle(), len(edges) - 1, array.array('d', edges)); g.Sumw2()
    for j, i in enumerate(range(k + 1, n + 1), start=1):
        g.SetBinContent(j, h.GetBinContent(i)); g.SetBinError(j, h.GetBinError(i))
    d.cd(); g.Write(); rates[h.GetName()] = g.Integral()
o.Close()
for p in ('VZG', 'TTTo2L2Nu', 'ZGToLLG', 'DYJetsToLL_M50', 'data_obs'): print(p, '%.4f' % rates[p])
