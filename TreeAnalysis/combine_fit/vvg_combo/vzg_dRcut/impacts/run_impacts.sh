#!/bin/bash
# In container, from vzg_dRcut/impacts: ./run_impacts.sh <tag> ...   (uses ../ws_<tag>_bdt0.root)
# Asimov (r=1) and observed impacts with combineTool; MC-stat (prop_bin*) nuisances excluded from the scan.
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
for t in "$@"; do
  ws=../ws_${t}_bdt0.root
  for mode in asimov obs; do
    A=""; [ $mode = asimov ] && A="-t -1 --expectSignal 1"
    n=${t}_$mode
    combineTool.py -M Impacts -d $ws -m 125 $A $F --doInitialFit -n $n > log_$n.txt 2>&1
    combineTool.py -M Impacts -d $ws -m 125 $A $F --doFits --parallel 16 --exclude 'rgx{prop_bin.*}' -n $n >> log_$n.txt 2>&1
    combineTool.py -M Impacts -d $ws -m 125 $A --exclude 'rgx{prop_bin.*}' -n $n -o impacts_$n.json >> log_$n.txt 2>&1
    plotImpacts.py -i impacts_$n.json -o impacts_$n --max-pages 2 >> log_$n.txt 2>&1
    echo "$n rc=$? $(ls impacts_$n.json 2>/dev/null)"
  done
done
