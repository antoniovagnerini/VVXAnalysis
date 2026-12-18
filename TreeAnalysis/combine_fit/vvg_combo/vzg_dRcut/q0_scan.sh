#!/bin/bash
# Fits for the observed significance from q0 = 2*dNLL(r=0 vs best fit) (MultiDimFit --algo fixed), where -M Significance fails.
# In container: ./q0_scan.sh <tag_bdtK> ...   (uses ws_<tag_bdtK>.root); then, outside: venv python q0_read.py <tag_bdtK> ...
F="--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20"
for t in "$@"; do combine -M MultiDimFit ws_$t.root -m 125 --algo fixed --fixedPointPOIs r=0 $F -n .${t}q0 > q0_$t.log 2>&1; echo "q0 fit $t rc=$?"; done
