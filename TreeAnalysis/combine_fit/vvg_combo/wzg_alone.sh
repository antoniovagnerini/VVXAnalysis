#!/bin/bash
# WZgamma (SMP-22-018) datacards alone: combine the 12 channels (SR + 3 CRs x 3 years), expected and observed significance.
# usage: combine_fit/incombine.sh combine_fit/vvg_combo/wzg_alone.sh
set -e
cd "$(dirname "$0")"
W=../wzg_datacards/input/significance
cards=""
for y in 2016 2017 2018; do for r in SR CR1 CR2 CR3; do cards="$cards ${r}_$y=$W/card_${r}_${y}_fullrun2.txt"; done; done
combineCards.py -S $cards > wzg_run2.txt
text2workspace.py wzg_run2.txt -o wzg_run2.root -m 125 > wzg_t2w.log 2>&1
echo "== WZgamma alone: expected significance";  combine -M Significance wzg_run2.root -t -1 --expectSignal=1 -m 125 2>&1 | grep '^Significance'
echo "== observed significance";                combine -M Significance wzg_run2.root -m 125 2>&1 | grep '^Significance'
echo "== observed mu";                          combine -M MultiDimFit wzg_run2.root -m 125 --algo singles --robustFit 1 --rMin 0 --rMax 4 2>&1 | grep -E '^ *r :'
echo "== expected mu";                          combine -M MultiDimFit wzg_run2.root -m 125 --algo singles --robustFit 1 --rMin 0 --rMax 4 -t -1 --expectSignal=1 2>&1 | grep -E '^ *r :'
