#!/bin/bash
# Observed impacts with a tight minimiser (tolerance 1e-4, strategy 2). The default (0.1) leaves a ~0.002 common offset on
# impact_r in the observed fits; tolerance 1e-3 with strategy 1 still leaves ~7e-5, larger than the MET-cut nuisances
# (JER looked one-sided); with strategy 1, 1e-4 gave identical results. Residual noise ~1e-5.
# usage: combine_fit/incombine.sh combine_fit/run_obs_impacts_tight.sh combine_fit/<name>   (after run_fits.sh)
set -e
cd "${1%/}/fit"
opt="-M Impacts -d ws_run2.root -m 125 --robustFit 1 --rMin -1 --rMax 3 --cminDefaultMinimizerTolerance 0.0001 --cminDefaultMinimizerStrategy 2"
combineTool.py $opt --doInitialFit -n .obstight > impacts_obstight.log 2>&1
combineTool.py $opt --doFits --parallel 8 -n .obstight >> impacts_obstight.log 2>&1
combineTool.py $opt -o impacts_obstight.json -n .obstight >> impacts_obstight.log 2>&1
echo "$1: impacts_obstight.json"
