#!/bin/bash
# v6: like run_vzg_split.sh, with the SR-selection no-HT XGBoost BDT (30 trees; wt_v5 build, env VZG_XGB_MODEL)
export VZG_XGB_MODEL=$1/bdtModels/v6_noHT_srsel_xgb.txt
exec /afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg/run_vzg_split.sh "$@"
