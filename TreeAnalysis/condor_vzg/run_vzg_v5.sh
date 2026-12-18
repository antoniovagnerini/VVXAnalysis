#!/bin/bash
# v5: like run_vzg_split.sh, with the no-HT XGBoost BDT (wt_v5 build, env VZG_XGB_MODEL) instead of the TMVA model
export VZG_XGB_MODEL=$1/bdtModels/v5_noHT_xgb.txt
exec /afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg/run_vzg_split.sh "$@"
