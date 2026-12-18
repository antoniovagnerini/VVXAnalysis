#!/bin/bash
# input-ablation scan: AN-like (eta 0.3, 30 trees), AN training sample with the DY prompt-photon fix, folds x100 and x10
P=/afs/cern.ch/work/a/avagneri/VZG_standalone/venv/bin/python
F=/afs/cern.ch/work/a/avagneri/VZG_standalone/wt_rw/TreeAnalysis/results_rwt/analysis/bdt/features_mc_feat2.npz
cd /afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg/bdt_retrain
for drop in "" "qgJ0,qgJ1" "J0Girth,J1Girth" "qgJ0,qgJ1,J0Girth,J1Girth" "PhMVAId" "mllPh,dRLG" "HT" "HT,ptjj,ptJ1" "dRJ0G,dRJ1G,dPhiZG" "mjj"; do
  for fs in 100 10; do
    VZG_TAG="abl_${drop//,/_}_" VZG_DROP=$drop VZG_FEAT=$F VZG_FOLD_SCALE=$fs $P seed_scan.py orig an_opt 1 2>&1 | grep -v -E "Warning|sh = p"
  done
done
