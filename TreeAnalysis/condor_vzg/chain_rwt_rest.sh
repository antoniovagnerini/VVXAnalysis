set -e
V=/afs/cern.ch/work/a/avagneri/VVXAnalysis/TreeAnalysis/combine_fit/vvg_combo; D6=$V/vzg_allshape_rwtrw6
cd $V && ./add_rwmethod.sh $D6 dysmooth_thso_rwu dysmooth_thso_rwm
cd $V && ./bdt_range_scan2.sh $D6 dysmooth_thso_rwm 0 13
