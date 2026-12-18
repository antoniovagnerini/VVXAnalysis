#!/bin/bash
# run_vzg3.sh <TreeAnalysis dir> <year> <sample> <lumi/pb> <xsec/pb> <outtag> <SYS histoType: all|prompt|nonPrompt>
export VZG_SYS_HISTOTYPE=$7
exec /afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg/run_vzg2.sh "$1" "$2" "$3" "$4" "$5" "$6"
