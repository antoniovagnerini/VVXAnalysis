#!/bin/bash
# make_split_sub.sh <tag> <TreeAnalysis dir> <jobs.txt> [condor environment string]
# Writes split_<tag>.sub and jobs_<tag>_split.txt (big inputs split into ~2.5 GB pieces).
# Then: condor_submit split_<tag>.sub; after the jobs: merge_step.sh <tag> (adds the pieces first).
set -e
tag=$1; ta=$2; jobs=$3; envs=${4:-}
C=/afs/cern.ch/work/a/avagneri/VZG_standalone/VVXAnalysis/TreeAnalysis/condor_vzg
python3 $C/make_split_jobs.py $ta $jobs $C/jobs_${tag}_split.txt
mkdir -p $C/out_$tag
cat > $C/split_$tag.sub <<SUB
executable     = $C/run_vzg_split.sh
arguments      = \$(ta) \$(year) \$(sample) \$(lumi) \$(xsec) \$(tag) \$(piece) \$(npieces)
output         = $C/out_$tag/\$(year)_\$(sample)__p\$(piece)of\$(npieces).out
error          = $C/out_$tag/\$(year)_\$(sample)__p\$(piece)of\$(npieces).err
log            = $C/out_$tag/condor.log
request_memory = 2000
priority       = 10
+JobFlavour    = "workday"
ta  = $ta
tag = $tag
SUB
[ -n "$envs" ] && echo "environment    = \"$envs\"" >> $C/split_$tag.sub
echo "queue year, sample, lumi, xsec, piece, npieces from $C/jobs_${tag}_split.txt" >> $C/split_$tag.sub
echo "wrote $C/split_$tag.sub"
