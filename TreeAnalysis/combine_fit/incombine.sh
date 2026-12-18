#!/bin/bash
# Run a command inside the CVMFS Combine container (CMSSW_16_0_0, Combine + CombineHarvester), from the current directory.
# usage: combine_fit/incombine.sh <command> [args...]
export APPTAINER_CACHEDIR="/tmp/$(whoami)/apptainer_cache"
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/combine-container:latest
HERE=$(cd "$(dirname "$0")" && pwd)
exec apptainer exec -B /cvmfs -B /afs -B /tmp --pwd "$PWD" "$IMG" bash -c '
source /cvmfs/cms.cern.ch/cmsset_default.sh
pushd /home/cmsusr/CMSSW_16_0_0 >/dev/null && eval `scramv1 runtime -sh` 2>/dev/null; popd >/dev/null
export PYTHONPATH='"$HERE"'/pylib:$PYTHONPATH
"$@"' bash "$@"
