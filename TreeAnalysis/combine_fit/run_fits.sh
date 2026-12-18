#!/bin/bash
# Run-2 combination of the per-era cards made by run_chain.sh and the standard fits.
# usage (from TreeAnalysis/): combine_fit/incombine.sh combine_fit/run_fits.sh <combine_fit/<name>> [--impacts]
set -e
d=${1%/}
impacts=${2:-}
mkdir -p "$d/fit"
cd "$d/fit"
args=""
for c in ../cards/*_SR4P_*.txt; do
    y=$(basename "$c" | cut -d_ -f1)
    args="$args y$y=$c"
done
combineCards.py $args > card_run2.txt
text2workspace.py card_run2.txt -o ws_run2.root > t2w.log 2>&1

{
echo "== expected significance (Asimov, mu=1)"
combine -M Significance ws_run2.root -t -1 --expectSignal=1 -n .exp 2>&1 | grep -E "^Significance"
echo "== observed significance"
combine -M Significance ws_run2.root -n .obs 2>&1 | grep -E "^Significance"
echo "== observed mu (MultiDimFit, 68% CL)"
combine -M MultiDimFit ws_run2.root --algo singles --setParameterRanges r=0,5 --robustFit=1 -n .mu 2>&1 | grep -E "^ *r :"
echo "== expected mu (Asimov, mu=1)"
combine -M MultiDimFit ws_run2.root --algo singles --setParameterRanges r=0,5 --robustFit=1 -t -1 --expectSignal=1 -n .muexp 2>&1 | grep -E "^ *r :"
} | tee results.txt

if [ "$impacts" = "--impacts" ]; then
    for tag in obs exp; do
        opt="-M Impacts -d ws_run2.root -m 125 --robustFit 1 --rMin -1 --rMax 3"  # as Combine/scripts/do_impacts.sh
        [ $tag = exp ] && opt="$opt -t -1 --expectSignal=1"
        combineTool.py $opt --doInitialFit -n .$tag > impacts_$tag.log 2>&1
        combineTool.py $opt --doFits --parallel 8 -n .$tag >> impacts_$tag.log 2>&1
        combineTool.py $opt -o impacts_$tag.json -n .$tag >> impacts_$tag.log 2>&1
        plotImpacts.py -i impacts_$tag.json -o impacts_$tag $([ $tag = exp ] && echo --blind) >> impacts_$tag.log 2>&1
        echo "impacts ($tag): $d/fit/impacts_$tag.pdf"
    done
fi
