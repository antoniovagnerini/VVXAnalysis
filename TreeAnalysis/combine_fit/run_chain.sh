#!/bin/bash
# Datacards for the ZZgamma triboson fit from a results dir built by combine_fit/build_results.py.
# Same steps as scripts/process_results.sh (triboson part), for one strategy config only.
# usage (from TreeAnalysis/): combine_fit/incombine.sh combine_fit/run_chain.sh <results_dir> [keyword] [strategy.json]
#   keyword: triboson (default, no MET cut) or tribmet100 (MET < 100 GeV), i.e. the SYS-<keyword>_* histograms
set -e
set -u
# VVX scripts derive paths from $CMSSW_BASE (read-only container release here): fall back to ../TreeAnalysis
unset CMSSW_BASE
res=${1%/}
kw=${2:-triboson}
strategy=${3:-combine/SR4P_phoMC_lepCR_mZZGwp80.json}
name=${res#results_}_$kw
loglevel=error
years="2016preVFP 2016postVFP 2017 2018"
out=combine_fit/$name
mkdir -p "$out"

echo "### split $kw: $res -> ${res}_$kw"
python3 python/split_triboson.py --force --log $loglevel -k $kw -i "$res"
tri=${res}_$kw

for y in $years; do
    echo "### $y: fake_photons"
    python3 python/prepareHistoCombine.py --remake-fake-photons --log $loglevel -r SR4P -y $y -i "$tri"
    echo "### $y: systematics JSON"
    python3 python/systematics.py -A VVGammaAnalyzer --log $loglevel -r SR4P -y $y -i "$tri"
    echo "### $y: histograms for Combine"
    python3 python/prepareHistoCombine.py --log $loglevel -r SR4P -y $y -i "$tri" -o "$out/histogramsForCombine"
    echo "### $y: datacard"
    python3 python/produceDataCard_VVGamma.py -r SR4P --log $loglevel -y $y -i "$out/histogramsForCombine" --path "$PWD/$out/histogramsForCombine" "$strategy"
done

# keep the outputs together
mkdir -p "$out/systematics"
cp data/systematics_*.json "$out/systematics/"
rm -rf "$out/cards"
mv combine/cards "$out/cards"
[ -f fixed_bins.json ] && mv fixed_bins.json "$out/"
echo "### cards in $out/cards"
ls -R "$out/cards"
