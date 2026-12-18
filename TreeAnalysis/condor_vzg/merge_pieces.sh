#!/bin/bash
# Add up the pieces written by run_vzg_split.sh into <sample>.root, one level up.
# Refuses to merge a sample whose pieces are incomplete.  Usage (from TreeAnalysis/): merge_pieces.sh <tag>
set -uo pipefail
tag=$1; bad=0
for d in results_$tag/*/VZGAnalyzer_SR2P/pieces; do
  [ -d "$d" ] || continue
  for s in $(ls $d | grep -o '^.*__p[0-9]*of[0-9]*\.root$' | sed -E 's/__p[0-9]+of[0-9]+\.root$//' | sort -u); do
    n=$(ls $d | grep -E "^${s}__p0of[0-9]+\.root$" | sed -E 's/.*of([0-9]+)\.root/\1/')
    have=$(ls $d | grep -c -E "^${s}__p[0-9]+of${n}\.root$")
    if [ -z "$n" ] || [ "$have" != "$n" ]; then echo "INCOMPLETE $d/$s: $have/${n:-?} pieces"; bad=1; continue; fi
    hadd -f -k $d/../$s.root $(for ((i=0;i<n;i++)); do echo $d/${s}__p${i}of${n}.root; done) > /dev/null && echo "$(dirname $d | cut -d/ -f2) $s <- $n pieces"
  done
done
exit $bad
