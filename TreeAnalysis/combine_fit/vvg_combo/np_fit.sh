#!/bin/bash
# usage (in container): ./np_fit.sh <dir> <base card name, e.g. smooth2> <np80 results dir>
set -e
cd $1
python3 ../add_np.py card_$2.txt SR2P_realdata_$2.root $3 card_$2_np.txt SR2P_realdata_$2_np.root
text2workspace.py card_$2_np.txt -o ws_$2_np.root -m 125 > t2w_$2_np.log 2>&1
for W in ws_$2 ws_$2_np; do
  for F in "--robustFit 1 --cminDefaultMinimizerTolerance 0.0001 --rMin -5 --rMax 20" "--cminDefaultMinimizerStrategy 0 --rMin -5 --rMax 20"; do
    m=$(combine -M MultiDimFit $W.root -m 125 --algo singles $F -n .np_$W 2>&1 | grep -E '^ *r :' | sed 's/ *r : *//')
    [ -n "$m" ] && break
  done
  e=$(combine -M Significance $W.root -m 125 -t -1 --expectSignal 1 -n .np_${W}e 2>&1 | grep ^Significance | cut -d" " -f2)
  o=$(combine -M Significance $W.root -m 125 -n .np_$W 2>&1 | grep ^Significance | cut -d" " -f2)
  printf "%-16s exp %6.3f  obs %6.3f  mu_obs %s\n" "$W" "$e" "$o" "$m" | tee -a np_fit.txt
done
