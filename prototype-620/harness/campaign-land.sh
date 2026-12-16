#!/bin/sh
# campaign.sh RESULTS_DIR REPS ; interleaved per rep, case and arm; one progress line per run.
# Python arms (run.py): basenoop (main wheel, no-op progress=), noop (head wheel, no-op progress=).
# Rust arms (harness): base (main, Control::default), none (head, Control::default), noop (head, factorize_progress(n).on_progress no-op).
set -u
H=/tmp/p620; R=$1; N=$2; mkdir -p $R
PY=/Users/kristof/Projects/approx-chol/.pixi/envs/default/bin/python
B=/Users/kristof/Projects/numfaber/scripts/bench.py
CASES=${CASES:-"small-2k banded-160k blocks-64k-of-8 blocks-256k-of-4 ba-100k signed-1M banded-2M"}
ARMS="py:basenoop py:landnoop rs-base:base rs-land:none rs-land:noop"
total=$(( N * $(echo $CASES | wc -w) * $(echo $ARMS | wc -w) )); k=0; t0=$(date +%s)
for rep in $(seq 1 $N); do for c in $CASES; do for a in $ARMS; do
  k=$((k+1)); kind=${a%%:*}; arm=${a#*:}
  if [ $kind = py ]; then
    $PY $B --log $R/runs.log -- $PY -I $H/harness/run.py $c $arm $R/py-$arm.jsonl 2>>$R/stderr.log
  else
    $PY $B --log $R/runs.log -- $H/harness/$kind/target/release/harness $H/data/$c.bin $c $arm $R/rs-$arm.jsonl 2>>$R/stderr.log
  fi
  el=$(( $(date +%s) - t0 )); echo "$c $a run $rep/$N  [$k/$total] elapsed ${el}s left ~$(( el * (total - k) / k ))s" >> $R/progress.log
done; done; done
