#!/bin/zsh
# #623 campaign: approx-chol side (scaling_probe per dumped block), then within side (run_one per panel); arms by env.
set -e
export SCRATCH=/Users/kristof/Projects/scratch-623
H=/Users/kristof/Projects/scratch-623/ac-git/probe-623-within
B=/Users/kristof/Projects/scratch-623/target-ac/release/examples/scaling_probe
P=/Users/kristof/Projects/scratch-623/venv-shift2/bin/python
ARMS_B="settle=$B|PROBE_SHIFT=0;s3e-5=$B|PROBE_SHIFT=3e-5;s3e-6=$B|PROBE_SHIFT=3e-6;s3e-7=$B|PROBE_SHIFT=3e-7;rule3=$B|PROBE_SHIFT=3e-5 PROBE_SIZE_RULE=3;rule3-2nd=$B|PROBE_SHIFT=3e-5 PROBE_SIZE_RULE=3 PROBE_SECOND=1"
ARMS_W="settle=$P|PROBE_SHIFT=0;s3e-5=$P|PROBE_SHIFT=3e-5;s3e-6=$P|PROBE_SHIFT=3e-6;s3e-7=$P|PROBE_SHIFT=3e-7;rule3=$P|PROBE_SHIFT=3e-5 PROBE_SIZE_RULE=3;rule3-2nd=$P|PROBE_SHIFT=3e-5 PROBE_SIZE_RULE=3 PROBE_SECOND=1"
cases=($(for d in /Users/kristof/Projects/scratch-623/dumps/*/t0c1_t1c1_k1.bin; do echo dump:$d; done))
echo "[stage] approx-chol: ${#cases} blocks x 6 arms" >&2
python3 $H/run.py /Users/kristof/Projects/scratch-623/results/within-shift/blocks.jsonl 5 3 "$ARMS_B" $cases -- 4
echo "[stage] within: 7 panels x 6 arms" >&2
python3 $H/within_run.py /Users/kristof/Projects/scratch-623/results/within-shift/within.jsonl 5 3 "$ARMS_W" /Users/kristof/Projects/scratch-623/panels/*.npz
echo "[stage] done" >&2
