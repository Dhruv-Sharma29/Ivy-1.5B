#!/bin/sh
# Seed noise: every fine-tuning comparison so far is one seed per cell. Repeat the 40M v5 and v6c fine-tunes with a second
# seed on both template splits, so a difference between data versions can be set against the difference between two seeds of
# the same data. Small runs (~10 GB); each waits for headroom and runs under the memory guard.
# Usage: PYTHONPATH=src sh scripts/sft_seed_experiment.sh
set -u
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
run() {  # NAME DATA EVALS
  until [ "$(avail_gb)" -ge 30 ]; do sleep 120; done
  rm -rf "checkpoints/sft-$1"
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-seed.log -- \
    env EPOCHS=1 SEED=2 DATA="$2" EVALS="$3" sh scripts/sft_dryrun.sh "$1" configs/ivy-40m.json $B40 2e-4
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
echo "=== seed experiment start $(date -u +%FT%TZ)"
run 40m-1b-v5train-1ep-seed2  data/sft/v5-train.jsonl     "sft_heldout"
run 40m-1b-v5s2-1ep-seed2     data/sft/v5-train-s2.jsonl  "sft_heldout_s2"
run 40m-1b-v6ctrain-1ep-seed2 data/sft/v6c-train.jsonl    "sft_heldout"
run 40m-1b-v6cs2-1ep-seed2    data/sft/v6c-train-s2.jsonl "sft_heldout_s2"
echo "=== seed experiment end $(date -u +%FT%TZ)"
