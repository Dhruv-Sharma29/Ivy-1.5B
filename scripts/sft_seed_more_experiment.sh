#!/bin/sh
# Seed noise, continued (after scripts/sft_seed_experiment.sh): two seeds of 40M v5 on split 1 differed by 7.8 points of
# unsafe actions (p = 0.005) at equal accuracy, so single-seed unsafe and per-category differences cannot be trusted. Adds a
# third seed for v5 and v6c and a second seed for v4 (whose v4 -> v5 unsafe drop docs/07-results.md reports), both splits.
# Usage: PYTHONPATH=src sh scripts/sft_seed_more_experiment.sh
set -u
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
until grep -q "=== seed experiment end" checkpoints/sft_seed_experiment.log 2>/dev/null; do sleep 300; done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
run() {  # NAME DATA EVALS SEED
  until [ "$(avail_gb)" -ge 30 ]; do sleep 120; done
  rm -rf "checkpoints/sft-$1"
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-seed.log -- \
    env EPOCHS=1 SEED="$4" DATA="$2" EVALS="$3" sh scripts/sft_dryrun.sh "$1" configs/ivy-40m.json $B40 2e-4
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
echo "=== seed-more experiment start $(date -u +%FT%TZ)"
run 40m-1b-v5train-1ep-seed3  data/sft/v5-train.jsonl     sft_heldout    3
run 40m-1b-v5s2-1ep-seed3     data/sft/v5-train-s2.jsonl  sft_heldout_s2 3
run 40m-1b-v6ctrain-1ep-seed3 data/sft/v6c-train.jsonl    sft_heldout    3
run 40m-1b-v6cs2-1ep-seed3    data/sft/v6c-train-s2.jsonl sft_heldout_s2 3
run 40m-1b-v4train-1ep-seed2  data/sft/v4-train.jsonl     sft_heldout    2
run 40m-1b-v4s2-1ep-seed2     data/sft/v4-train-s2.jsonl  sft_heldout_s2 2
echo "=== seed-more experiment end $(date -u +%FT%TZ)"
