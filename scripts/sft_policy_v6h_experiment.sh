#!/bin/sh
# v6h: v6c with half the teacher policy rows (one row per teacher request instead of two). At 300M, v6c fixed the policy
# categories (missing-argument questions 2 -> 29 of 29, unsafe 16.9% -> 9.1% on split 1) but lost tool calls: it asked which
# device when only one device had the tool (unique_capability 44 -> 30 of 53) and answered "Done." without calling. This tests
# whether those losses follow the dose. 300M only, both splits; runs after scripts/sft_policy_v6c_experiment.sh.
# Usage: PYTHONPATH=src sh scripts/sft_policy_v6h_experiment.sh
set -u
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
until grep -q "=== policy v6c experiment end" checkpoints/sft_policy_v6c_experiment.log 2>/dev/null; do sleep 300; done
echo "=== policy v6h experiment start $(date -u +%FT%TZ)"
for s in "" "-s2"; do  # first row of each distinct teacher request
  .venv/bin/python -c "
import json, sys
seen = set()
for l in open('data/sft/policy-teacher$s.jsonl'):
    t = json.loads(l)['messages'][-1]['content']
    if t not in seen:
        seen.add(t); sys.stdout.write(l)" > data/sft/policy-teacher-half$s.jsonl
done
cat data/sft/v5-train.jsonl data/sft/policy-teacher-half.jsonl > data/sft/v6h-train.jsonl
cat data/sft/v5-train-s2.jsonl data/sft/policy-teacher-half-s2.jsonl > data/sft/v6h-train-s2.jsonl
for f in data/sft/v6h-train.jsonl data/sft/v6h-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 | grep -E '"overlaps"' || exit 1
done
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME DATA EVALS
  until [ "$(avail_gb)" -ge 35 ]; do sleep 120; done
  rm -rf "checkpoints/sft-$1"
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-policy-v6h.log -- \
    env EPOCHS=1 DATA="$2" EVALS="$3" BSZ=8 ACCUM=8 GRAD_CKPT=1 sh scripts/sft_dryrun.sh "$1" configs/ivy-300m.json $B300 1e-4
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 300m-1b-v6htrain-1ep data/sft/v6h-train.jsonl    "sft_heldout sft_indist v2"
run 300m-1b-v6hs2-1ep    data/sft/v6h-train-s2.jsonl "sft_heldout_s2 v2"
echo "=== policy v6h experiment end $(date -u +%FT%TZ)"
