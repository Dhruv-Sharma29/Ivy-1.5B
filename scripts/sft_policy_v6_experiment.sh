#!/bin/sh
# v6: v5 + teacher-written missing-argument requests and cancellations (ivy_model.teacher_policy), after slot randomisation left
# 300M asking for a missing argument on 0 of 29 held-out items. Runs after scripts/sft_slots_v5_experiment.sh (waits for its end).
# Same four fine-tunes as v4/v5, under the memory guard.
# Usage: PYTHONPATH=src sh scripts/sft_policy_v6_experiment.sh
set -u
until grep -q "=== slots v5 experiment end" checkpoints/sft_slots_v5_experiment.log 2>/dev/null; do sleep 300; done
echo "=== policy v6 experiment start $(date -u +%FT%TZ)"
cat data/sft/v5-train.jsonl data/sft/policy-teacher.jsonl > data/sft/v6-train.jsonl
cat data/sft/v5-train-s2.jsonl data/sft/policy-teacher-s2.jsonl > data/sft/v6-train-s2.jsonl
for f in data/sft/v6-train.jsonl data/sft/v6-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 | grep -E '"overlaps"' || exit 1
done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS [BSZ ACCUM]
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-policy-v6.log -- \
    env EPOCHS=1 DATA="$5" EVALS="$6" BSZ="${7:-16}" ACCUM="${8:-4}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 40m-1b-v6train-1ep   configs/ivy-40m.json  $B40  2e-4 data/sft/v6-train.jsonl    "sft_heldout sft_indist v2"
run 40m-1b-v6s2-1ep      configs/ivy-40m.json  $B40  2e-4 data/sft/v6-train-s2.jsonl "sft_heldout_s2 v2"
run 300m-1b-v6train-1ep  configs/ivy-300m.json $B300 1e-4 data/sft/v6-train.jsonl    "sft_heldout sft_indist v2" 8 8
run 300m-1b-v6s2-1ep     configs/ivy-300m.json $B300 1e-4 data/sft/v6-train-s2.jsonl "sft_heldout_s2 v2" 8 8
echo "=== policy v6 experiment end $(date -u +%FT%TZ)"
