#!/bin/sh
# Does slot randomisation fix the wrong-argument errors? v4-train = v3-train with ~30% of rows' argument values replaced by random
# same-shape values (ivy_model.slot_augment). Same four fine-tunes as the paraphrase and device experiments, under the memory guard.
# Usage: PYTHONPATH=src sh scripts/sft_slots_experiment.sh
set -u
echo "=== slots experiment start $(date -u +%FT%TZ)"
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS [BSZ ACCUM]
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-slots.log -- \
    env EPOCHS=1 DATA="$5" EVALS="$6" BSZ="${7:-16}" ACCUM="${8:-4}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 40m-1b-v4train-1ep   configs/ivy-40m.json  $B40  2e-4 data/sft/v4-train.jsonl    "sft_heldout sft_indist v2"
run 40m-1b-v4s2-1ep      configs/ivy-40m.json  $B40  2e-4 data/sft/v4-train-s2.jsonl "sft_heldout_s2 v2"
run 300m-1b-v4train-1ep  configs/ivy-300m.json $B300 1e-4 data/sft/v4-train.jsonl    "sft_heldout sft_indist v2" 8 8
run 300m-1b-v4s2-1ep     configs/ivy-300m.json $B300 1e-4 data/sft/v4-train-s2.jsonl "sft_heldout_s2 v2" 8 8
echo "=== slots experiment end $(date -u +%FT%TZ)"
