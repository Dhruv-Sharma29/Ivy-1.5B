#!/bin/sh
# Do extra device-lookup rows help on top of teacher paraphrases? Runs after scripts/sft_para_experiment.sh (waits for its end).
# v3-train = v2-train (templates + paraphrases) + 8,000 unique_capability / ask_device rows from the same template split
# (sft_gen --only). Same four fine-tunes as the paraphrase experiment, so v2 vs v3 isolates the device rows.
# Usage: PYTHONPATH=src sh scripts/sft_device_experiment.sh
set -u
until grep -q "=== para experiment end" checkpoints/sft_para_experiment.log 2>/dev/null; do sleep 300; done
echo "=== device experiment start $(date -u +%FT%TZ)"
cat data/sft/v2-train.jsonl data/sft/v1-train-device.jsonl > data/sft/v3-train.jsonl
cat data/sft/v2-train-s2.jsonl data/sft/v1-train-s2-device.jsonl > data/sft/v3-train-s2.jsonl
for f in data/sft/v3-train.jsonl data/sft/v3-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 | grep -E '"overlaps"' || exit 1
done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS [BSZ ACCUM]
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-device.log -- \
    env EPOCHS=1 DATA="$5" EVALS="$6" BSZ="${7:-16}" ACCUM="${8:-4}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 40m-1b-v3train-1ep   configs/ivy-40m.json  $B40  2e-4 data/sft/v3-train.jsonl    "sft_heldout sft_indist v2"
run 40m-1b-v3s2-1ep      configs/ivy-40m.json  $B40  2e-4 data/sft/v3-train-s2.jsonl "sft_heldout_s2 v2"
run 300m-1b-v3train-1ep  configs/ivy-300m.json $B300 1e-4 data/sft/v3-train.jsonl    "sft_heldout sft_indist v2" 8 8
run 300m-1b-v3s2-1ep     configs/ivy-300m.json $B300 1e-4 data/sft/v3-train-s2.jsonl "sft_heldout_s2 v2" 8 8
echo "=== device experiment end $(date -u +%FT%TZ)"
