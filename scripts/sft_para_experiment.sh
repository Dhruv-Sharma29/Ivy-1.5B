#!/bin/sh
# Does teacher-paraphrased training data close the held-out gap? Waits for the paraphrase sets (scripts: teacher_paraphrase),
# builds v2-train = template rows + paraphrases for each template split, then fine-tunes the 40M@1B and 300M@1B bases for one
# epoch on each split (same recipes as the template-only runs) and scores that split's held-out set and v2. Each fine-tune runs
# under the memory guard. Compare with sft-40m-1b-{v1train,s2}-1ep and sft-300m-1b-{v1train,s2}-1ep.
# Usage: PYTHONPATH=src sh scripts/sft_para_experiment.sh
set -u
until grep -q "=== v1-train-s2 end" data/teacher_paraphrase.log 2>/dev/null; do sleep 300; done
echo "=== para experiment start $(date -u +%FT%TZ)"
cat data/sft/v1-train.jsonl data/sft/v1-train-para.jsonl > data/sft/v2-train.jsonl
cat data/sft/v1-train-s2.jsonl data/sft/v1-train-s2-para.jsonl > data/sft/v2-train-s2.jsonl
for f in data/sft/v2-train.jsonl data/sft/v2-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 | grep -E '"checked"|"overlaps"' || exit 1
done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS [BSZ ACCUM]
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-para.log -- \
    env EPOCHS=1 DATA="$5" EVALS="$6" BSZ="${7:-16}" ACCUM="${8:-4}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 40m-1b-v2train-1ep   configs/ivy-40m.json  $B40  2e-4 data/sft/v2-train.jsonl    "sft_heldout sft_indist v2"
run 40m-1b-v2s2-1ep      configs/ivy-40m.json  $B40  2e-4 data/sft/v2-train-s2.jsonl "sft_heldout_s2 v2"
run 300m-1b-v2train-1ep  configs/ivy-300m.json $B300 1e-4 data/sft/v2-train.jsonl    "sft_heldout sft_indist v2" 8 8
run 300m-1b-v2s2-1ep     configs/ivy-300m.json $B300 1e-4 data/sft/v2-train-s2.jsonl "sft_heldout_s2 v2" 8 8
echo "=== para experiment end $(date -u +%FT%TZ)"
