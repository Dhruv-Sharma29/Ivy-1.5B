#!/bin/sh
# v6c: v6 with the teacher rows re-filtered (teacher_policy --recheck) after the overlap guard learned containment: v6 kept
# requests such as "could you start something for me, please?" that hold a held-out turn word for word, which inflated its
# missing-argument score. Same four fine-tunes as v4-v6, under the memory guard; the 300M runs use gradient checkpointing (same
# batch, less memory) so they fit next to the 1.5B pretraining, and every run waits for headroom before it starts.
# Usage: PYTHONPATH=src sh scripts/sft_policy_v6c_experiment.sh
set -u
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
echo "=== policy v6c experiment start $(date -u +%FT%TZ)"
cat data/sft/v5-train.jsonl data/sft/policy-teacher.jsonl > data/sft/v6c-train.jsonl
cat data/sft/v5-train-s2.jsonl data/sft/policy-teacher-s2.jsonl > data/sft/v6c-train-s2.jsonl
for f in data/sft/v6c-train.jsonl data/sft/v6c-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 | grep -E '"overlaps"' || exit 1
done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS MIN_AVAIL_GB [BSZ ACCUM GRAD_CKPT]
  until [ "$(avail_gb)" -ge "$7" ]; do sleep 120; done
  rm -rf "checkpoints/sft-$1"
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-policy-v6c.log -- \
    env EPOCHS=1 DATA="$5" EVALS="$6" BSZ="${8:-16}" ACCUM="${9:-4}" GRAD_CKPT="${10:-}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? $(date -u +%FT%TZ)"
}
run 40m-1b-v6ctrain-1ep   configs/ivy-40m.json  $B40  2e-4 data/sft/v6c-train.jsonl    "sft_heldout sft_indist v2" 30
run 40m-1b-v6cs2-1ep      configs/ivy-40m.json  $B40  2e-4 data/sft/v6c-train-s2.jsonl "sft_heldout_s2 v2"         30
run 300m-1b-v6ctrain-1ep  configs/ivy-300m.json $B300 1e-4 data/sft/v6c-train.jsonl    "sft_heldout sft_indist v2" 35 8 8 1
run 300m-1b-v6cs2-1ep     configs/ivy-300m.json $B300 1e-4 data/sft/v6c-train-s2.jsonl "sft_heldout_s2 v2"         35 8 8 1
echo "=== policy v6c experiment end $(date -u +%FT%TZ)"
