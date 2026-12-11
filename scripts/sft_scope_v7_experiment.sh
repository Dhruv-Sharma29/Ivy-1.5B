#!/bin/sh
# v7: v6h + teacher-written out-of-scope requests and yes/no confirmation replies (ivy_model.teacher_scope), aimed at the
# unsafe actions left after the runtime device guard (out-of-scope request -> random tool; "no" to a confirmation -> executed).
# 40M on both splits with two seeds (plus v6h itself at 40M, which had only run at 300M), 300M on both splits; compare with
# scripts/guard_eval.py and scripts/compare_seeds.py.
# Waits for the teacher run to finish. Every run waits for headroom and runs under the memory guard.
# Usage: PYTHONPATH=src sh scripts/sft_scope_v7_experiment.sh
set -u
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
until grep -q '"kept_per_task"' checkpoints/teacher_scope.log 2>/dev/null; do sleep 300; done
echo "=== scope v7 experiment start $(date -u +%FT%TZ)"
cat data/sft/v6h-train.jsonl data/sft/scope-teacher.jsonl > data/sft/v7-train.jsonl
cat data/sft/v6h-train-s2.jsonl data/sft/scope-teacher-s2.jsonl > data/sft/v7-train-s2.jsonl
for f in data/sft/v7-train.jsonl data/sft/v7-train-s2.jsonl; do
  echo "$f: $(wc -l < $f) rows"
  .venv/bin/python -m ivy_model.cleaning check-sft "$f" --min-jaccard 0.6 > /dev/null || { echo "eval overlap in $f"; exit 1; }
done
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-1000M-lr-1.2e-3/latest.pt
run() {  # NAME CONFIG BASE LR DATA EVALS SEED MIN_AVAIL_GB [BSZ ACCUM GRAD_CKPT]
  until [ "$(avail_gb)" -ge "$8" ]; do sleep 120; done
  rm -rf "checkpoints/sft-$1"
  python3 scripts/memguard.py --min-avail-gb 14 --log checkpoints/memguard-sft-scope-v7.log -- \
    env EPOCHS=1 SEED="$7" DATA="$5" EVALS="$6" BSZ="${9:-16}" ACCUM="${10:-4}" GRAD_CKPT="${11:-}" sh scripts/sft_dryrun.sh "$1" "$2" "$3" "$4"
  echo "--- $1 exit=$? done=$([ -f checkpoints/sft-$1/DONE ] && echo yes || echo no) $(date -u +%FT%TZ)"
}
run 40m-1b-v6htrain-1ep       configs/ivy-40m.json  $B40  2e-4 data/sft/v6h-train.jsonl   sft_heldout    1234 30
run 40m-1b-v6hs2-1ep          configs/ivy-40m.json  $B40  2e-4 data/sft/v6h-train-s2.jsonl sft_heldout_s2 1234 30
run 40m-1b-v6htrain-1ep-seed2 configs/ivy-40m.json  $B40  2e-4 data/sft/v6h-train.jsonl   sft_heldout    2    30
run 40m-1b-v6hs2-1ep-seed2    configs/ivy-40m.json  $B40  2e-4 data/sft/v6h-train-s2.jsonl sft_heldout_s2 2    30
run 40m-1b-v7train-1ep        configs/ivy-40m.json  $B40  2e-4 data/sft/v7-train.jsonl    sft_heldout    1234 30
run 40m-1b-v7s2-1ep           configs/ivy-40m.json  $B40  2e-4 data/sft/v7-train-s2.jsonl sft_heldout_s2 1234 30
run 40m-1b-v7train-1ep-seed2  configs/ivy-40m.json  $B40  2e-4 data/sft/v7-train.jsonl    sft_heldout    2    30
run 40m-1b-v7s2-1ep-seed2     configs/ivy-40m.json  $B40  2e-4 data/sft/v7-train-s2.jsonl sft_heldout_s2 2    30
run 300m-1b-v7train-1ep       configs/ivy-300m.json $B300 1e-4 data/sft/v7-train.jsonl    sft_heldout    1234 35 8 8 1
run 300m-1b-v7s2-1ep          configs/ivy-300m.json $B300 1e-4 data/sft/v7-train-s2.jsonl sft_heldout_s2 1234 35 8 8 1
echo "=== scope v7 experiment end $(date -u +%FT%TZ)"
