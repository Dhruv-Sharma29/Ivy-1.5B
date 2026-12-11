#!/bin/sh
# 1.5B pretraining on mix-v2 (6.0B tokens, 85/15 FineWeb-Edu / FineMath), run under the memory guard.
#   LR 3e-4. The first run used 6e-4 (a power-law fit of the tuned LRs, 40M 2.4e-3 and 300M 1.2e-3, predicts ~7e-4) and
#   diverged at step 3,329 (gradient norm 2.7M, loss 3.4 -> 9.4; an earlier 43k spike near step 1,500 it survived): too high
#   for 65k-token batches at this size. Kept in checkpoints/ivy-1.5b-wsd-lr-6e-4 for the record.
#   Safeguards: updates whose gradient norm exceeds 8x the recent median are skipped (Adam state untouched); the checkpoints
#   of every 1,000th step are kept (last 3) for rolling back; a val loss 0.5 above the best stops the run (exit 3, not retried).
#   WSD schedule (warmup 500, constant, cosine decay over the last 20%): the run can be shortened before its decay by rerunning
#   with a smaller STEPS; it resumes and decays earlier. Default STEPS = 91,553 (6.0B tokens at 65,536 tokens/step).
#   micro-batch 4 x accum 8, gradient checkpointing, compiled: ~27 GB peak, ~1,570 tokens/s uncontended.
# Waits (if needed) for the corpus build and the teacher paraphrasing to finish, so the three never compete for memory.
# If the memory guard stops it (137), or something outside the run kills it with SIGKILL (247: the guard passes on -9), it waits
# for >= 30 GB available and resumes from the last checkpoint (up to 1,000 times: outside kills come in bursts).
# Usage: PYTHONPATH=src sh scripts/pretrain_1p5b.sh        (rerun to resume)
set -u
STEPS=${STEPS:-91553}
OUT=checkpoints/ivy-1.5b-wsd-lr-3e-4
[ -f "$OUT/DONE" ] && { echo "already done"; exit 0; }
until grep -q "=== corpus v2 end" data/build_corpus_v2.log 2>/dev/null; do sleep 300; done
until grep -q "=== v1-train-s2 end" data/teacher_paraphrase.log 2>/dev/null; do sleep 300; done
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
for attempt in $(seq 1 1000); do
  until [ "$(avail_gb)" -ge 30 ]; do sleep 120; done   # (re)start only with comfortable headroom
  echo "=== 1.5B attempt $attempt start $(date -u +%FT%TZ) steps=$STEPS avail=$(avail_gb)GB"
  python3 scripts/memguard.py --min-avail-gb 10 --log checkpoints/memguard-1p5b.log -- \
    .venv/bin/python -u -m ivy_model.train --config configs/ivy-1.5b.json \
    --data data/tokens/mix-v2/train.bin --val-data data/tokens/mix-v2/val.bin --out "$OUT" \
    --steps "$STEPS" --lr 3e-4 --warmup 500 --schedule wsd --decay-frac 0.2 --micro-bsz 4 --accum 8 \
    --grad-ckpt --compile --ckpt-every 100 --resume --seed 1234 \
    --skip-gnorm-factor 8 --keep-every 1000 --keep-last 3 --stop-val-rise 0.5
  rc=$?
  echo "=== 1.5B attempt $attempt end $(date -u +%FT%TZ) exit=$rc"
  if [ $rc -eq 0 ]; then touch "$OUT/DONE"; exit 0; fi
  [ $rc -eq 137 ] || [ $rc -eq 247 ] || exit $rc   # only kills are retried; real failures stop here
  sleep 600
done
echo "=== 1.5B gave up after 1000 stops"; exit 1
