#!/bin/sh
# 40M at the best 40M LR (2.4e-3) for N million tokens of mix-v1 (2.0B-token corpus; budgets above 2,000M repeat data).
# Same recipe as scripts/scaling_40m.sh (65,536 tokens/step, warmup 100, cosine to 10%, bf16, compiled, seed 1234, micro-bsz 8 x accum 4);
# only the number of steps changes, so the cosine schedule spans the whole run.
# Usage: PYTHONPATH=src sh scripts/scaling_40m_tokens.sh 3000   # tokens in millions (3000 -> 45,776 steps)
set -u
M=${1:?tokens in millions}
STEPS=$(python3 -c "print(round($M*1e6/65536))")
OUT=checkpoints/ivy-40m-scale-${M}M-lr-2.4e-3
[ -f "$OUT/DONE" ] && { echo "already done"; exit 0; }
echo "=== 40M scaling ${M}M start $(date -u +%FT%TZ) steps=$STEPS"
.venv/bin/python -u -m ivy_model.train --config configs/ivy-40m.json \
  --data data/tokens/mix-v1/train.bin --val-data data/tokens/mix-v1/val.bin --out "$OUT" \
  --steps "$STEPS" --lr 2.4e-3 --warmup 100 --micro-bsz 8 --accum 4 --ckpt-every 500 --compile --resume --seed 1234 \
  && touch "$OUT/DONE"
echo "=== 40M scaling ${M}M end $(date -u +%FT%TZ) exit=$?"
