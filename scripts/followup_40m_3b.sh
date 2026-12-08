#!/bin/sh
# Does base quality keep paying off at 40M? Runs after scripts/scaling_40m_tokens.sh 3000 has finished (waits for its DONE).
#   1) common eval of the new base (compare with 40M@1B and 300M@1B in reports/common-eval-v2.jsonl)
#   2) 1-epoch SFT (lr 2e-4, the 40M recipe) on BOTH template splits, scored on that split's held-out set and v2.
# Usage: PYTHONPATH=src sh scripts/followup_40m_3b.sh
set -u
BASE=checkpoints/ivy-40m-scale-3000M-lr-2.4e-3
until [ -f "$BASE/DONE" ]; do sleep 300; done
echo "=== follow-up start $(date -u +%FT%TZ)"
.venv/bin/python scripts/common_eval.py --out reports/common-eval-v2.jsonl configs/ivy-40m.json "$BASE/latest.pt"
EPOCHS=1 DATA=data/sft/v1-train.jsonl EVALS="sft_heldout sft_indist v2" \
  sh scripts/sft_dryrun.sh 40m-3b-v1train-1ep configs/ivy-40m.json "$BASE/latest.pt" 2e-4
EPOCHS=1 DATA=data/sft/v1-train-s2.jsonl EVALS="sft_heldout_s2 v2" \
  sh scripts/sft_dryrun.sh 40m-3b-s2-1ep configs/ivy-40m.json "$BASE/latest.pt" 2e-4
echo "=== follow-up end $(date -u +%FT%TZ)"
