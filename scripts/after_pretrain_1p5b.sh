#!/bin/sh
# Start the final pipeline by itself when 1.5B pretraining finishes: waits for the DONE marker that scripts/pretrain_1p5b.sh
# writes only after a clean exit at the last step, then runs scripts/finalize_1p5b.sh ONCE (fine-tunes, exports, GGUF and the
# single success check on the reserved final sets). If the pretraining launcher stops without DONE (divergence stop, a real
# failure, or 1,000 kills), this exits without touching the final sets, so a person can look first.
# Usage (detached, survives the shell): setsid nohup sh scripts/after_pretrain_1p5b.sh > checkpoints/after-pretrain-1p5b.log 2>&1 &
set -u
BASE=checkpoints/ivy-1.5b-wsd-lr-3e-4
echo "=== waiting for $BASE/DONE since $(date -u +%FT%TZ)"
while [ ! -f "$BASE/DONE" ]; do
  if ! pgrep -f "scripts/pretrain_1p5b.sh" > /dev/null; then
    sleep 60  # the launcher touches DONE just before it exits
    [ -f "$BASE/DONE" ] && break
    echo "=== pretraining launcher stopped without DONE $(date -u +%FT%TZ); not finalizing"; exit 1
  fi
  sleep 600
done
[ -f checkpoints/sft-1p5b-final/success_check.json ] && { echo "=== final check already ran; not running it twice"; exit 1; }
echo "=== pretraining DONE; finalize start $(date -u +%FT%TZ)"
PYTHONPATH=src sh scripts/finalize_1p5b.sh
echo "=== finalize exit=$? $(date -u +%FT%TZ)"
