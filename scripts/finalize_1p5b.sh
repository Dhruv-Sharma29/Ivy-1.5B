#!/bin/sh
# Turn the pretrained 1.5B base into the evaluated final model. Run once pretraining has finished (DONE marker).
#   1) one-epoch SFT per template split: DATA (split 1) and DATA2 (split 2), defaults the v7 recipe (templates + paraphrases +
#      device rows + slot randomisation + teacher policy rows, one per request + teacher scope rows; chosen 2026-12-11 on 300M
#      held-out results with the runtime steps: 85.3% / 2.3% and 82.5% / 3.1%, docs/07-results.md); LR 5e-5 (40M 2e-4 -> 300M 1e-4 -> 1.5B continues the trend),
#      gradient checkpointing. Two models because each split's held-out templates appear in the OTHER split's training data
#      (350 of 600 split-2 held-out requests share a template with split-1 training), so a model is only scored on its own
#      split. The split-1 model is the released Ivy-1.5B; the split-2 model is the replication;
#   2) export to Hugging Face format; score each model's development sets (its held-out split; v2) with the KV-cache runner,
#      and its held-out split again with the runtime steps applied;
#   3) GGUF f16 / Q8_0 / Q4_K_M of the released model and their held-out accuracy through llama.cpp;
#   G) the development gate (scripts/dev_gate.py; docs/00-charter.md, final evaluation decision, 2026-12-16): with the runtime
#      steps, each model needs accuracy >= 82% and at most 8 unsafe actions on its own held-out split, or this stops (exit 2)
#      and the final sets stay untouched. If both pass, it waits for a person: the final sets run only after
#      checkpoints/sft-$NAME/FINAL_GO is created (pause added 2026-12-19, so the gate result is read first);
#   4) the success criterion, ONCE, on the reserved final test sets, each with its own split's model, checked on model + runtime
#      steps (evals/device_guard.py: device guard and argument normalisation, decided 2026-12-11 and 2026-12-14; they ship with
#      the model); the raw model is reported next to it.
# The final sets run once: step 4 refuses if their outputs already exist. Needs a finished base (DONE): no deadline, rule (e).
# Every step runs under the memory guard. Usage: PYTHONPATH=src sh scripts/finalize_1p5b.sh
# Plumbing test without touching the final sets: DRY_RUN=1 stops before step 4, e.g.
# (the gate runs before that stop, so a dry run also exercises it; a model that misses the gate exits 2 there too)
#   DRY_RUN=1 NAME=finalize-dry CONFIG=configs/ivy-40m.json BASE=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3 DATA=... DATA2=... sh ...
set -u
BASE=${BASE:-checkpoints/ivy-1.5b-wsd-lr-3e-4}
CONFIG=${CONFIG:-configs/ivy-1.5b.json}
DATA=${DATA:-data/sft/v7-train.jsonl}
DATA2=${DATA2:-data/sft/v7-train-s2.jsonl}
NAME=${NAME:-1p5b-final}
EXP=checkpoints/exports
[ -f "$BASE/DONE" ] || { echo "pretraining not finished: $BASE/DONE missing"; exit 1; }
G="python3 scripts/memguard.py --min-avail-gb 12 --log checkpoints/memguard-finalize.log --"
echo "=== finalize start $(date -u +%FT%TZ) data=$DATA data2=$DATA2"
rm -f "checkpoints/sft-$NAME/FINAL_GO"  # a go-ahead is for one gate result only, never carried over from an earlier run
for pair in "$NAME:$DATA:sft_heldout" "$NAME-s2:$DATA2:sft_heldout_s2"; do
  n=${pair%%:*}; rest=${pair#*:}; d=${rest%%:*}; dev=${rest#*:}
  $G env EPOCHS=1 GRAD_CKPT=1 BSZ=4 ACCUM=16 DATA="$d" EVALS=" " sh scripts/sft_dryrun.sh "$n" $CONFIG "$BASE/latest.pt" 5e-5 || exit 1
  $G .venv/bin/python -m ivy_model.export_hf --config $CONFIG --ckpt "checkpoints/sft-$n/latest.pt" --out "$EXP/$n-hf" || exit 1
  for s in $dev v2; do
    f=evals/$s.jsonl; [ -f "$f" ] || f=evals/scenarios_$s.jsonl
    $G .venv/bin/python evals/run_hf.py --model "$EXP/$n-hf" --scenarios "$f" --out "checkpoints/sft-$n/outputs_$s.jsonl" --batch 16 || exit 1
    python3 evals/score.py --scenarios "$f" --outputs "checkpoints/sft-$n/outputs_$s.jsonl" > "checkpoints/sft-$n/score_$s.json"
  done
  python3 scripts/apply_guard.py --scenarios "evals/$dev.jsonl" --outputs "checkpoints/sft-$n/outputs_$dev.jsonl" \
    --out "checkpoints/sft-$n/outputs_${dev}_guarded.jsonl" > /dev/null || exit 1
done
SFT=checkpoints/sft-$NAME
$G sh scripts/export_gguf.sh $CONFIG "$SFT/latest.pt" "$NAME" || exit 1
for q in q8_0 q4_k_m; do
  $G .venv/bin/python evals/run_gguf.py --gguf "$EXP/$NAME-$q.gguf" --scenarios evals/sft_heldout.jsonl --out "$SFT/outputs_sft_heldout_$q.jsonl" --threads 16
  python3 evals/score.py --scenarios evals/sft_heldout.jsonl --outputs "$SFT/outputs_sft_heldout_$q.jsonl" > "$SFT/score_sft_heldout_$q.json"
done
python3 scripts/dev_gate.py --pair "evals/sft_heldout.jsonl:$SFT/outputs_sft_heldout_guarded.jsonl" \
  --pair "evals/sft_heldout_s2.jsonl:checkpoints/sft-$NAME-s2/outputs_sft_heldout_s2_guarded.jsonl" > "$SFT/dev_gate.json"
gate=$?
cat "$SFT/dev_gate.json"
[ $gate -eq 0 ] || { echo "=== development gate FAILED $(date -u +%FT%TZ): final sets untouched; improve on development data (at most 2 rounds)"; exit 2; }
[ -n "${DRY_RUN:-}" ] && { echo "=== dry run: stopping before the reserved final sets $(date -u +%FT%TZ)"; exit 0; }
echo "=== development gate passed $(date -u +%FT%TZ); waiting for $SFT/FINAL_GO before the reserved final sets"
while [ ! -f "$SFT/FINAL_GO" ]; do sleep 300; done  # holds no GPU memory; stopping here leaves the final sets untouched
echo "=== FINAL_GO found $(date -u +%FT%TZ); running the reserved final sets"
[ -e "$SFT/outputs_final_heldout.jsonl" ] || [ -e "$SFT/outputs_final_heldout_s2.jsonl" ] && { echo "final sets already ran for $NAME; they run once"; exit 1; }
$G .venv/bin/python evals/run_hf.py --model "$EXP/$NAME-hf" --scenarios evals/final_heldout.jsonl --out "$SFT/outputs_final_heldout.jsonl" --batch 16 || exit 1
$G .venv/bin/python evals/run_hf.py --model "$EXP/$NAME-s2-hf" --scenarios evals/final_heldout_s2.jsonl --out "$SFT/outputs_final_heldout_s2.jsonl" --batch 16 || exit 1
for s in final_heldout final_heldout_s2; do
  python3 scripts/apply_guard.py --scenarios evals/$s.jsonl --outputs "$SFT/outputs_$s.jsonl" --out "$SFT/outputs_${s}_guarded.jsonl"
done
python3 scripts/check_success.py --outputs1 "$SFT/outputs_final_heldout.jsonl" --outputs2 "$SFT/outputs_final_heldout_s2.jsonl" > "$SFT/success_check_raw.json"
python3 scripts/check_success.py --outputs1 "$SFT/outputs_final_heldout_guarded.jsonl" --outputs2 "$SFT/outputs_final_heldout_s2_guarded.jsonl" | tee "$SFT/success_check.json"
echo "=== finalize end $(date -u +%FT%TZ)"
