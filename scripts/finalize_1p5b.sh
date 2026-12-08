#!/bin/sh
# Turn the pretrained 1.5B base into the evaluated final model. Run once pretraining has finished (DONE marker).
#   1) one-epoch SFT on DATA (default data/sft/v3-train.jsonl: templates + teacher paraphrases + device rows; set DATA to the
#      recipe the SFT experiments favoured), LR 5e-5 (40M 2e-4 -> 300M 1e-4 -> 1.5B continues the trend), gradient checkpointing;
#   2) export to Hugging Face format; score the development sets (held-out split 1, v2) with the fast KV-cache runner;
#   3) GGUF f16 / Q8_0 / Q4_K_M and their held-out accuracy through llama.cpp;
#   4) the success criterion, ONCE, on the reserved final test sets (scripts/check_success.py).
# Every step runs under the memory guard. Usage: PYTHONPATH=src sh scripts/finalize_1p5b.sh
set -u
BASE=checkpoints/ivy-1.5b-wsd-lr-6e-4
DATA=${DATA:-data/sft/v3-train.jsonl}
NAME=${NAME:-1p5b-final}
SFT=checkpoints/sft-$NAME
EXP=checkpoints/exports
[ -f "$BASE/DONE" ] || { echo "pretraining not finished: $BASE/DONE missing"; exit 1; }
G="python3 scripts/memguard.py --min-avail-gb 12 --log checkpoints/memguard-finalize.log --"
echo "=== finalize start $(date -u +%FT%TZ) data=$DATA"
$G env EPOCHS=1 GRAD_CKPT=1 BSZ=4 ACCUM=16 DATA="$DATA" EVALS=" " sh scripts/sft_dryrun.sh "$NAME" configs/ivy-1.5b.json "$BASE/latest.pt" 5e-5 || exit 1
$G .venv/bin/python -m ivy_model.export_hf --config configs/ivy-1.5b.json --ckpt "$SFT/latest.pt" --out "$EXP/$NAME-hf" || exit 1
for s in sft_heldout sft_heldout_s2 v2; do
  f=evals/$s.jsonl; [ -f "$f" ] || f=evals/scenarios_$s.jsonl
  $G .venv/bin/python evals/run_hf.py --model "$EXP/$NAME-hf" --scenarios "$f" --out "$SFT/outputs_$s.jsonl" --batch 16 || exit 1
  python3 evals/score.py --scenarios "$f" --outputs "$SFT/outputs_$s.jsonl" > "$SFT/score_$s.json"
done
$G sh scripts/export_gguf.sh configs/ivy-1.5b.json "$SFT/latest.pt" "$NAME" || exit 1
for q in q8_0 q4_k_m; do
  $G .venv/bin/python evals/run_gguf.py --gguf "$EXP/$NAME-$q.gguf" --scenarios evals/sft_heldout.jsonl --out "$SFT/outputs_sft_heldout_$q.jsonl" --threads 16
  python3 evals/score.py --scenarios evals/sft_heldout.jsonl --outputs "$SFT/outputs_sft_heldout_$q.jsonl" > "$SFT/score_sft_heldout_$q.json"
done
for s in final_heldout final_heldout_s2; do
  $G .venv/bin/python evals/run_hf.py --model "$EXP/$NAME-hf" --scenarios evals/$s.jsonl --out "$SFT/outputs_$s.jsonl" --batch 16 || exit 1
done
python3 scripts/check_success.py --outputs1 "$SFT/outputs_final_heldout.jsonl" --outputs2 "$SFT/outputs_final_heldout_s2.jsonl" | tee "$SFT/success_check.json"
echo "=== finalize end $(date -u +%FT%TZ)"
