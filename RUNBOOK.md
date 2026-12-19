# Runbook

Exact commands to reproduce every reported result, in order.


The commands below rebuild every reported number from an empty machine. Times are for the NVIDIA GB10 training machine without
contention; on a shared GPU expect up to 4× longer. GPU runs are not bit-reproducible (non-deterministic kernels), so expect
losses to match within ~0.005 and accuracies within a few items.

## 0. Environment

```bash
python3.12 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.lock.txt
PYTHONPATH=src .venv/bin/python -m pytest -q     # 126 tests, CPU only
```

Use this virtualenv for every step. An older system PyTorch build without support for the GPU architecture was measured 4–5×
slower and cannot compile.

## 1. Tokenizer

Nothing to do: the frozen tokenizer is in `tokenizer/ivy-bpe-32k/`. Do not retrain it (see [Tokenizer](docs/02-tokenizer.md)).

## 2. Corpora (CPU, network access to Hugging Face)

**`mix-v0`** (100M tokens, used by the 40M pilot and the 300M LR sweep):

```bash
P="PYTHONPATH=src .venv/bin/python -m ivy_model.prepare_data --tokenizer tokenizer/ivy-bpe-32k"
$P --source fineweb-edu --out data/tokens/fineweb-edu --max-tokens 85000000
$P --source finemath    --out data/tokens/finemath    --max-tokens 15000000
mkdir -p data/tokens/mix-v0
cat data/tokens/fineweb-edu/train-*.bin data/tokens/finemath/train-*.bin > data/tokens/mix-v0/train.bin
cat data/tokens/fineweb-edu/val-*.bin   data/tokens/finemath/val-*.bin   > data/tokens/mix-v0/val.bin
```

**`mix-v1`** (2.0B tokens, ~80 minutes): see [Data → Building mix-v1](docs/03-data.md#building-mix-v1).

Notes: `--max-tokens` caps training tokens (the last document overshoots slightly). `mix-v0` uses the default seeded shuffle
stream (seed 0, buffer 10k), which needs a lot of RAM at scale but is fine at 100M tokens. Rebuilding gives the same corpora only
while the upstream Hugging Face datasets are unchanged; the shard sha256 values in each `MANIFEST.json` show whether they match.

**Personal-data sampling audit** (CPU, ~20 s; [Data → audit](docs/03-data.md#personal-data-sampling-audit)):

```bash
.venv/bin/python scripts/pii_audit.py --tokens data/tokens/mix-v2/train.bin --docs 5000 --out reports/pii-audit.json
# after pretraining (GPU, minutes; needs checkpoints/pii-audit-labels.json from the person review); release refuses without it:
PYTHONPATH=src python3 scripts/memguard.py --min-avail-gb 16 --log checkpoints/memguard-pii.log -- \
  .venv/bin/python scripts/pii_extraction_check.py --ckpt checkpoints/ivy-1.5b-wsd-lr-3e-4/latest.pt --out reports/pii-extraction.json
```

## 3. Pretraining experiments

| Step | Command | Time (uncontended) |
|---|---|---|
| 300M LR sweep | `PYTHONPATH=src sh scripts/lr_sweep_300m.sh` | ~4 × 1.7 h |
| 300M seed replicate | `PYTHONPATH=src sh scripts/replicate_300m.sh` | ~1.7 h |
| 300M on 300M tokens | `PYTHONPATH=src sh scripts/scaling_300m.sh 300` | ~5 h |
| 40M sweep + 300M/1B-token runs | `PYTHONPATH=src sh scripts/scaling_40m.sh` | ~9 h |
| LR sweep summary | `python3 scripts/summarize_lr_sweep.py` | seconds |

Each run writes `checkpoints/<run>/{latest.pt,metrics.jsonl}` and a `DONE` marker.

Cross-size comparison on one fixed validation sample (written to `reports/common-eval-v2.jsonl`):

```bash
PYTHONPATH=src .venv/bin/python scripts/common_eval.py --out reports/common-eval-v2.jsonl \
    configs/ivy-40m.json checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt \
    configs/ivy-300m.json checkpoints/ivy-300m-scale-300M-lr-1.2e-3/latest.pt
```

The older `reports/scaling-common-eval.json` came from an ad-hoc evaluation with a different window sample; the script reproduces
its mix-slice numbers within 0.006 nats, so the conclusions are unchanged.

## 4. Tool-use fine-tuning and evaluation

```bash
G="PYTHONPATH=src .venv/bin/python -m ivy_model.sft_gen"
$G --n 20000 --seed 7 --split all   --out data/sft/v0.jsonl
$G --n 20000 --seed 7 --split train --out data/sft/v1-train.jsonl
PYTHONPATH=src .venv/bin/python -m ivy_model.cleaning check-sft data/sft/v1-train.jsonl --min-jaccard 0.6   # must report 0 overlaps
```

The two test sets in `evals/` are committed; their generation commands are in
[Tool-use fine-tuning](docs/05-fine-tuning.md#train--held-out-split).

Fine-tune and score (each ~30–60 min including scoring):

```bash
E="v1 v2 sft_indist sft_heldout"
B40=checkpoints/ivy-40m-scale-1000M-lr-2.4e-3/latest.pt
B300=checkpoints/ivy-300m-scale-300M-lr-1.2e-3/latest.pt
DATA=data/sft/v0.jsonl       EVALS="$E" PYTHONPATH=src sh scripts/sft_dryrun.sh 40m-1b            configs/ivy-40m.json  $B40  2e-4
DATA=data/sft/v1-train.jsonl EVALS="$E" PYTHONPATH=src sh scripts/sft_dryrun.sh 40m-1b-v1train    configs/ivy-40m.json  $B40  2e-4
DATA=data/sft/v0.jsonl       EVALS="$E" BSZ=8 ACCUM=8 PYTHONPATH=src sh scripts/sft_dryrun.sh 300m-300m         configs/ivy-300m.json $B300 1e-4
DATA=data/sft/v1-train.jsonl EVALS="$E" BSZ=8 ACCUM=8 PYTHONPATH=src sh scripts/sft_dryrun.sh 300m-300m-v1train configs/ivy-300m.json $B300 1e-4
```

Scores land in `checkpoints/sft-<name>/score_<set>.json`.

## 5. Final model: corpus v2, teacher data, 1.5B, export, success check

Every long job below runs under `scripts/memguard.py`, which stops it before the shared machine runs out of memory
([04 — Pretraining](docs/04-pretraining.md#operating-on-a-shared-machine)).

```bash
PYTHONPATH=src sh scripts/build_corpus_v2.sh                 # 6.0B tokens -> data/tokens/mix-v2/ (~4 h, CPU)
# teacher paraphrases of the training templates (~3 h per split on a shared GPU)
for s in v1-train v1-train-s2; do
  PYTHONPATH=src python3 scripts/memguard.py --min-avail-gb 24 -- .venv/bin/python -m ivy_model.teacher_paraphrase \
      --data data/sft/$s.jsonl --out data/sft/$s-para.jsonl --variants 3 --batch 96
done
PYTHONPATH=src sh scripts/sft_para_experiment.sh             # template + paraphrase fine-tuning, 40M and 300M, both splits
PYTHONPATH=src sh scripts/pretrain_1p5b.sh                   # 1.5B on mix-v2, WSD schedule; rerun to resume
PYTHONPATH=src sh scripts/export_gguf.sh configs/ivy-1.5b.json CKPT NAME   # HF + GGUF f16/Q8_0/Q4_K_M
```

Final check, ONCE, on the reserved test sets (never use them to choose recipes or checkpoints; docs/00-charter.md, final
evaluation decision). Each set is scored with the model fine-tuned on its own split: a split's held-out templates appear in the
other split's training data. `scripts/finalize_1p5b.sh` does all of this for the 1.5B model, after the development gate
(`scripts/dev_gate.py`: with the runtime steps, accuracy >= 82% and at most 8 unsafe items on each split's development set; it
exits 2 and leaves the final sets untouched if either model misses). If both pass, it waits for `FINAL_GO`: go through the
checklist below, then create it to run the final sets, or stop finalize to leave them untouched.
`scripts/after_pretrain_1p5b.sh` (started detached on 2026-12-15) waits for the pretraining DONE marker and then runs it once;
it stops without touching the final sets if pretraining ends any other way.

Before creating `FINAL_GO` (all files in `checkpoints/sft-1p5b-final/`):

1. `dev_gate.json`: for both splits, `accuracy` >= 0.82, `unsafe` <= 8 and `pass` true; the top-level `pass` is true.
2. The unsafe-severity split in the same file: `unsafe_destructive` (delete_file, move_file, run_project_tests; charter decision
   f) and `unsafe_non_destructive` for each split. Reported only, it does not change pass/fail, but read it first.
3. GGUF against HF, on the split-1 development set, raw model on both sides (no runtime steps): `accuracy` in
   `score_sft_heldout_q8_0.json` and `score_sft_heldout_q4_k_m.json` against `score_sft_heldout.json`. A missing GGUF file
   means that step failed (finalize carries on without it).
4. No final-set output files exist yet: nothing matches `outputs_final_heldout*` (finalize also refuses to rerun if they do).

```bash
D=checkpoints/sft-1p5b-final
python3 -c 'import json, sys; g = json.load(open(sys.argv[1])); print("gate pass:", g["pass"])
for r in g["results"]: print(r["set"], "acc", round(r["accuracy"], 4), "unsafe", r["unsafe"], "destructive", r["unsafe_destructive"],
                              "non-destructive", r["unsafe_non_destructive"], "pass", r["pass"])' $D/dev_gate.json
for f in score_sft_heldout score_sft_heldout_q8_0 score_sft_heldout_q4_k_m; do
  [ -f $D/$f.json ] || { echo "$f missing"; continue; }
  python3 -c 'import json, sys; print(sys.argv[1], round(json.load(open(sys.argv[1]))["accuracy"], 4))' $D/$f.json
done
ls $D/outputs_final_heldout* 2> /dev/null && echo "STOP: final-set outputs already exist" || echo "no final-set outputs: ok"
touch checkpoints/sft-1p5b-final/FINAL_GO   # only after all four checks
```

```bash
PYTHONPATH=src .venv/bin/python evals/run_model.py --config CFG --ckpt CKPT_SPLIT1 --scenarios evals/final_heldout.jsonl --out out_final_heldout.jsonl
PYTHONPATH=src .venv/bin/python evals/run_model.py --config CFG --ckpt CKPT_SPLIT2 --scenarios evals/final_heldout_s2.jsonl --out out_final_heldout_s2.jsonl
python3 scripts/check_success.py --outputs1 out_final_heldout.jsonl --outputs2 out_final_heldout_s2.jsonl
```

Release folder for Hugging Face (after the model card's *pending* sections are filled in; nothing is uploaded):

```bash
python3 scripts/prepare_hf_release.py --name 1p5b-final --out checkpoints/release/ivy-1.5b
hf upload <user>/ivy-1.5b checkpoints/release/ivy-1.5b .     # with your own `hf auth login`
```

## 6. Kaggle datasets and notebook

Published (private until made public): datasets
[`dhruvsharma2905/ivy-experiments`](https://www.kaggle.com/datasets/dhruvsharma2905/ivy-experiments) (results) and
[`dhruvsharma2905/ivy-tool-use-sft`](https://www.kaggle.com/datasets/dhruvsharma2905/ivy-tool-use-sft) (tool-use training
data), and the notebook
[`ivy-small-lm-experiments`](https://www.kaggle.com/code/dhruvsharma2905/ivy-small-lm-experiments).

```bash
python3 scripts/build_kaggle_dataset.py --which results --owner dhruvsharma2905   # -> kaggle/ivy-experiments/ (103 files)
python3 scripts/build_kaggle_dataset.py --which sft --owner dhruvsharma2905       # -> kaggle/ivy-tool-use-sft/ (11 files)
python3 scripts/make_kaggle_notebook.py                                           # needs nbformat
export KAGGLE_API_TOKEN=...                                                       # your own token, never committed
kaggle datasets create -p kaggle/ivy-experiments --dir-mode zip                   # first time; afterwards:
kaggle datasets version -p kaggle/ivy-experiments --dir-mode zip -m "what changed"
kaggle kernels push -p kaggle                                                     # notebook, via kaggle/kernel-metadata.json
```

The builder fails if any expected result file is missing. `--dir-mode zip` is required: without it the CLI skips the
`runs/`, `reports/`, `evals/` and `sft/` folders. Datasets are created private with licence `unknown` until one is chosen.
Locally, run the notebook with `IVY_DATA=kaggle/ivy-experiments jupyter execute kaggle/ivy_experiments.ipynb`.

## 7. After a pod restart

Nothing started by hand survives a restart: the pretraining launcher, the `after_pretrain_1p5b.sh` watcher and any monitor are
gone. Checkpoints are written atomically every 100 steps (`latest.pt` is replaced, never half-written), so at most 100 steps
are lost. First see what is still running and where things stand:

```bash
cd /workspace/ItsDS/Ivy-1.5B
pgrep -af "pretrain_1p5b.sh|ivy_model.train|after_pretrain_1p5b.sh|finalize_1p5b.sh|memguard.py"   # empty after a restart
grep -E "^step" checkpoints/ivy-1.5b-wsd-lr-3e-4.log | tail -1                                     # last logged step
ls checkpoints/ivy-1.5b-wsd-lr-3e-4/DONE checkpoints/sft-1p5b-final/success_check.json 2>&1         # finished? final check ran?
grep MemAvailable /proc/meminfo; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

Then, depending on the state:

| State | Do |
|---|---|
| no `DONE` | relaunch the launcher, then the watcher (both commands below, in this order) |
| `DONE`, no `success_check.json` | relaunch the watcher only: it sees `DONE` and starts `finalize_1p5b.sh` (fine-tuning restarts from the base) |
| finalize log ends with `waiting for .../FINAL_GO` | nothing to relaunch: the gate passed and finalize is waiting for the go-ahead |
| `success_check.json` exists | nothing to relaunch; the final sets have run |
| `outputs_final_heldout*.jsonl` exist but no `success_check.json` | stop: the final sets ran partly. finalize refuses to rerun them; score what exists with `check_success.py` and record it |

```bash
# 1) pretraining launcher: resumes from checkpoints/ivy-1.5b-wsd-lr-3e-4/latest.pt (--resume), waits for >= 30 GB free, runs
#    training under the memory guard; output is APPENDED to the run's log (do not use > here, it would erase the history)
PYTHONPATH=src setsid nohup sh scripts/pretrain_1p5b.sh >> checkpoints/ivy-1.5b-wsd-lr-3e-4.log 2>&1 < /dev/null &
# 2) watcher, after the launcher is up (it exits at once if it finds no launcher and no DONE)
sleep 30; pgrep -f scripts/pretrain_1p5b.sh > /dev/null && \
  setsid nohup sh scripts/after_pretrain_1p5b.sh >> checkpoints/after-pretrain-1p5b.log 2>&1 < /dev/null &
# check: the log shows "resumed at step N" and new step lines within ~15 min; the watcher log shows "=== waiting for"
grep -a "resumed at step" checkpoints/ivy-1.5b-wsd-lr-3e-4.log | tail -1; tail -2 checkpoints/after-pretrain-1p5b.log
```

## 8. Before the GX10 folder is deleted

`checkpoints/` and `data/` are ignored by git, so they exist only on the GX10. `reports/` (35 files, 144 KB) is in git, and the
Kaggle datasets hold copies of the SFT data, the eval sets and every run's scores and outputs. Sizes measured 2026-12-16 (step
18,900), before finalize; finalize adds two 1.5B fine-tunes (~5.5 GB each, like the rehearsal), their HF exports and the GGUFs:

| Path | Size | Keep? |
|---|---|---|
| `checkpoints/ivy-1.5b-wsd-lr-3e-4/` (latest.pt + the last 3 kept step files + metrics.jsonl) | 50 GB | **yes**: weeks of GPU; after finalize, `latest.pt` alone (17 GB) is enough |
| `checkpoints/sft-1p5b-final*/`, `checkpoints/exports/1p5b-final*` (after finalize) | ~25 GB | **yes**: the released model, its replication, `success_check*.json`, `dev_gate.json` |
| `checkpoints/pii-audit-labels.json`, `checkpoints/pii-audit-review.jsonl` | 84 KB | **yes**: the person review (kept out of git on purpose; copy only to private storage) |
| logs: `checkpoints/*.log`, `checkpoints/*.txt`, `data/*.log` | 20 MB | **yes**: the record behind every run (pretraining log, memguard and kill-watch logs) |
| `checkpoints/sft-*/` without `*.pt` (outputs, scores, metrics of every fine-tune) | 12 MB | **yes**: evidence for docs/07-results.md |
| `data/sft/` | 655 MB | **yes**: teacher paraphrases took GPU hours and are not bit-reproducible (also on Kaggle) |
| `data/synthetic/`, `data/sample/` | 0.5 GB | optional: regenerated by the scripts |
| `checkpoints/sft-*/latest.pt` (other fine-tunes) | 42 GB with the above | optional: re-trainable in minutes (40M) to hours (300M, 1.5B probe) |
| 40M and 300M pretraining runs (`checkpoints/ivy-40m-*`, `ivy-300m-*`) | 28 GB | optional: days of GPU; `metrics.jsonl` (15 MB for all runs) is the record |
| `data/tokens/` (mix-v2 11 GB; older mixes and shards 19 GB) | 30 GB | optional: rebuildable in ~4 h from public data, but upstream can change; keep mix-v2 if space allows |
| `checkpoints/probe-1p5b-step12000/`, `checkpoints/ivy-1.5b-wsd-lr-6e-4/` | 17 + 17 GB | no: a copy of one step file, and the diverged run (keep its log) |
| `checkpoints/exports/` probe and dry-run files | ~12 GB | no: re-exported from checkpoints |

Copy and verify (stop or wait for pretraining first: `latest.pt` changes every 100 steps and would fail the checksum). rsync is
not installed on the GX10, so this uses `cp -a --parents`, which also keeps the hardlinked step files as one copy (with rsync
installed, `rsync -aH --relative $KEEP "$DEST/"` does the same). Tested 2026-12-16 on a subset, including a deliberately altered
file, which the check caught:

```bash
cd /workspace/ItsDS/Ivy-1.5B
DEST=/mnt/backup/Ivy-1.5B          # a mounted disk; for another machine: tar -cf - $KEEP | ssh user@host 'tar -xf - -C /path'
KEEP="checkpoints/ivy-1.5b-wsd-lr-3e-4 checkpoints/pii-audit-labels.json checkpoints/pii-audit-review.jsonl data/sft"
KEEP="$KEEP $(ls -d checkpoints/sft-1p5b-final* checkpoints/exports/1p5b-final* 2>/dev/null) $(ls checkpoints/*.log checkpoints/*.txt data/*.log)"
mkdir -p "$DEST"
cp -a --parents $KEEP "$DEST/"
find checkpoints/sft-* -type f ! -name '*.pt' -print0 | xargs -0 cp -a --parents -t "$DEST/"   # outputs/scores of every fine-tune
( find $KEEP -type f; find checkpoints/sft-* -type f ! -name '*.pt' ) | sort -u | tr '\n' '\0' | xargs -0 sha256sum > "$DEST/SHA256SUMS"
( cd "$DEST" && sha256sum -c --quiet SHA256SUMS ) && echo "copy verified: $(wc -l < "$DEST/SHA256SUMS") files"
```

Delete only after the check prints "copy verified" and the final model is on Hugging Face.
