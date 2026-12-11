# Pretraining

Source: [`src/ivy_model/train.py`](../src/ivy_model/train.py). A single-GPU training loop with full-state checkpoints and
deterministic data order.

## Recipe

| Setting | Value |
|---|---|
| Objective | next-token cross-entropy on 2,048-token windows |
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1 on parameters with 2+ dimensions (none on norm weights) |
| Schedule | linear warmup (100 steps), then cosine decay to 10% of the peak LR |
| Gradient clipping | global norm 1.0 (the logged `gnorm` is before clipping) |
| Precision | bf16 autocast, fp32 master weights |
| Batch | micro-batch × accumulation × 2,048 = 65,536 tokens per step (8 × 4 or 4 × 8) |
| Peak LR | 2.4e-3 for 40M, 1.2e-3 for 300M (tuned at ~100M tokens); 3e-4 for 1.5B (untuned; 6e-4 diverged, see below) |

## Running

```bash
PYTHONPATH=src .venv/bin/python -u -m ivy_model.train --config configs/ivy-300m.json \
    --data data/tokens/mix-v1/train.bin --val-data data/tokens/mix-v1/val.bin \
    --out checkpoints/my-run --steps 4578 --lr 1.2e-3 --warmup 100 \
    --micro-bsz 4 --accum 8 --ckpt-every 500 --compile --resume --seed 1234
```

| Flag | Default | Meaning |
|---|---|---|
| `--config` | required | model config JSON |
| `--data`, `--val-data` | required / none | `uint16` token files |
| `--out` | required | checkpoint directory (`latest.pt`, `metrics.jsonl`) |
| `--steps` | required | optimizer steps; tokens = steps × 65,536 at the default batch |
| `--lr`, `--warmup` | 3e-4, 100 | peak LR and warmup steps |
| `--micro-bsz`, `--accum` | 8, 4 | sequences per micro-batch, micro-batches per step |
| `--seq-len` | 2048 | window length |
| `--seed` | 1234 | controls init and data order |
| `--ckpt-every` | 500 | checkpoint interval (steps) |
| `--resume` | off | continue from `--out/latest.pt` if present |
| `--val-batches` | 32 | validation micro-batches per evaluation |
| `--compile` | off | `torch.compile` each block (needs the CUDA 13 stack) |
| `--grad-ckpt` | off | gradient checkpointing per block: less activation memory, ~20% slower |
| `--schedule`, `--decay-frac` | cosine, 0.2 | `wsd` = warmup, constant LR, cosine decay over the last `decay-frac` of `--steps` |
| `--precision`, `--attn-block` | bf16, 0 | legacy speed options; keep the defaults on the current stack |
| `--skip-gnorm-factor` | 0 (off) | skip an update whose gradient norm exceeds this × the median of the last 200 applied steps |
| `--keep-every`, `--keep-last` | 0 (off), 3 | also keep the checkpoint of every N-th step as `step-NNNNNN.pt` (the last K), for rolling back |
| `--stop-val-rise` | 0 (off) | exit with code 3 when the validation loss exceeds the best so far by this much |

With the default cosine schedule, choose `--steps` so the schedule spans the whole run: a token budget needs its own run, not a
checkpoint taken from the middle of a longer one. For open-ended runs (the 1.5B model) use `--schedule wsd`: the learning rate
stays at its peak until the last `--decay-frac` of `--steps`, so a run can be shortened before its decay begins by resuming with a
smaller `--steps`; the decay then starts earlier and the run still ends at the floor.

## The 1.5B run

[`scripts/pretrain_1p5b.sh`](../scripts/pretrain_1p5b.sh): `mix-v2` (6.0B tokens), 91,553 steps of 65,536 tokens, WSD schedule
(warmup 500, decay over the last 20%), micro-batch 4 × accumulation 8 with gradient checkpointing, checkpoint every 100 steps,
under the memory guard; it resumes automatically after outside kills. About 84 steps per hour, so the full budget takes about 45
days of uninterrupted training.

**The first attempt diverged.** A power-law fit of the tuned LRs (40M 2.4e-3, 300M 1.2e-3) predicted ~7e-4 for 1.46B, and the
run used 6e-4. It survived one gradient-norm spike of 43,000 between steps 1,000 and 2,000, then at step 3,321 the norm (normally
~0.3) jumped to 24 and 302, reached 2.7 million at step 3,331, and the loss rose from 3.4 to 9.4 within 15 steps (validation
3.41 at step 3,250, 8.95 at step 3,350). Clipping bounds each update but still feeds the spike's direction into Adam's moment
estimates. Only `latest.pt` was kept, and it was already post-spike, so the run was restarted from scratch on 2026-12-11 (about
41 hours of training lost; the diverged run stays in `checkpoints/ivy-1.5b-wsd-lr-6e-4` for the record).

The restart uses LR 3e-4 (published 1-1.5B models train at 2-4e-4 with far larger batches than 65k tokens) and three
safeguards: `--skip-gnorm-factor 8`, `--keep-every 1000 --keep-last 3` and `--stop-val-rise 0.5` (exit 3, which the launcher
does not retry).

## Outputs

- `latest.pt`: model and optimizer state, step, tokens seen, config digest and the CPU/CUDA RNG states. Written to a temporary
  file and renamed, so a crash never leaves a half-written checkpoint. About 3.4 GB at 300M (optimizer state included).
- `metrics.jsonl`: one line per step (`step, loss, gnorm, tokens, lr`, plus `skipped: true` for a skipped update) and one per
  evaluation (`step, val_loss`).
- `step-NNNNNN.pt` with `--keep-every`: hard links to the checkpoint of that step. `latest.pt` is replaced by renaming a new
  file, so the link keeps the old one without copying it (about 17.5 GB each at 1.5B).

## Deterministic resume

Each batch is a pure function of `(seed, step)`, so a resumed run sees exactly the batches an uninterrupted run would.
`tests/test_resume.py` checks this on CPU. On GPU, results are not bit-identical because kernels are non-deterministic; a resumed
run matches an uninterrupted one within that noise (checked with a `kill -9` during the 40M pilot).

## Validation loss: what is comparable

`evaluate()` averages the loss over a fixed set of validation windows, so values within one run are comparable. The windows
depend on `--micro-bsz`, though, so **runs with different micro-batch sizes are measured on different windows** (differences up to
~0.03 nats). For comparisons across runs and model sizes, use the common evaluation in
[`reports/scaling-common-eval.json`](../reports/scaling-common-eval.json): 96 windows × 4 × 2,048 tokens of `mix-v1` validation
text, reported for web, math and the mix.

## Experiment scripts

| Script | What it runs |
|---|---|
| [`scripts/lr_sweep_300m.sh`](../scripts/lr_sweep_300m.sh) | 300M at 3e-4, 6e-4, 1.2e-3, 2.4e-3 for 1,500 steps (98.3M tokens, `mix-v0`) |
| [`scripts/replicate_300m.sh`](../scripts/replicate_300m.sh) | the best 300M LR again with seed 4321 |
| [`scripts/scaling_300m.sh`](../scripts/scaling_300m.sh) | 300M at 1.2e-3 for N million tokens of `mix-v1` |
| [`scripts/scaling_40m.sh`](../scripts/scaling_40m.sh) | 40M LR sweep on `mix-v1`, then the best LR at 300M and 1B tokens |
| [`scripts/summarize_lr_sweep.py`](../scripts/summarize_lr_sweep.py) | writes `reports/lr-sweep-300m.json` |

The four pretraining scripts skip runs that already have a `DONE` marker, so they can be restarted safely.

## Operating on a shared machine

The GB10's 119 GB of memory is unified: GPU allocations count against system RAM, and running out of it can take the whole
machine down. Every long job therefore runs under [`scripts/memguard.py`](../scripts/memguard.py), which stops the job's process
group when available memory falls below a per-job threshold (teacher generation 24 GB, corpus building 16 GB, fine-tuning 14 GB,
pretraining 10 GB, so the least important job goes first). Training resumes from its last checkpoint;
[`scripts/pretrain_1p5b.sh`](../scripts/pretrain_1p5b.sh) does so automatically once memory recovers. Before launching a job, check `free -g` and the
running GPU processes. Prefer `--micro-bsz 4 --accum 8` at 300M (~13 GB instead of ~19 GB, same batch). The corpus build sets a
`ulimit -v` cap so that a runaway job fails instead of pushing other users' processes out.
