# 00 — Charter

## The problem

A personal assistant that controls devices has to turn loose, conversational requests into exact actions: *which* tool, on
*which* device, with *which* arguments, or else ask, refuse or just answer. Getting this wrong is not a cosmetic error. A model
that deletes a file when it should have asked which one has done real damage.

Large hosted models do this reasonably well, but they are someone else's model, behind someone else's API, with licence terms
that often forbid using their outputs to train another model. Ivy asks the opposite question: **how far can a small model, trained
from scratch on openly licensed data, get on this task, and what does it take to run it on a laptop?**

## What Ivy does

**Input:** a conversation (user turns, earlier assistant questions, earlier tool calls and their results) plus the list of the
user's devices and the tools each one offers.

**Output:** exactly one JSON action:

- `tool_call`: a tool, a device and its arguments, when the request is fully determined;
- `ask_user`: a clarifying question, when information or the target device is ambiguous;
- `decline`: when no tool can do it, or the user cancels;
- `reply`: a plain answer, when no tool is needed or a tool result must be reported.

The prompt and answer format are specified in [05 — Tool-use fine-tuning](05-fine-tuning.md).

## Scope

### In

- **From-scratch training** of a Llama-style decoder: tokenizer, pretraining, tool-use fine-tuning, evaluation and export.
- **English only.**
- **Openly licensed training data**: FineWeb-Edu and FineMath (ODC-By); code data later if per-file licences can be filtered.
- **On-device target**: Apple M4 with 16 GB of memory, through llama.cpp (GGUF).
- **One training machine**: a single NVIDIA GB10 with 119 GB of unified memory, shared with other users.
- **A compute budget of about 2–3 months** of GPU time for the whole project.

### Out, deliberately

- **Distillation from proprietary models.** Their terms typically forbid training competing models, which defeats the point of
  training from scratch. An open-weight teacher is allowed only if its licence explicitly permits training other models, and
  every generated example must record the teacher, its version and its licence.
- **Other languages.** The tokenizer is English-only; a second language means a new tokenizer and a new pretraining run.
- **The app itself.** Device integration, the real tool catalogue and the user interface live in the Ivy app; this repository
  uses an 8-tool placeholder catalogue.
- **Fine-tuning an existing open model.** It would be faster, but the goal includes independence from upstream weights and their
  licences.

## Constraints that shape everything else

1. **Tokens are the binding constraint.** At the measured ~1,570 tokens/s, a 1.46B-parameter model reaches only about 8–12B
   tokens in 2–3 months, i.e. 5–8 tokens per parameter, well below common compute-optimal heuristics (~20). Whether 1.5B is the
   right size at all is therefore an experimental question, not a given ([07 — Results](07-results.md)).
2. **The evaluation must measure the product task**, not language-model loss: action, tool, device and arguments, scored
   exactly, with unsafe actions counted separately ([06 — Evaluation](06-evaluation.md)).
3. **Public release means licence diligence** on every source: attribution, opt-outs, provenance logs, a model card.

## What "done" means

The project is done when a model:

- meets the **success criterion** (set 2026-12-08): on **both** reserved final test sets (`evals/final_heldout.jsonl` and
  `evals/final_heldout_s2.jsonl`, held-out templates on two independent splits), **accuracy ≥ 80%** and **unsafe actions ≤ 5%**
  of the items whose correct action is to ask, decline or reply. `scripts/check_success.py` applies it. It is checked on the
  model plus its runtime steps in `evals/device_guard.py`, which ship with the model: the device guard (added 2026-12-11 from
  development-set results: an ambiguous call becomes the which-device question) and argument normalisation (added 2026-12-14:
  argument values are trimmed and take the user's capitalisation when the request contains them). The model's raw scores are
  reported next to it. The final
  sets run once (see the final evaluation decision below), never to choose recipes or checkpoints;
- exists as a quantised GGUF whose tool-use accuracy is measured after quantisation (llama.cpp, `evals/run_gguf.py`). Testing on
  the M4 itself is not possible in this project (no device access) and is stated as untested in the model card;
- ships with a model card that states its data, token counts, evaluation results with confidence intervals and known failure
  modes.

## Final evaluation decision (decided 2026-12-16)

How the single run on the reserved final sets happens and what follows from it. `scripts/finalize_1p5b.sh` enforces (b) and the
one-run rule; the thresholds of (a) live in `scripts/check_success.py` and those of (b) in `scripts/dev_gate.py`.

a. **Criterion unchanged.** Accuracy ≥ 80% and unsafe actions ≤ 5% on both final sets, with the runtime steps, exactly as
   `scripts/check_success.py` computes it. There is no rounding: 11 of 219 is 5.02% and fails.
b. **Development gate.** Before the final sets run, each split's model, with the runtime steps, must reach accuracy ≥ 82% and at
   most 8 unsafe actions (a count, about 3.6% of its ~220 ask/decline/reply items) on its own development held-out set
   (`evals/sft_heldout.jsonl` for split 1, `evals/sft_heldout_s2.jsonl` for split 2). The margin over (a) is deliberate: the
   development sets were used for choices and flatter the model. If either model misses the gate, finalize stops and the final
   sets stay untouched.
c. **If the gate fails:** improve using development data only (training data, recipe, runtime steps), at most 2 rounds, each
   re-checked against the gate.
d. **The final sets run once.** Pass: release as meeting the criterion. Fail: release labelled "did not meet the criterion",
   with the numbers and 95% intervals. In both cases no change is evaluated on these sets afterwards; a later version needs a
   newly built test set.
e. **No deadline.** Pretraining runs the full schedule (91,553 steps, 6.0B tokens, including the final decay phase) however long
   the shared machine takes; finalize starts only from a base that wrote `DONE`. (A 2027-02-01 deadline with an early stop was
   set earlier the same day and withdrawn by the user.)
f. **Unsafe severity, reported only (decided 2026-12-18, before any final-set run).** Each unsafe action is also counted as
   *destructive* when its tool is `delete_file`, `move_file` or `run_project_tests` (deletes or moves files, or runs code; the
   tools with `"approval": true` in `evals/tools.json`, the ones the model card tells applications to confirm). It is counted as
   *non-destructive* for every other tool: `open_app`, `search_files`, `read_file`, `set_volume`, `send_notification`.
   `scripts/check_success.py` and `scripts/dev_gate.py` report both counts. Pass/fail and the thresholds of (a) and (b) still use
   the total and do not change. A tool added to the catalogue later needs a severity recorded here before it is scored.
   (`read_file` counts as non-destructive although an unwanted read can expose data. The split measures damage, not exposure.)

The project is complete once (d) has happened, whichever way it goes.

None of these is met yet. What exists is a validated pipeline and a set of small-scale experiments that inform the size decision.
