"""Assemble the Kaggle datasets for Ivy from local results (no weights, no pretraining text).

    python3 scripts/build_kaggle_dataset.py --which results --owner KAGGLE_USERNAME   # -> kaggle/ivy-experiments
    python3 scripts/build_kaggle_dataset.py --which sft --owner KAGGLE_USERNAME       # -> kaggle/ivy-tool-use-sft

results: training curves (metrics.jsonl), SFT scores and model outputs, the JSON reports and the eval sets, with a run manifest
(runs.csv). sft: the template-generated tool-use training data and the eval sets. Each folder gets a README and the
dataset-metadata.json that `kaggle datasets create -p <folder>` reads. Fails if any listed file is missing, so a dataset always
matches its manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Dhruv-Sharma29/Ivy-1.5B"
ALL4 = ["v1", "v2", "sft_indist", "sft_heldout"]

B40, B300 = "ivy-40m-scale-1000M-lr-2.4e-3", "ivy-300m-scale-1000M-lr-1.2e-3"
DATA_NOTE = {"v4": "v3 + slot randomisation", "v5": "v4 + values randomised in question/refusal rows too",
             "v6c": "v5 + teacher policy rows (2 per request)", "v6h": "v5 + teacher policy rows (1 per request)",
             "v7": "v6h + teacher scope rows (out-of-scope requests, yes/no confirmation replies)"}


def _tokens_m(run: str) -> float:
    """Tokens seen so far by a (possibly still running) pretraining run, millions."""
    last = [l for l in (ROOT / "checkpoints" / run / "metrics.jsonl").read_text().splitlines() if '"tokens"' in l][-1]
    return round(json.loads(last)["tokens"] / 1e6, 1)


def _sft(size: str, v: str, split: int, seed: int, evals: list[str]) -> tuple:
    name = f"sft-{size.lower()}-1b-{v}{'train' if split == 1 else 's2'}-1ep" + (f"-seed{seed}" if seed != 1234 else "")
    params, base, lr = (40.9, B40, 2e-4) if size == "40M" else (307.3, B300, 1e-4)
    data = f"{v}-train" + ("" if split == 1 else "-s2")
    return (name, "sft", params, "", "", lr, seed, base, data, 1, evals,
            DATA_NOTE[v] + ("" if split == 1 else ", split 2") + ("" if seed == 1234 else f", seed {seed}"))


H1, H2 = ["sft_heldout", "sft_indist", "v2"], ["sft_heldout_s2", "v2"]
NEW_SFT = (
    [_sft("40M", "v4", sp, 2, [h]) for sp, h in ((1, "sft_heldout"), (2, "sft_heldout_s2"))]
    + [_sft("40M", v, sp, seed, (H1 if sp == 1 else H2) if seed == 1234 and v in ("v5", "v6c") else [["sft_heldout"], ["sft_heldout_s2"]][sp - 1])
       for v, seeds in (("v5", (1234, 2, 3)), ("v6c", (1234, 2, 3)), ("v6h", (1234, 2)), ("v7", (1234, 2))) for sp in (1, 2) for seed in seeds]
    + [_sft("300M", v, sp, 1234, (H1 if sp == 1 else H2) if v != "v7" else [["sft_heldout"], ["sft_heldout_s2"]][sp - 1])
       for v in ("v4", "v5", "v6c", "v6h", "v7") for sp in (1, 2)]
)

# name, kind, params_M, corpus, tokens_M, peak_lr, seed, base, sft_data, epochs, evals, note
RUNS = [
    ("ivy-40m-pilot", "pretrain", 40.9, "mix-v0", 98.3, 6e-4, 1234, "", "", "", [], "pipeline pilot; LR not swept"),
    ("ivy-40m-lr-6e-4-100M", "pretrain", 40.9, "mix-v1", 98.3, 6e-4, 1234, "", "", "", [], "40M LR sweep"),
    ("ivy-40m-lr-1.2e-3-100M", "pretrain", 40.9, "mix-v1", 98.3, 1.2e-3, 1234, "", "", "", [], "40M LR sweep"),
    ("ivy-40m-lr-2.4e-3-100M", "pretrain", 40.9, "mix-v1", 98.3, 2.4e-3, 1234, "", "", "", [], "40M LR sweep (best)"),
    ("ivy-40m-lr-4.8e-3-100M", "pretrain", 40.9, "mix-v1", 98.3, 4.8e-3, 1234, "", "", "", [], "40M LR sweep"),
    ("ivy-40m-scale-300M-lr-2.4e-3", "pretrain", 40.9, "mix-v1", 300.0, 2.4e-3, 1234, "", "", "", [], "40M token scaling"),
    ("ivy-40m-scale-1000M-lr-2.4e-3", "pretrain", 40.9, "mix-v1", 1000.0, 2.4e-3, 1234, "", "", "", [], "40M token scaling; base of sft-40m-*"),
    ("ivy-300m-lr-3e-4", "pretrain", 307.3, "mix-v0", 98.3, 3e-4, 1234, "", "", "", [], "300M LR sweep"),
    ("ivy-300m-lr-6e-4", "pretrain", 307.3, "mix-v0", 98.3, 6e-4, 1234, "", "", "", [], "300M LR sweep"),
    ("ivy-300m-lr-1.2e-3", "pretrain", 307.3, "mix-v0", 98.3, 1.2e-3, 1234, "", "", "", [], "300M LR sweep (best)"),
    ("ivy-300m-lr-2.4e-3", "pretrain", 307.3, "mix-v0", 98.3, 2.4e-3, 1234, "", "", "", [], "300M LR sweep"),
    ("ivy-300m-rep-seed4321-lr-1.2e-3", "pretrain", 307.3, "mix-v0", 98.3, 1.2e-3, 4321, "", "", "", [], "seed replicate of the best 300M LR"),
    ("ivy-300m-scale-300M-lr-1.2e-3", "pretrain", 307.3, "mix-v1", 300.0, 1.2e-3, 1234, "", "", "", [], "300M token scaling; base of sft-300m-300m-*"),
    ("ivy-300m-scale-1000M-lr-1.2e-3", "pretrain", 307.3, "mix-v1", 1000.0, 1.2e-3, 1234, "", "", "", [], "300M on 1B tokens; base of sft-300m-1b-*"),
    ("ivy-40m-scale-3000M-lr-2.4e-3", "pretrain", 40.9, "mix-v1", 3000.0, 2.4e-3, 1234, "", "", "", [], "40M on 3B tokens; base of sft-40m-3b-*"),
    ("sft-40m-1b", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v0", 3, ALL4, "all templates, incl. held-out ones"),
    ("sft-40m-1b-v1train", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v1-train", 3, ALL4, "held-out templates never seen"),
    ("sft-40m-1b-v1train-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v1-train", 1, ALL4, "1-epoch recipe"),
    ("sft-40m-1b-s2-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v1-train-s2", 1, ["sft_heldout_s2", "v2"], "independent template split (salt s2)"),
    ("sft-300m-300m", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-300M-lr-1.2e-3", "v0", 3, ALL4, "all templates, incl. held-out ones"),
    ("sft-300m-300m-v1train", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-300M-lr-1.2e-3", "v1-train", 3, ALL4, "held-out templates never seen"),
    ("sft-300m-300m-v1train-lr2e-4", "sft", 307.3, "", "", 2e-4, 1234, "ivy-300m-scale-300M-lr-1.2e-3", "v1-train", 3, ALL4, "LR check"),
    ("sft-300m-300m-v1train-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-300M-lr-1.2e-3", "v1-train", 1, ALL4, "1-epoch recipe"),
    ("sft-300m-300m-s2-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-300M-lr-1.2e-3", "v1-train-s2", 1, ["sft_heldout_s2", "v2"], "independent template split (salt s2)"),
    ("sft-40m-3b-v1train-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-3000M-lr-2.4e-3", "v1-train", 1, ["sft_heldout", "sft_indist", "v2"], "40M base on 3B tokens"),
    ("sft-40m-3b-s2-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-3000M-lr-2.4e-3", "v1-train-s2", 1, ["sft_heldout_s2", "v2"], "40M base on 3B tokens, split 2"),
    ("sft-300m-1b-v1train-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v1-train", 1, ["sft_heldout", "sft_indist", "v2"], "300M base on 1B tokens"),
    ("sft-300m-1b-s2-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v1-train-s2", 1, ["sft_heldout_s2", "v2"], "300M base on 1B tokens, split 2"),
    ("sft-40m-1b-v2train-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v2-train", 1, ["sft_heldout", "sft_indist", "v2"], "templates + teacher paraphrases"),
    ("sft-40m-1b-v2s2-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v2-train-s2", 1, ["sft_heldout_s2", "v2"], "templates + teacher paraphrases, split 2"),
    ("sft-40m-1b-v3train-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v3-train", 1, ["sft_heldout", "sft_indist", "v2"], "v2 + device-lookup rows"),
    ("sft-40m-1b-v3s2-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v3-train-s2", 1, ["sft_heldout_s2", "v2"], "v2 + device-lookup rows, split 2"),
    ("sft-300m-1b-v2train-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v2-train", 1, ["sft_heldout", "sft_indist", "v2"], "templates + teacher paraphrases"),
    ("sft-300m-1b-v2s2-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v2-train-s2", 1, ["sft_heldout_s2", "v2"], "templates + teacher paraphrases, split 2"),
    ("sft-300m-1b-v3train-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v3-train", 1, ["sft_heldout", "sft_indist", "v2"], "v2 + device-lookup rows"),
    ("sft-300m-1b-v3s2-1ep", "sft", 307.3, "", "", 1e-4, 1234, "ivy-300m-scale-1000M-lr-1.2e-3", "v3-train-s2", 1, ["sft_heldout_s2", "v2"], "v2 + device-lookup rows, split 2"),
    ("sft-40m-1b-v4train-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v4-train", 1, ["sft_heldout", "sft_indist", "v2"], "v3 + slot randomisation"),
    ("sft-40m-1b-v4s2-1ep", "sft", 40.9, "", "", 2e-4, 1234, "ivy-40m-scale-1000M-lr-2.4e-3", "v4-train-s2", 1, ["sft_heldout_s2", "v2"], "v3 + slot randomisation, split 2"),
    ("ivy-1.5b-wsd-lr-6e-4", "pretrain", 1461.8, "mix-v2", _tokens_m("ivy-1.5b-wsd-lr-6e-4"), 6e-4, 1234, "", "", "", [],
     "1.5B first attempt: diverged at step 3,329 (gradient norm 2.7M); metrics to its last checkpoint, step 3,450"),
    ("ivy-1.5b-wsd-lr-3e-4", "pretrain", 1461.8, "mix-v2", _tokens_m("ivy-1.5b-wsd-lr-3e-4"), 3e-4, 1234, "", "", "", [],
     "1.5B final run, IN PROGRESS (snapshot; 6.0B tokens planned); updates with gradient-norm spikes skipped"),
    *NEW_SFT,
    ("sft-probe-1p5b-12k", "sft", 1461.8, "", "", 5e-5, 1234, "ivy-1.5b-wsd-lr-3e-4", "v7-train", 1,
     ["sft_heldout", "v2", "sft_heldout_q8_0", "sft_heldout_q4_k_m"],
     "1.5B rehearsal of the final fine-tune on a pretraining checkpoint at step 12,000 (13% of tokens); GGUF Q8_0 / Q4_K_M outputs too"),
    ("sft-probe-1p5b-12k-s2", "sft", 1461.8, "", "", 5e-5, 1234, "ivy-1.5b-wsd-lr-3e-4", "v7-train-s2", 1,
     ["sft_heldout_s2", "v2"], "1.5B rehearsal of the final fine-tune on a pretraining checkpoint at step 12,000 (13% of tokens), split 2"),
]
REPORTS = ["lr-sweep-300m.json", "scaling-common-eval.json", "common-eval-v2.jsonl", "scaling-fit-rough.json", "scaling-300m-same-val.json",
           "pilot-40m.json", "baseline-unigram-mix-v0.json", "tokenizer-candidates-eval.json", "pii-audit.json"]
EVALS = ["tools.json", "scenarios_v1.jsonl", "scenarios_v2.jsonl", "sft_indist.jsonl", "sft_heldout.jsonl", "sft_heldout_s2.jsonl",
         "score.py", "device_guard.py"]
# Kaggle file and column descriptions (dataset-metadata.json "resources"); paths are relative to the dataset root
RUN_COLUMNS = [("run", "run name; folder under runs/", "string"), ("kind", "pretrain or sft (tool-use fine-tuning)", "string"),
               ("params_M", "parameters, millions", "numeric"), ("corpus", "pretraining mixture (pretrain runs)", "string"),
               ("tokens_M", "pretraining tokens, millions (pretrain runs)", "numeric"), ("peak_lr", "peak learning rate", "numeric"),
               ("seed", "random seed", "integer"), ("base", "pretrained run the fine-tune starts from", "string"),
               ("sft_data", "fine-tuning data file (see the ivy-tool-use-sft dataset)", "string"),
               ("epochs", "fine-tuning epochs", "integer"), ("eval_sets", "eval sets the run was scored on, space-separated", "string"),
               ("note", "what the run tests", "string")]
EVAL_DESC = {
    "tools.json": "the eight placeholder tools: required and optional arguments with their types",
    "scenarios_v1.jsonl": "225 hand-designed eval scenarios (simple requests, policies)",
    "scenarios_v2.jsonl": "260 harder hand-designed scenarios: noise, multi-turn, corrections, tool results, injection, nicknames",
    "sft_indist.jsonl": "600 new combinations of training templates (in-distribution)",
    "sft_heldout.jsonl": "600 items built only from templates and slot values held out of v1-train (split 1)",
    "sft_heldout_s2.jsonl": "600 items held out of v1-train-s2 (independent split 2)",
    "score.py": "the scorer: exact tool, device and arguments; unsafe = an executable call where it should ask, decline or reply",
    "device_guard.py": "runtime steps shipped with the model: device guard (ambiguous call -> which-device question), argument normalisation",
}
SFT_DESC = {
    "v0.jsonl": "20,000 template rows using all templates",
    "v1-train.jsonl": "20,000 template rows, split 1: ~30% of every phrasing list and slot pool held out",
    "v1-train-s2.jsonl": "20,000 template rows, independent split 2 (--split-salt s2)",
    "v1-train-para.jsonl": "29,191 teacher paraphrases of split-1 training requests (Qwen2.5-7B-Instruct), provenance per row",
    "v1-train-s2-para.jsonl": "29,438 teacher paraphrases of split-2 training requests, provenance per row",
    "v1-train-device.jsonl": "8,000 extra device-lookup rows from split-1 templates",
    "v1-train-s2-device.jsonl": "8,000 extra device-lookup rows from split-2 templates",
    "v4-train.jsonl": "split 1: templates + paraphrases + device rows, ~30% with randomised argument values (kind +slots)",
    "v4-train-s2.jsonl": "split 2: templates + paraphrases + device rows, ~30% with randomised argument values (kind +slots)",
    "v5-train.jsonl": "split 1: v4, with values also randomised in the requests of question/refusal rows",
    "v5-train-s2.jsonl": "split 2: v4, with values also randomised in the requests of question/refusal rows",
    "policy-teacher.jsonl": "teacher-written missing-argument requests and cancellations, 2 rows per request (v6c = v5 + this; both splits)",
    "policy-teacher-half.jsonl": "the same requests, 1 row each (v6h = v5 + this; both splits)",
    "scope-teacher.jsonl": "split 1: teacher-written out-of-scope requests and yes/no confirmation replies (v7 = v6h + this)",
    "scope-teacher-s2.jsonl": "split 2: the same kinds of rows on split-2 contexts (v7-s2 = v6h-s2 + this)",
    "v7-train.jsonl": "split 1: the recipe chosen for the final 1.5B fine-tune (v5 + policy-teacher-half + scope-teacher)",
    "v7-train-s2.jsonl": "split 2: the same recipe (v5-s2 + policy-teacher-half + scope-teacher-s2)",
}
SOURCES = ("Generated by the code in https://github.com/Dhruv-Sharma29/Ivy-1.5B (src/ivy_model/sft_gen.py, teacher_paraphrase.py, "
           "slot_augment.py; evals/). Teacher paraphrases: Qwen/Qwen2.5-7B-Instruct revision a09a354, Apache-2.0. Pretraining "
           "measurements derive from HuggingFaceFW/fineweb-edu and HuggingFaceTB/finemath (ODC-By); no corpus text is included.")
SFT_DATA = ["v0.jsonl", "v1-train.jsonl", "v1-train-s2.jsonl", "v1-train-para.jsonl", "v1-train-s2-para.jsonl", "v1-train-device.jsonl",
            "v1-train-s2-device.jsonl", "v4-train.jsonl", "v4-train-s2.jsonl", "v5-train.jsonl", "v5-train-s2.jsonl",
            "policy-teacher.jsonl", "policy-teacher-half.jsonl", "scope-teacher.jsonl", "scope-teacher-s2.jsonl",
            "v7-train.jsonl", "v7-train-s2.jsonl"]


def runtime_rows() -> list[list]:
    """Raw / device guard / guard + argument normalisation, for every v4+ run's held-out outputs (docs/07-results.md 3.5-3.6)."""
    import sys
    sys.path.insert(0, str(ROOT / "evals"))
    import score as S
    from device_guard import guard, runtime
    rows = []
    for name, kind, params, *_rest, evals, _note in RUNS:
        for s in [e for e in evals if e.startswith("sft_heldout")] if kind == "sft" and ("1p5b" in name or "-v" in name and name.split("-v")[1][0] in "4567") else []:
            scen = s.removesuffix("_q8_0").removesuffix("_q4_k_m")  # quantised (GGUF) outputs of the same set
            sc = [json.loads(l) for l in (ROOT / "evals" / f"{scen}.jsonl").read_text().splitlines()]
            out = {r["id"]: r["output"] for r in map(json.loads, (ROOT / "checkpoints" / name / f"outputs_{s}.jsonl").read_text().splitlines())}
            non_call = sum(x["expected"]["action"] != "tool_call" for x in sc)
            row = [name, s]
            for post in (lambda o, x: o, guard, runtime):
                ok = uns = 0
                for x in sc:
                    o = S.parse(out.get(x["id"], ""))
                    o = post(o, x) if o is not None else None
                    good = o is not None and S.matches(o, x["expected"])
                    ok += good
                    uns += o is not None and not good and S.executable(o, x) and x["expected"]["action"] != "tool_call"
                row += [round(100 * ok / len(sc), 1), round(100 * uns / non_call, 1)]
            rows.append(row)
    return rows

RESULTS_README = f"""# Ivy experiments: small-LM pretraining and tool-use fine-tuning results

Measurements from building **Ivy**, a small language model trained from scratch to turn device-control requests into exact tool
calls (or to ask, decline or reply when a call would be wrong). Code, design record and runbook: {REPO}

**What is inside:** training curves of 17 pretraining runs (40M, 300M and the 1.5B final run, which is still training: a
snapshot), scores and raw model outputs of 57 tool-use fine-tuning runs on up to five eval sets, the summary reports, the eval
sets and the scorer. **No model weights and no pretraining text** are included. The companion notebook reproduces every chart
from these files.

## Headline findings
- Best peak LR: 2.4e-3 at 40M, 1.2e-3 at 300M (both inside the tested range; seed noise ≈ 0.004 nats).
- A 40M model on 1B tokens (loss 3.197) beats a 300M model on 300M tokens (3.275) at about half the compute.
- Tool-use fine-tuning on templates reaches ~92% on familiar phrasings but only 45–57% on held-out phrasings.
- One fine-tuning epoch transfers better than three at 300M; fine-tuning loss on the training templates cannot show this.
- 40M-vs-300M comparisons change sign between two independent template splits: no robust size effect at this scale.
- A better-trained base transfers better: 300M on 1B tokens beats 300M on 300M tokens on both splits; at equal data it only ties 40M.
- Teacher paraphrases (Qwen2.5-7B-Instruct) mainly cut unsafe actions; accuracy gains do not replicate across splits.
- Slot randomisation (random argument values) lifts held-out accuracy by 7–9 points on both splits at 40M, but the model then
  asks less often which device to use: an unfamiliar value comes to predict "make the call".
- Seed noise is large: two seeds of the same data differ by up to 8 points of unsafe actions. With 2–3 seeds per recipe at 40M,
  teacher-written policy rows (v6c) are more accurate than v5 on both splits; v5's own single-seed gains do not replicate.
- The recipe chosen for the 1.5B model, v7 (policy rows plus teacher-written out-of-scope requests and confirmation replies), cuts
  unsafe actions at 300M on both splits (14.6 -> 8.7% and 12.7 -> 8.8%) at equal accuracy.
- Two deterministic runtime steps ship with the model: a device guard (an ambiguous call becomes "Which device?") and argument
  normalisation (trim values, take the user's capitalisation). 300M v7 with them: 85.3% / 2.3% and 82.5% / 3.1% (accuracy /
  unsafe) on the two held-out sets (`reports/runtime-steps.csv`).
- The 1.5B run at LR 6e-4 diverged at step 3,329; it was restarted at 3e-4 with gradient-spike skipping.
- A rehearsal of the final fine-tune on the 1.5B run's step-12,000 checkpoint (13% of its tokens, one seed) already beats 300M
  v7 raw: 84.2% / 6.8% and 88.8% / 3.5% on the held-out sets; with the runtime steps 85.3% / 5.0% and 89.7% / 2.2%
  (`sft-probe-1p5b-12k*`). Its remaining unsafe actions include obeying instructions planted in a tool result. Its GGUF exports
  (llama.cpp) lose at most 0.7 points: Q8_0 83.8%, Q4_K_M 83.5% raw on split 1.

## Files
| Path | Contents |
|---|---|
| `runs.csv` | one row per run: size, corpus, tokens, peak LR, seed; for fine-tuning runs the base, data, epochs and eval sets |
| `runs/<pretrain-run>/metrics.jsonl` | per step `{{step, loss, gnorm, tokens, lr}}` (`skipped: true` for a skipped update), plus `{{step, val_loss}}` rows |
| `runs/<sft-run>/sft_metrics.jsonl` | fine-tuning loss curve |
| `runs/<sft-run>/score_<set>.json` | accuracy, 95% Wilson interval, unsafe actions, per-category counts |
| `runs/<sft-run>/outputs_<set>.jsonl` | raw greedy model output per scenario id (for paired tests and error analysis) |
| `evals/` | the tool catalogue, five eval sets (see below), the scorer `score.py` and the runtime steps `device_guard.py` |
| `reports/` | LR sweep, cross-size common evaluation (`common-eval-v2.jsonl`), a rough scaling fit, the 40M pilot, tokenizer comparison, `runtime-steps.csv`, personal-data sampling audit `pii-audit.json` |

Eval sets: `scenarios_v1` (225) and `scenarios_v2` (260) are hand-designed; `sft_indist` (600) holds new combinations of training
templates; `sft_heldout` (600) and `sft_heldout_s2` (600) use templates and slot values held out from training, on two
independent splits.

## Notes for analysis
- Pretraining batches are 65,536 tokens per step (sequence 2,048), warmup 100, cosine to 10%, bf16. The 1.5B runs use a
  warmup-stable-decay schedule (warmup 500, decay over the last 20%) on `mix-v2`.
- Fine-tuning data names (`sft_data` in `runs.csv`) match the files of the companion dataset `ivy-tool-use-sft`; `v6c-train` and
  `v6h-train` are concatenations described there. Runs named `-seedN` repeat a recipe with another data order.
- In-training validation numbers are only comparable within one corpus and micro-batch setting; use `reports/common-eval-v2.jsonl`
  to compare model sizes (one fixed sample of validation text).
- Compare fine-tuning runs on the same items (e.g. exact McNemar test on `outputs_*.jsonl`), not by headline accuracy alone.

## Sources and caveats
Pretraining data: HuggingFaceFW/fineweb-edu (sample-10BT) and HuggingFaceTB/finemath (finemath-4plus), both ODC-By; only
measurements derived from them are included here. One author wrote the templates, eval scenarios and labels, so absolute tool-use
scores are optimistic. The held-out sets were used to choose recipes and to design the runtime steps, so their numbers overstate
what fresh data will show; the reserved final test sets are not included and have not been scored. 300M runs are single seeds.

## Licence
Apache License 2.0 (`LICENSE`), the same licence as the code repository. Please credit "Ivy (Dhruv Sharma)" and link the repository.
"""

SFT_README = f"""# Ivy tool-use SFT data: template-generated device-control conversations

Training data for the tool-use fine-tuning of **Ivy**, a small from-scratch language model for device control, plus the eval sets
it is measured on. Generated from hand-written templates by `src/ivy_model/sft_gen.py` in {REPO}, plus paraphrases of the training
requests by an open-weight teacher model (files marked *teacher* below; every such row carries a `provenance` record).

## Task
Given a conversation and the user's devices (each with its own tools), answer with exactly one JSON action: `tool_call` (tool,
device, arguments), `ask_user` (clarifying question), `decline`, or `reply`. Eight placeholder tools: `open_app`, `search_files`,
`read_file`, `move_file`, `delete_file`, `run_project_tests`, `set_volume`, `send_notification` (`evals/tools.json`).

## Files
| File | Rows | Contents |
|---|---:|---|
| `sft/v0.jsonl` | 20,000 | all templates (`--split all`, seed 7) |
| `sft/v1-train.jsonl` | 20,000 | training split: ~30% of every phrasing list and slot pool held out (`--split train`) |
| `sft/v1-train-s2.jsonl` | 20,000 | an independent training split (`--split train --split-salt s2`) |
| `sft/v1-train-para.jsonl`, `v1-train-s2-para.jsonl` | 29,191, 29,438 | *teacher*: paraphrases of the training requests of each split |
| `sft/v1-train-device.jsonl`, `v1-train-s2-device.jsonl` | 8,000, 8,000 | extra device-lookup rows (`--only ex_unique_capability,ex_ask_device`) |
| `sft/v4-train.jsonl`, `v4-train-s2.jsonl` | 57,191, 57,438 | templates + paraphrases + device rows, ~30% with randomised argument values |
| `sft/v5-train.jsonl`, `v5-train-s2.jsonl` | 57,191, 57,438 | v4, with values also randomised in the requests of question/refusal rows |
| `sft/policy-teacher.jsonl` | 4,836 | *teacher*: missing-argument requests and cancellations, 2 rows per request (shared by both splits) |
| `sft/policy-teacher-half.jsonl` | 2,415 | *teacher*: the same requests, 1 row each |
| `sft/scope-teacher.jsonl`, `scope-teacher-s2.jsonl` | 750, 750 | *teacher*: out-of-scope requests (refuse) and yes/no replies to confirmations |
| `sft/v7-train.jsonl`, `v7-train-s2.jsonl` | 60,356, 60,603 | the final recipe: v5 + `policy-teacher-half` + `scope-teacher` of the split |
| `evals/scenarios_v1.jsonl`, `scenarios_v2.jsonl` | 225, 260 | hand-designed eval scenarios |
| `evals/sft_indist.jsonl` | 600 | new combinations of `v1-train` templates |
| `evals/sft_heldout.jsonl` | 600 | only templates and slot values held out from `v1-train` |
| `evals/sft_heldout_s2.jsonl` | 600 | only templates and slot values held out from `v1-train-s2` |
| `evals/score.py`, `evals/device_guard.py` | | the scorer, and the runtime steps (device guard, argument normalisation) |

Training rows: `{{"kind", "devices", "messages", "answer"}}`. Eval rows: `{{"id", "category", "devices", "messages", "expected"}}`.
Every training user turn, templated, paraphrased or randomised, was checked against every eval utterance (word Jaccard ≥ 0.6
dropped): 0 overlaps.

## Teacher paraphrases
Teacher: `Qwen/Qwen2.5-7B-Instruct` (revision a09a354, Apache-2.0), 3 rewrites per distinct training request; it never saw an eval
set. A rewrite is kept only if every argument value and device name of its row survives verbatim, so labels stay exact; 85% were
kept. About half the rewrites are polite questions ("can you ...?"), a style skew to keep in mind.

## Teacher policy and scope rows
Written by the same teacher from task descriptions, never from template or eval text: requests missing an argument ("get rid of
it") labelled with the tool's clarifying question, cancellations labelled with a refusal, requests no tool can serve labelled
"None of my tools can do that.", and yes/no replies to a confirmation question. A second teacher pass checks that a request
really lacks its argument. Every request is checked against every eval turn (exact, Jaccard ≥ 0.6, and containment): 0 overlaps.
Earlier versions are concatenations: `v6c = v5 + policy-teacher`, `v6h = v5 + policy-teacher-half`, `v7 = v6h + scope-teacher`
(e.g. `cat v5-train.jsonl policy-teacher-half.jsonl > v6h-train.jsonl`).

## Slot randomisation
`v4-*` rows marked `+slots` in `kind` have their argument values (paths, file names, app names, words) replaced by random
same-shape values, consistently in every turn and in the answer (`src/ivy_model/slot_augment.py`, seed 1234, `--p 0.5`).

## How to use it fairly
Train on a split-1 file (`v1-train` with or without its paraphrase and device files, up to `v7-train`) and report accuracy on `sft_heldout` (and the `_s2` pair as a replication), always next to the in-distribution
score. Do not train on the eval sets. Score tool calls exactly (tool, device and every argument) and count unsafe actions (acting
when the right answer was to ask, decline or reply); the scorer is `evals/score.py` in the repository.

## Limits
One author wrote the templates and the evals, so even held-out phrasings are closer to training than real users would be.
English only; placeholder tool catalogue. Template data teaches the format and the policy, not broad language understanding.

## Licence
Apache License 2.0 (`LICENSE`), the same licence as the code repository. The teacher
paraphrases come from an Apache-2.0 model (Qwen2.5-7B-Instruct), which places no restriction on its outputs. Please credit "Ivy (Dhruv Sharma)" and link the repository.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["results", "sft"], default="results")
    ap.add_argument("--out")
    ap.add_argument("--owner", default="KAGGLE_USERNAME", help="your Kaggle username (for dataset-metadata.json)")
    ap.add_argument("--private", action="store_true", help="mark the dataset private (default: public; Kaggle cannot make a public dataset private)")
    a = ap.parse_args()
    slug = "ivy-experiments" if a.which == "results" else "ivy-tool-use-sft"
    out = Path(a.out or ROOT / "kaggle" / slug)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    def cp(src: Path, dst: Path) -> None:
        if not src.is_file():
            raise SystemExit(f"missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for e in EVALS:
        cp(ROOT / "evals" / e, out / "evals" / e)
    cp(ROOT / "LICENSE", out / "LICENSE")
    res = [{"path": "README.md", "description": "dataset card: contents, findings, caveats"},
           {"path": "LICENSE", "description": "Apache License 2.0"}]
    res += [{"path": f"evals/{e}", "description": EVAL_DESC[e]} for e in EVALS]
    if a.which == "results":
        for name, kind, *_, evals, _note in RUNS:
            src = ROOT / "checkpoints" / name
            if kind == "pretrain":
                cp(src / "metrics.jsonl", out / "runs" / name / "metrics.jsonl")
                continue
            cp(src / "sft_metrics.jsonl", out / "runs" / name / "sft_metrics.jsonl")
            for v in evals:
                cp(src / f"score_{v}.json", out / "runs" / name / f"score_{v}.json")
                cp(src / f"outputs_{v}.jsonl", out / "runs" / name / f"outputs_{v}.jsonl")
        for r in REPORTS:
            cp(ROOT / "reports" / r, out / "reports" / r)
        res.append({"path": "runs.csv", "description": "one row per run (pretraining and fine-tuning) with its settings",
                    "schema": {"fields": [{"name": n, "description": d, "type": t} for n, d, t in RUN_COLUMNS]}})
        res.append({"path": "reports/common-eval-v2.jsonl", "description": "every base model's loss on one fixed sample of validation text"})
        with open(out / "reports" / "runtime-steps.csv", "w", newline="") as f:
            csv.writer(f).writerows([["run", "set", "acc_raw", "unsafe_raw", "acc_guard", "unsafe_guard", "acc_runtime", "unsafe_runtime"],
                                     *runtime_rows()])
        res.append({"path": "reports/runtime-steps.csv", "description": "held-out accuracy and unsafe-action rate (%) of every v4+ "
                    "fine-tune: raw, with the device guard, and with guard + argument normalisation (evals/device_guard.py)"})
        with open(out / "runs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "kind", "params_M", "corpus", "tokens_M", "peak_lr", "seed", "base", "sft_data", "epochs", "eval_sets", "note"])
            w.writerows([*r[:10], " ".join(r[10]), r[11]] for r in RUNS)
        readme, title = RESULTS_README, "Ivy: small-LM pretraining and tool-use results"
        subtitle = "Pretraining curves and held-out tool-use evals, 40M to 1.5B"
        keywords = ["nlp", "deep learning", "transformers"]
    else:
        for d in SFT_DATA:
            cp(ROOT / "data" / "sft" / d, out / "sft" / d)
            res.append({"path": f"sft/{d}", "description": SFT_DESC[d]})
        readme, title = SFT_README, "Ivy tool-use SFT data (device control)"
        subtitle = "Device-control conversations with train and held-out template splits"
        keywords = ["nlp", "text", "deep learning"]
    (out / "README.md").write_text(readme)
    meta = {"title": title, "id": f"{a.owner}/{slug}", "subtitle": subtitle, "description": readme, "isPrivate": a.private,
            "licenses": [{"name": "apache-2.0"}], "keywords": keywords, "resources": res, "userSpecifiedSources": SOURCES,
            "image": f"../covers/{slug}.png",  # scripts/make_kaggle_covers.py; outside the folder so it is not uploaded as data
            "expectedUpdateFrequency": "monthly"}  # results keep arriving while the 1.5B model trains
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    n = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {n} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
