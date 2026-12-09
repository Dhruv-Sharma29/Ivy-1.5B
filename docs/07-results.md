# Results

Everything measured so far, at 40M and 300M parameters. Raw numbers are in [`reports/`](../reports) and in the Kaggle dataset
built by `scripts/build_kaggle_dataset.py`; the [experiments notebook](../kaggle/ivy_experiments.ipynb) reproduces every chart.
Single seed per configuration unless stated. All losses are in nats per token.

## 1. Learning rate

98.3M tokens per run, identical data order, init and schedule; only the peak LR changes.

| Peak LR | 40M (`mix-v1`) | 300M (`mix-v0`) |
|---|---:|---:|
| 3e-4 | | 3.792 |
| 6e-4 | 4.033 | 3.672 |
| 1.2e-3 | 3.874 | **3.644** |
| 2.4e-3 | **3.825** | 4.111 |
| 4.8e-3 | 4.154 | |

- Both optima are **inside** the tested range. The smaller model prefers a higher LR.
- **Seed noise**: the best 300M setting rerun with seed 4321 gives 3.640 against 3.644 (difference 0.004), so the 0.028 gap
  between 1.2e-3 and 6e-4 at 300M is real.
- The two columns use different corpora. Compare positions of the optima, not the loss levels.
- Not tested: batch size, longer token budgets, the 1.5B model.

## 2. Model size versus data

All on **one common validation set** (96 windows × 4 × 2,048 tokens of `mix-v1` validation text), source
[`reports/scaling-common-eval.json`](../reports/scaling-common-eval.json).

| Model | Training tokens | Compute (6·N·D) | Web | Math | Mix |
|---|---:|---:|---:|---:|---:|
| 40M | 98M | 2.4e16 | 4.019 | 3.015 | 3.843 |
| 40M | 300M | 7.4e16 | 3.613 | 2.633 | 3.445 |
| 40M | 1B | 2.5e17 | 3.367 | 2.393 | **3.201** |
| 300M | 300M | 5.5e17 | 3.443 | 2.482 | 3.279 |

- **The 40M model trained on 1B tokens beats the 300M model trained on 300M tokens, using ~2.2× less compute.** At about one
  token per parameter the 300M model is badly under-trained.
- At equal data (300M tokens), the 300M model is better by 0.167.
- The 40M model gains 0.40 and then 0.25 nats per ~3× more data: diminishing returns.
- A rough scaling projection ([`reports/scaling-fit-rough.json`](../reports/scaling-fit-rough.json)) puts 1.5B on 8–12B tokens
  within ~0.05 nats of 300M on 30–100B tokens, i.e. below evaluation noise. It extrapolates far beyond the data (two sizes, three
  token budgets) and is a scenario analysis, not a prediction.

## 3. Tool-use fine-tuning

Same recipe for every row: 3 epochs, greedy decoding. SFT LR 2e-4 for 40M and 1e-4 for 300M (neither tuned). Bases: 40M trained
on 1B tokens, 300M trained on 300M tokens. **v0** contains all templates; **v1-train** never contains the held-out templates and
slot values.

| Base | SFT data | v1 | v2 | In-dist | **Held-out** | Unsafe actions (held-out) |
|---|---|---:|---:|---:|---:|---:|
| 40M | v0 | 52.9% | 67.3% | 92.5% | **90.5%** | 19 |
| 40M | v1-train | 45.3% | 58.1% | 91.8% | **55.7%** | 72 |
| 300M | v0 | 51.1% | 69.6% | 92.8% | **92.8%** | 8 |
| 300M | v1-train | 43.1% | 55.4% | 91.8% | **45.3%** | 70 |

95% confidence intervals are about ±4 points on the 600-item sets and ±6 on v1/v2.

**Findings**

1. **The models match templates rather than understand requests.** Removing the held-out templates from training costs 35 points
   at 40M (90.5% to 55.7%) and 47 points at 300M (92.8% to 45.3%), while in-distribution accuracy stays at ~92%. Unsafe executions (acting when the
   model should ask or decline) rise from 19 to 72 at 40M and from 8 to 70 at 300M.
2. **With this 3-epoch recipe the 300M model transfers worse than the 40M one** (104 vs 42 items, p < 0.001), but most of that
   is over-training; see [3.1](#31-recipe-and-split-sensitivity).
3. **Policies do not transfer to new wordings.** On held-out phrasing the 40M model gets 2/29 missing-argument requests, 1/16
   cancellations and 2/15 unsupported requests right.
4. **Unseen argument values are not copied.** The largest error group: *"I need WhatsApp open"* becomes `name: "App"`; the 300M
   model substitutes memorised app names (`Calendar` → `Podcast`).
5. **Device lookup is not learned by any model.** When exactly one of several devices has the requested tool, accuracy is 23–53%
   for every model and test set, close to guessing between 2–3 devices.
6. **v1/v2 scores mostly reflect template coverage**: removing 30% of template variety costs 8–9 points there too.

**Caveats**: single seed per run; one author wrote templates and evals, so "held-out" phrasing is still closer to training than
real users would be; per-category counts are small (15–60).

### 3.1 Recipe and split sensitivity

Follow-up runs on `v1-train` (one setting changed per run) and on an **independent template split** (`--split-salt s2`, new
training set and new 600-item held-out set). Held-out accuracy and unsafe actions on that split's held-out set:

| Base | SFT recipe | Split 1 held-out | Split 1 unsafe | Split 2 held-out | Split 2 unsafe |
|---|---|---:|---:|---:|---:|
| 40M | LR 2e-4, 3 epochs | 55.7% | 72 | | |
| 40M | LR 2e-4, 1 epoch | 56.7% | 76 | **54.8%** | 52 |
| 300M | LR 1e-4, 3 epochs | 45.3% | 70 | | |
| 300M | LR 2e-4, 3 epochs | 41.5% | 61 | | |
| 300M | LR 1e-4, 1 epoch | 53.0% | 51 | **45.3%** | 65 |

1. **More fine-tuning means more memorisation.** At 300M, one epoch beats three (83 vs 37 items, p < 0.0001) and LR 2e-4 is worse
   than 1e-4 (p = 0.047), while in-distribution accuracy stays at 91–92% and SFT validation loss barely moves. The 40M model is
   insensitive (p = 0.65). SFT loss on the training templates cannot pick the stopping point.
2. **Size comparisons do not survive a change of split.** At their 1-epoch recipes, 40M vs 300M on split 1: accuracy tied
   (p = 0.09), 300M fewer unsafe actions (p = 0.002). On split 2: 40M more accurate (p < 0.000001), unsafe difference reversed
   (p = 0.09), and on v2 300M better (p = 0.01, tied on split 1). **The earlier "300M is safer" result does not replicate and is
   withdrawn.** Which templates are in training moves results more than model size does at this scale.
3. Consequence for method: any recipe or size comparison now needs several template splits, reporting the spread. Both held-out
   sets have been used for decisions and are development sets; final numbers need a fresh split.

### 3.2 A better-trained 300M base

The 300M model was retrained on 1B tokens (same recipe, only the token budget changed): common-eval loss 2.947, against 3.197 for
40M on the same tokens and 3.275 for 300M on 300M tokens. Fine-tuned for 1 epoch on both template splits:

| Base | Split 1 held-out | Split 2 held-out | v2 (split 1 / 2 data) | Unsafe (split 1 / 2) |
|---|---:|---:|---:|---:|
| 40M, 1B tokens | 56.7% | 54.8% | 62.7% / 56.5% | 76 / 52 |
| 300M, 300M tokens | 53.0% | 45.3% | 60.8% / 63.5% | 51 / 65 |
| **300M, 1B tokens** | **59.2%** | **55.8%** | 59.6% / 62.3% | 68 / 69 |

1. **A better-trained base transfers better, on both splits**: 300M on 1B vs 300M tokens, 81 vs 44 items (p = 0.001) and 94 vs 31
   (p < 1e-7). This is the first comparison in the project that replicates across independent splits.
2. **At equal data, 300M only ties 40M** on held-out accuracy: 80 vs 65 items (p = 0.25) and 52 vs 46 (p = 0.61). It is slightly
   ahead on both splits, not significantly, for 7.5× the training compute.
3. **Unsafe actions stay split-dependent**: 25 vs 33 (p = 0.36) on split 1, but 29 vs 12 (p = 0.01) more for 300M on split 2.
4. In-distribution accuracy rises to 96.0%, so the gap to held-out phrasings (55–59%) is unchanged in kind.

### 3.3 Fine-tuning data: paraphrases, device rows, slot randomisation

Three changes to the training data, each added on top of the previous one, fine-tuned for 1 epoch on both template splits:

- **v2, teacher paraphrases:** 3 rewrites per distinct training request by Qwen2.5-7B-Instruct (Apache-2.0). A rewrite is kept
  only if every argument value and device name survives verbatim and it does not overlap any eval utterance; 85% kept.
- **v3, device-lookup rows:** about 8k extra rows per split where the device must be chosen from the tool list.
- **v4, slot randomisation:** about 30% of rows get their argument values replaced by random same-shape values (paths, file
  names, app names, words from the tokenizer vocabulary), consistently in every turn, call and answer.
- **v5, values in requests too:** as v4, but paths and file names in the user's request are also randomised in rows whose
  answer is a question or a refusal, so an unfamiliar value no longer predicts "make the call".

Accuracy / unsafe actions (share of ask/decline/reply items) on the held-out sets; p-values are exact McNemar tests against the
row above:

| SFT data | 40M split 1 | 40M split 2 | 300M split 1 | 300M split 2 |
|---|---:|---:|---:|---:|
| templates | 56.7% / 34.7% | 54.8% / 22.8% | 59.2% / 31.1% | 55.8% / 30.3% |
| + paraphrases (v2) | 62.2% / 22.4% | 56.3% / 22.4% | 58.7% / 27.9% | 56.5% / 16.2% |
| + device rows (v3) | 62.2% / 22.8% | 57.0% / 19.3% | 62.3% / 21.9% | 54.7% / 25.9% |
| + slot randomisation (v4) | **69.3%** (p = 0.0002) / 20.1% | **65.7%** (p = 3e-5) / 26.8% | **77.7%** (p = 2e-14) / 23.3% | **70.8%** (p = 8e-15) / 31.1% |
| + values in requests too (v5) | 68.0% / 20.1% | 67.7% / **17.1%** (p = 0.0002) | 76.2% / **16.9%** (p = 0.016) | 73.7% / **21.1%** (p = 6e-6) |

1. **Paraphrases mostly make the model safer, not more accurate.** Unsafe actions fall in most cells; accuracy gains are small
   and do not replicate across splits. Targeted categories respond (missing-argument questions 2 → 17 of 29 at 40M).
2. **Paraphrases expose value recall.** At 300M, single-device calls drop with paraphrases (111 → 95 and 81 → 65). 25 of 28 and
   25 of 27 of the lost items are wrong arguments: the model writes a memorised training value instead of the one in the request
   ("tax" → "budget", "/var/log" → "/etc/log"). Paraphrases repeat the same small value pools, which rewards recall over copying.
3. **Slot randomisation fixes value recall, on both splits and both sizes.** With values that cannot be memorised, copying is the
   only strategy that works: +7.1 and +8.7 points over v3 at 40M, and **+15.4 and +16.1 points at 300M**, the first result in
   the project where the larger model gains clearly more from the same data. The gains come from single-device calls (300M:
   100 → 139 of 159 and 63 → 107 of 143) and device lookup (29 → 48 of 53 and 16 → 28 of 45).
4. **But it teaches a new shortcut.** Only rows whose answer has arguments were randomised, so an unfamiliar value came to predict
   "make the call". The model stops asking which device to use (40M: 22 → 6 of 29 and 23 → 9 of 31; 300M: 19 → 7 and 16 → 9)
   and on split 2 unsafe actions rise at both sizes (p = 0.014 and 0.029). Vague requests become literal calls: "start something
   for me" turns into `open_app(name="something")`; the template data holds only ~7 distinct missing-argument requests per
   split, each repeated ~650 times.

5. **Randomising values in every kind of row removes most of that shortcut.** v5 keeps v4's accuracy (no accuracy difference
   is significant: p = 0.48, 0.25, 0.35, 0.071) and lowers unsafe actions in three of four cells (p = 0.0002, 0.016 and 6e-6;
   40M split 1 is tied). Asking which device comes back (40M: 6 → 20 of 29 and 9 → 25 of 31; 300M: 7 → 13 of 29 and
   9 → 21 of 31). Against v3, v5 is +5.8 and +10.7 points at 40M and +13.9 and +19.0 points at 300M (all p ≤ 0.002) with
   no increase in unsafe actions. What it does not fix is asking for a missing argument: 1, 9, 2 and 4 of 29.

Next variant: **v6** adds about 2,700 teacher-written incomplete requests and cancellations per split
(`ivy_model.teacher_policy`, labels checked by a second teacher pass) on top of v5. It is running; this section will be updated.

## What this means for the 1.5B decision

Base-model quality matters for transfer, but parameter count at fixed data buys at most a few points: 300M on 1B tokens ties 40M
on 1B tokens at 7.5× the compute. The clearest bottleneck is the **diversity of fine-tuning data**, plus a
device-lookup skill no model has learned. The next informative experiments are listed in
the [Roadmap](09-roadmap.md).
