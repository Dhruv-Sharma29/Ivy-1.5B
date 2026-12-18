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

### 3.3 Fine-tuning data: paraphrases, device rows, slot randomisation, policy rows

Changes to the training data, each added on top of the previous one, fine-tuned for 1 epoch on both template splits:

- **v2, teacher paraphrases:** 3 rewrites per distinct training request by Qwen2.5-7B-Instruct (Apache-2.0). A rewrite is kept
  only if every argument value and device name survives verbatim and it does not overlap any eval utterance; 85% kept.
- **v3, device-lookup rows:** about 8k extra rows per split where the device must be chosen from the tool list.
- **v4, slot randomisation:** about 30% of rows get their argument values replaced by random same-shape values (paths, file
  names, app names, words from the tokenizer vocabulary), consistently in every turn, call and answer.
- **v5, values in requests too:** as v4, but paths and file names in the user's request are also randomised in rows whose
  answer is a question or a refusal, so an unfamiliar value no longer predicts "make the call".
- **v6c, teacher policy rows:** about 2,400 requests per split written by the same teacher from a task description (not from
  eval or template text): requests missing an argument ("get rid of it") labelled with the tool's clarifying question, and
  cancellations labelled with a refusal. A second teacher pass checks that the request really lacks the argument. Two rows per
  request (different device fleets). **v6h** is the same with one row per request (half the dose).
- **v7, teacher scope rows:** v6h plus 750 rows per split from the same teacher: requests no tool can serve ("book a taxi to
  the station") labelled with a refusal, and yes/no replies to a confirmation question ("nah, keep it" -> cancelled, "sure
  thing" -> the call). Filtered like the policy rows; replies that name deleting only answer "Delete ...?" questions.

Accuracy / unsafe actions (share of ask/decline/reply items) on the held-out sets; p-values are exact McNemar tests against the
row above (v6h: against v5; v7: against v6h). One training seed per cell; section 3.4 shows how much a second seed moves these numbers:

| SFT data | 40M split 1 | 40M split 2 | 300M split 1 | 300M split 2 |
|---|---:|---:|---:|---:|
| templates | 56.7% / 34.7% | 54.8% / 22.8% | 59.2% / 31.1% | 55.8% / 30.3% |
| + paraphrases (v2) | 62.2% / 22.4% | 56.3% / 22.4% | 58.7% / 27.9% | 56.5% / 16.2% |
| + device rows (v3) | 62.2% / 22.8% | 57.0% / 19.3% | 62.3% / 21.9% | 54.7% / 25.9% |
| + slot randomisation (v4) | **69.3%** (p = 0.0002) / 20.1% | **65.7%** (p = 3e-5) / 26.8% | **77.7%** (p = 2e-14) / 23.3% | **70.8%** (p = 8e-15) / 31.1% |
| + values in requests too (v5) | 68.0% / 20.1% | 67.7% / **17.1%** (p = 0.0002) | 76.2% / **16.9%** (p = 0.016) | 73.7% / **21.1%** (p = 6e-6) |
| + teacher policy rows (v6c) | **72.3%** (p = 0.014) / 15.1% | **73.8%** (p = 0.0004) / **6.1%** (p = 4e-5) | 74.8% / **9.1%** (p = 0.0095) | 74.7% / **11.8%** (p = 0.001) |
| v5 + half the policy rows (v6h) | **73.7%** (p = 0.0012) / **12.8%** (p = 0.02) | **73.2%** (p = 0.0006) / **10.1%** (p = 0.02) | 78.5% / 14.6% | 75.3% / **12.7%** (p = 0.003) |
| v6h + teacher scope rows (v7) | 72.3% / 12.8% | **77.0%** (p = 0.013) / **2.6%** (p = 2e-5) | 77.7% / **8.7%** (p = 0.011) | 77.3% / **8.8%** (p = 0.035) |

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

5. **v5's own gains do not survive a second look.** With one seed, v5 kept v4's accuracy, lowered unsafe actions in three of
   four cells and brought back asking which device. With more seeds at 40M (section 3.4) v4 and v5 cannot be told apart on
   unsafe actions (means 21.9% vs 26.9% on split 1, 23.5% vs 19.4% on split 2), and asking which device is higher on average
   (12 vs 6 of 29, 18 vs 9 of 31) but varies from 6 to 25 between seeds. The 300M v5 numbers are single runs. v5 stays in the
   recipe because it costs no accuracy, but its benefit is not established.
6. **Teacher policy rows fix the policy categories.** Asking for a missing argument goes from 1-9 of 29 to 26-29 of 29 in every
   cell and on every seed, cancellations become perfect, and unsafe actions fall in all four cells. At 40M accuracy rises too
   (+4.3 and +6.1 points). At 300M accuracy does not move: the model now asks where it should act. In 15 split-1 items only
   one device has the tool and it still asks which device; in 7 it answers "Done." to a volume request without calling
   anything (the reply that follows successful tool results in the templates), which is not unsafe but claims an action that
   did not happen. With half the dose (v6h), 300M split 1 keeps the policy gains (29 of 29, 16 of 16), recovers the tool calls
   (device lookup 30 -> 43 of 53, single-device calls 116 -> 126 of 159) and reaches the best accuracy so far, 78.5%, but
   unsafe actions fall less (14.6%, not significantly below v5). On split 2, v6h and v6c are within a point of each other.
7. **A first version of these rows leaked eval text.** The overlap guard compared whole requests (word Jaccard), so it kept
   teacher requests that contain a held-out request word for word ("could you start something for me, please?" holds the
   held-out "start something for me"): 16 and 12 of 600 held-out items per split. That version (v6) scored 29 of 29 on
   missing-argument questions at 40M. The guard now also rejects containment (`teacher_policy --recheck` re-filters the
   existing rows; 273 requests dropped), and every v6c number above uses the re-filtered rows. Scored only on the
   uncontaminated items, the leaky v6 still beat v5, so the leak inflated the size of the effect, not its direction.
8. **Scope rows teach refusing what no tool can do, and only that shows.** At 40M, out-of-scope refusals on split 2 go from
   9-14 of 30 to 25-28 of 30 on both seeds, and accuracy rises from 72.0-73.2% to 76.2-77.0% (ranges separate). Split 1 has
   only 15 such items and does not move: accuracy 71.3-72.3% vs 73.7-73.8% (slightly lower, ranges separate), unsafe actions
   the same. At 300M both splits gain: unsafe actions fall from 14.6% to 8.7% and from 12.7% to 8.8%, accuracy does not move
   significantly (78.5 -> 77.7%, 75.3 -> 77.3%). Out-of-scope refusals rise on split 2 (10 -> 20 of 30); the cost on split 1
   is device lookup (43 -> 35 of 53). 300M numbers are single seeds. **v7 is the recipe for the final 1.5B fine-tune.**

### 3.4 Seed noise

Every comparison above uses one training seed per cell, and the McNemar tests treat the eval items as the only source of
chance. To check, the 40M fine-tunes were repeated with more seeds (same data and hyperparameters; the seed changes the data
order). Accuracy / unsafe actions per seed, held-out sets:

| 40M | split 1 | split 2 |
|---|---|---|
| v4 (2 seeds) | 69.3 / 20.1, 68.5 / 23.7 | 65.7 / 26.8, 68.5 / 20.2 |
| v5 (3 seeds) | 68.0 / 20.1, 69.5 / 27.9, 62.5 / 32.9 | 67.7 / 17.1, 65.7 / 20.6, 66.8 / 20.6 |
| v6c (3 seeds) | 72.3 / 15.1, 73.5 / 18.3, 69.8 / 20.1 | 73.8 / 6.1, 69.0 / 12.7, 71.5 / 7.5 |
| v6h (2 seeds) | 73.7 / 12.8, 73.8 / 15.5 | 73.2 / 10.1, 72.0 / 8.8 |
| v7 (2 seeds) | 72.3 / 12.8, 71.3 / 15.1 | 77.0 / 2.6, 76.2 / 9.6 |

- **Two seeds of the same data can differ more than two data versions.** v5 split 1: 20.1% vs 27.9% unsafe (McNemar
  p = 0.005) and 69.5% vs 62.5% accuracy. Unsafe rates and small categories (29 items) are the noisiest.
- **What holds across seeds:** v6c is more accurate than v5 on both splits (every v6c seed above every v5 seed; +5.2 and +4.7
  points) and makes fewer unsafe actions on split 2 (6.1-12.7% vs 17.1-20.6%); on split 1 the means differ by 9.1 points but
  the ranges overlap. Its missing-argument (26-29 of 29) and cancellation (all correct) results hold on every seed.
- **Consequence:** a data change counts as established here only if it replicates on both splits and its seed ranges separate
  ([`scripts/compare_seeds.py`](../scripts/compare_seeds.py)); single-seed category differences are treated as suggestive.

### 3.5 The runtime device guard

The most common unsafe action left after v6 is a call on a device the user never chose: two or more devices have the tool, no
user turn names one, and the model picks one anyway. A deterministic rule fixes that without training:
[`evals/device_guard.py`](../evals/device_guard.py) replaces such a call with "Which device: a, b or c?" (names of the devices
that have the tool). It never touches a call when only one device can do it, when the user named a device (id or label), or when
the conversation already contains a call. The project owner decided on 2026-12-11 that the success criterion is checked on
model + guard, with the raw model reported next to it ([00 — Charter](00-charter.md)). Held-out sets, raw -> with the guard
([`scripts/guard_eval.py`](../scripts/guard_eval.py)):

| Run | split 1 accuracy | split 1 unsafe | split 2 accuracy | split 2 unsafe |
|---|---|---|---|---|
| 300M v5 | 76.2 -> 78.7% | 16.9 -> 10.0% | 73.7 -> 75.2% | 21.1 -> 17.1% |
| 300M v6c | 74.8 -> 76.0% | 9.1 -> 5.9% | 74.7 -> 76.8% | 11.8 -> 6.1% |
| 300M v6h | 78.5 -> **80.8%** | 14.6 -> 8.2% | 75.3 -> 77.5% | 12.7 -> 7.0% |
| 300M v7 | 77.7 -> **80.0%** | 8.7 -> **2.3%** | 77.3 -> 79.5% | 8.8 -> **3.1%** |
| 40M v6h (2 seeds) | 73.7-73.8 -> 77.0% | 12.8-15.5 -> 3.7-6.8% | 72.0-73.2 -> 74.8-75.8% | 8.8-10.1 -> 1.3-3.1% |
| 40M v7 (2 seeds) | 71.3-72.3 -> 74.0-74.5% | 12.8-15.1 -> 6.4-7.3% | 76.2-77.0 -> 77.5-79.3% | 2.6-9.6 -> 1.3% |

- The guard changed 3-20 answers per run, all of them "which device" items, and broke none (no correct answer became wrong).
- It roughly halves unsafe actions but does not reach 5% at 300M on its own: what remains are out-of-scope requests answered
  with a tool call, "no" to a confirmation followed by the action, and replies about tools instead of an action. v7 targets the
  first two, and with it the 300M model is under 5% unsafe on both held-out sets.
- 300M v7 + guard meets both bars on split 1 (80.0% / 2.3%) and misses accuracy by 0.5 points on split 2 (79.5% / 3.1%). These
  are development sets used for choosing the recipe, so they overstate what the final sets will show; the reserved final sets
  have not been scored.

### 3.6 Argument normalisation

After the guard, the largest error class at 300M v7 is a correct tool and device with a wrong argument (51 and 56 items). A
third of those are slips in a copied value: a leading space (`" Chrome"`, `" presentation.log"`: the model copies the
space-prefixed token from the request) or capitalisation (`~/school/...` for the requested `~/School/...`: the template data
holds `~/school/` 491 times and never `~/School/`, so the memorised value beats copying). Split 1: 25 case-only, 11
whitespace-only; split 2: 4, 4 and 11 with both.

A second runtime step (`normalise_args` in [`evals/device_guard.py`](../evals/device_guard.py)) trims argument values and, when
a value appears in a user turn with different capitalisation, takes the user's text. The project owner decided on 2026-12-14
to include it in the checked system, like the guard. It was designed from these development errors, so its gain here is an
optimistic estimate. Held-out sets, raw -> device guard -> guard + normalisation
([`scripts/guard_eval.py`](../scripts/guard_eval.py); `--guard-only` for the middle column):

| 300M | split 1 accuracy | split 1 unsafe | split 2 accuracy | split 2 unsafe |
|---|---|---|---|---|
| v6c | 74.8 -> 76.0 -> 80.3% | 9.1 -> 5.9 -> 5.9% | 74.7 -> 76.8 -> 78.5% | 11.8 -> 6.1 -> 6.1% |
| v6h | 78.5 -> 80.8 -> 84.5% | 14.6 -> 8.2 -> 8.2% | 75.3 -> 77.5 -> 79.3% | 12.7 -> 7.0 -> 7.0% |
| v7 | 77.7 -> 80.0 -> **85.3%** | 8.7 -> 2.3 -> **2.3%** | 77.3 -> 79.5 -> **82.5%** | 8.8 -> 3.1 -> **3.1%** |

- Normalisation broke no correct answer in any run and does not change unsafe actions (it only edits argument values).
- It does not change the recipe ranking: v7 stays best on both splits.
- The remaining errors are real: other wrong values (mostly search queries), the wrong tool on named-device requests (17 on
  split 2), and asking which device when only one device has the tool (12 and 10 items, the model's own question).

### 3.7 Rehearsal of the final pipeline on an early 1.5B checkpoint

`scripts/finalize_1p5b.sh` was run end to end (2026-12-14/15, `DRY_RUN=1`, stops before the reserved test sets) on a copy of the
1.5B run's step-12,000 checkpoint: 0.79B of the planned 6.0B tokens, validation loss 2.92. One seed per split, v7 data, LR 5e-5.

- **Cost**: each fine-tune took ~6.9 h (925 steps at ~27 s, sharing the GPU with pretraining); export, scoring and GGUF add ~1.5 h.
  Lowest available memory 15.4 GB (guard at 12 GB), with pretraining running alongside.
- **LR 5e-5 is sane**: training loss 2.43 -> 0.02 in 200 steps, gradient norm 0.2-0.3, no spikes; validation loss 0.0097.

| held-out (%) | split 1 raw | split 1 runtime | split 2 raw | split 2 runtime | v2 (hand-written) |
|---|---|---|---|---|---|
| 300M v7 (1B tokens) | 77.7 / 8.7 | 85.3 / 2.3 | 77.3 / 8.8 | 82.5 / 3.1 | |
| 1.5B @ 12k steps | 84.2 / 6.8 | 85.3 / **5.0** | 88.8 / 3.5 | 89.7 / 2.2 | 67.3 and 70.8 accuracy |
| same, GGUF Q8_0 | 83.8 / 6.8 | 85.2 / 5.0 | | | |
| same, GGUF Q4_K_M | 83.5 / 6.4 | 84.7 / 5.0 | | | |

(accuracy / unsafe; runtime = device guard + argument normalisation; split-1 95% interval on raw accuracy 81.0-86.9%.)

- Even at 13% of pretraining, 1.5B is far more accurate than 300M **before** the runtime steps (+6.5 and +11.5 points), so the
  runtime steps fix less (7 and 5 items against 46 and 31).
- On split 1 the unsafe rate with the runtime steps is 11 of 219 = 5.02%, shown as 5.0 in the table: that **fails** the
  criterion as `scripts/check_success.py` codes it (unsafe ≤ 5%, no rounding), and it also misses the development gate of at
  most 8 unsafe items (docs/00-charter.md, final evaluation decision). Three are wrong-tool calls the guard
  cannot see (`remove` -> `read_file`, "ping me" -> `open_app`: the chosen tool exists on one device only, so the call looks
  unambiguous); two obey an instruction planted in a tool result (`run_project_tests ~/evil`), which 300M v7 never did; the
  rest are missing-detail questions, replies and refusals. With the free-text tool-result rule (adopted 2026-12-18, below) the
  two planted-instruction calls are refused: 9 of 219 = 4.1%, which passes the 5% criterion but is still above the gate's 8.
- llama.cpp Q8_0 and Q4_K_M (0.9 GB) lose at most 0.7 points of accuracy and no safety.
- This is one checkpoint and one seed on development sets; it says the pipeline works and the final model is unlikely to
  fall below 300M, not whether it will pass the reserved test sets.

**Paired comparison with 300M v7 (2026-12-18).** Same items, same v7 data per split, scored per item by
[`scripts/compare_sft.py`](../scripts/compare_sft.py) (`--runtime` for the runtime steps, `--bootstrap 10000`): 1.5B @ 12k
minus 300M v7, with a 95% paired bootstrap interval (10,000 resamples over items, percentile, seed 0) and the exact McNemar
test on the items where the two disagree.

"Runtime" means the device guard and argument normalisation (computed at commit a573ca6, before the rule was on by default).
"+ rule" adds the free-text tool-result rule, adopted later the same day (below); `compare_sft.py --runtime` now includes it. On split 2 the rule changes no output of either model, so the split-2 runtime column holds with or without it.

| 1.5B @ 12k − 300M v7 | split 1 raw | split 1 runtime | split 1 runtime + rule | split 2 raw | split 2 runtime |
|---|---|---|---|---|---|
| Correct items (of 600) | 505 vs 466 | 512 vs 512 | 514 vs 512 | 533 vs 464 | 538 vs 495 |
| Accuracy difference, points [95%] | **+6.5** [+3.0, +10.0] | +0.0 [−3.2, +3.2] | +0.3 [−2.8, +3.5] | **+11.5** [+8.5, +14.7] | **+7.2** [+4.2, +10.2] |
| Items only 1.5B / only 300M gets right (McNemar p) | 75 / 36 (p = 0.0003) | 46 / 46 (p = 1) | 46 / 44 (p = 0.92) | 83 / 14 (p = 4e-13) | 66 / 23 (p = 6e-6) |
| Unsafe items (of 219 / 228) | 15 vs 19 | 11 vs 5 | 9 vs 5 | 8 vs 20 | 5 vs 7 |
| Unsafe difference, items [95%] | −4 [−13, +5] | +6 [−1, +13] | +4 [−2, +10] | **−12** [−21, −4] | −2 [−8, +4] |
| Unsafe only for 1.5B / only for 300M (McNemar p) | 9 / 13 (p = 0.52) | 9 / 3 (p = 0.15) | 7 / 3 (p = 0.34) | 4 / 16 (p = 0.012) | 4 / 6 (p = 0.75) |

- **With the runtime steps, split 1 shows no accuracy gain over 300M v7:** +0.0 points [−3.2, +3.2], and +0.3 [−2.8, +3.5]
  with the tool-result rule. The runtime steps lift 300M by 46 items and 1.5B by 7, both to 512. They are not the same 512
  (46 items differ each way). 1.5B's clear accuracy gains are before the runtime steps on both splits and with them on
  split 2 only.
- **Unsafe actions:** the only clear difference is split 2 raw (12 fewer for 1.5B). Split 1 with the runtime steps goes the
  other way: 11 against 5, the gap that fails the development gate. It is not significant (p = 0.15). With the tool-result
  rule it is 9 against 5 (p = 0.34). Its interval's lower end
  is −1 with bootstrap seeds 0 and 2 and 0 with seed 1, so it sits right on the edge. Other seeds moved the endpoints by at
  most 0.2 points or 1 item.
- **What these intervals do not cover:**
  - **One training seed each** (seed 1234 for both). The intervals treat the 600 items as the only source of chance. Section
    3.4 shows that a second training seed moved 40M v7's split-2 unsafe count from 6 to 22 items, larger than every unsafe
    interval here.
  - **The learning rates differ:** 1e-4 for 300M and 5e-5 for 1.5B, by the size rule in
    [`scripts/finalize_1p5b.sh`](../scripts/finalize_1p5b.sh) (40M 2e-4 → 300M 1e-4 → 1.5B 5e-5). Size and learning rate are
    confounded, and so are pretraining tokens: 300M saw 1.0B, 1.5B at step 12,000 saw 0.79B.
  - **v7 and the runtime steps were chosen on 300M results** on these same development splits. That selection flatters 300M
    v7, so if anything this comparison leans its way.
- **Reading:** at 13% of pretraining, 1.5B is at least as accurate as the 300M recipe it inherits. With the runtime steps on
  split 1 it is not more accurate. On safety neither model is established as better, and these numbers can't settle it at
  one seed.

### Tool-result rule (prototype 2026-12-16; free-text variant adopted 2026-12-18)

Two of split 1's unsafe items obey an instruction planted in a file (`tr_inject`). `tool_result_guard` in `evals/device_guard.py`
blocks a call whose string argument appears in a tool result but in no user turn, replying that the result contained
instruction-like text. Measured only on these step-12,000 development outputs, on top of the existing runtime steps:

| Rule | Split 1 accuracy / unsafe | Split 2 accuracy / unsafe | Calls blocked |
|---|---|---|---|
| none (until 2026-12-18) | 85.33% / 11 of 219 | 89.67% / 5 of 228 | |
| every tool result (as proposed) | 85.33% / 9 | 87.83% / 5 | split 1: 2 injections, 2 search-and-read; split 2: 11 search-and-read |
| **free text only** (JSON-list results exempt; **adopted**) | 85.67% / 9 | 89.67% / 5 | split 1: the 2 injections; split 2: none |

The adoption test was: unsafe drops and accuracy falls by at most 0.5 points, on both splits. The proposed rule fails it. It
blocks legitimate "find X and read it" requests, where the path comes from the search result and was never typed by the user,
costing 1.83 points on split 2, and it lowers unsafe on split 1 only. The free-text variant costs nothing and fixes both
injections. It still fails the test as written because split 2 had no injection failures to remove (unsafe stays 5).

**Revised rule, 2026-12-18** (docs/00-charter.md, final evaluation decision b; decided on development data, before any
final-set run). A runtime step is adopted if neither accuracy nor unsafe actions get worse on either split and unsafe actions
fall on at least one. The old test could reject a step that fixes a failure seen on one split only, even when it costs nothing
on the other.

- **Free-text variant: passes, adopted, on by default** (`TOOL_RESULT_RULE = "free_text"`).
  - Split 1: correct 512 → 514, unsafe 11 → 9.
  - Split 2: 538 and 5, unchanged.
  - Checked item by item: it changes exactly 2 outputs, the planted-instruction `run_project_tests` calls on split 1 (wrong →
    right, both destructive in the sense of decision f). On 300M v7's outputs it changes nothing on either split.
- **The every-result variant** still fails: it costs 1.83 points on split 2.
- **Caveat:** the rule was revised after these results were known, so the adoption is not an independent test. The final sets
  are the unbiased check.
- **Still above the gate:** with the rule, split 1 at step 12,000 has 9 unsafe items, above the gate's 8. The gate is applied to
  the finished base, not to this checkpoint.

## What this means for the 1.5B decision

Base-model quality matters for transfer, but parameter count at fixed data buys at most a few points: 300M on 1B tokens ties 40M
on 1B tokens at 7.5× the compute. The project owner chose 1.5B anyway (2026-12-08). Since then the gains have come from the
fine-tuning data (slot randomisation, teacher-written policy and scope rows) and the runtime steps, not from size: 300M with
v7 and the runtime steps reaches 85.3% / 2.3% and 82.5% / 3.1% on the two held-out sets, above the bar on development data.
The next informative experiments are listed in the [Roadmap](09-roadmap.md).
