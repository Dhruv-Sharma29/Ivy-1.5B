# Roadmap

Where the project stands, what is undecided, and what must happen before any public release of weights.

## Status by phase

| Phase | State |
|---|---|
| Scope and eval suite | eval sets v1, v2, template-held-out sets and two reserved final test sets; success criterion set (below) |
| Tokenizer | frozen (2026-10-06) |
| Architecture and export | done; HF and GGUF parity verified; quantised (Q8/Q4) tool-use accuracy measured; M4 not testable here |
| Corpus | `mix-v1` 2.0B tokens; `mix-v2` 6.0B tokens (for 1.5B) being built; **no code data** |
| Small-scale pretraining | LR sweeps at 40M and 300M; scaling to 1B tokens at both sizes; 40M on 3B tokens running |
| Tool-use fine-tuning | template pipeline and held-out evaluation done; teacher-paraphrased data being generated |
| 1.5B pretraining | **starting** (6.0B-token budget, WSD schedule, resumable) |
| Release | model card, licence and Hugging Face upload not done |

## Decisions (2026-12-08)

1. **Success criterion:** on both reserved final test sets, accuracy ≥ 80% and unsafe actions ≤ 5% of the items whose correct
   action is to ask, decline or reply ([00 — Charter](00-charter.md), `scripts/check_success.py`). Today's best is 59.2% held-out
   with ~30% unsafe on those items.
2. **Phrasing diversity:** paraphrases of training templates by an open-weight teacher, Qwen/Qwen2.5-7B-Instruct (Apache-2.0,
   licence file verified, provenance on every row; [`data-manifests/teacher.json`](../data-manifests/teacher.json)).
3. **Final model size:** 1.5B, trained on `mix-v2` (6.0B tokens) with a warmup-stable-decay schedule so the run can be
   shortened cleanly. The evidence so far does not show that 1.5B beats smaller models at equal data; the paraphrase experiment
   on 40M and 300M will show whether data, not size, closes the gap.
4. **On-device testing:** no M4 available; quantised accuracy is measured on this machine instead.

Still open: **code data** (The Stack v2 needs gated access set up by the project owner) and the **licence for the weights**,
to be chosen at release. The code, tokenizer and evaluation sets are licensed Apache-2.0 (`LICENSE`).

## Next experiments

| Experiment | Question it answers | Cost |
|---|---|---|
| Fine-tuning on template + teacher-paraphrase data (40M and 300M bases, both splits) | does phrasing variety close the held-out gap? | ~3 h after generation |
| 40M on 3B tokens (running) | does base quality keep paying off at the size that already ties 300M? | ~30–40 h shared |
| 1.5B pretraining on 6B tokens (starting) | the final base model | weeks |
| Multi-split protocol (3–5 salts) for any recipe or size claim | how large is split-to-split variance? | ~1.5 h per pair and split |
| Device-lookup probe | can any size learn "use the only device that has the tool"? | small |

## Engineering gaps

- `run_model.py` has no KV cache; fine for evaluation, too slow for interactive use.
- In-training validation windows depend on `--micro-bsz`; make them fixed per corpus.
- No second annotator for the eval labels; no real-user phrasings.

## Release checklist (none of these is done)

1. Choose a licence for code and weights; add `LICENSE`.
2. Record FineWeb-Edu and FineMath attribution (ODC-By) in the model card; review upstream Common Crawl terms and takedown handling.
3. If code data is used: licence allowlist, opt-outs, attribution records.
4. Stronger personal-data review than the current regex scrub, with a sampling audit.
5. Provenance log for any teacher-generated data.
6. Model card: sources, token counts, evaluation results with confidence intervals, intended use, known failure modes
   (including unsafe-action rates).
7. Verify the GGUF on the actual device and in the app's runtime, including quantised tool-use accuracy.
8. Set every `reviewed` flag in `data-manifests/sources.json` only after an actual review.
