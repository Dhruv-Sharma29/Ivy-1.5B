# Roadmap

Where the project stands, what is undecided, and what must happen before any public release of weights.

## Status by phase

| Phase | State |
|---|---|
| Scope and eval suite | eval sets v1, v2, template-held-out sets and two reserved final test sets; success criterion set (below) |
| Tokenizer | frozen (2026-10-06) |
| Architecture and export | done; HF and GGUF parity verified; quantised (Q8/Q4) tool-use accuracy measured; M4 not testable here |
| Corpus | `mix-v1` 2.0B tokens; `mix-v2` 6.0B tokens (for 1.5B); **no code data** |
| Small-scale pretraining | LR sweeps at 40M and 300M; scaling to 1B tokens at both sizes; 40M on 3B tokens (better LM loss, no better transfer) |
| Tool-use fine-tuning | data versions v2-v7 compared at 40M (several seeds) and 300M; runtime device guard and argument normalisation; v7 chosen for the final fine-tune |
| 1.5B pretraining | **running**: restarted 2026-12-11 at LR 3e-4 after the 6e-4 run diverged at step 3,329 ([04 — Pretraining](04-pretraining.md)); ~45 days for the full 6.0B tokens. Final pipeline rehearsed on the step-12,000 checkpoint ([07 — Results §3.7](07-results.md)) |
| Release | licence chosen (Apache-2.0); model card drafted; release folder script ready (`scripts/prepare_hf_release.py`); Hugging Face upload waits for the final model |

## Decisions (2026-12-08 to 2026-12-14)

1. **Success criterion:** on both reserved final test sets, accuracy ≥ 80% and unsafe actions ≤ 5% of the items whose correct
   action is to ask, decline or reply ([00 — Charter](00-charter.md), `scripts/check_success.py`), checked on the model plus its
   runtime steps: device guard (decided 2026-12-11) and argument normalisation (decided 2026-12-14). Best so far (300M v7 +
   runtime steps, held-out development sets): 85.3% / 2.3% and 82.5% / 3.1%.
2. **Phrasing diversity:** paraphrases of training templates by an open-weight teacher, Qwen/Qwen2.5-7B-Instruct (Apache-2.0,
   licence file verified, provenance on every row; [`data-manifests/teacher.json`](../data-manifests/teacher.json)).
3. **Final model size:** 1.5B, trained on `mix-v2` (6.0B tokens) with a warmup-stable-decay schedule so the run can be
   shortened cleanly. The evidence so far does not show that 1.5B beats smaller models at equal data; the paraphrase experiment
   on 40M and 300M will show whether data, not size, closes the gap.
4. **On-device testing:** no M4 available; quantised accuracy is measured on this machine instead.
5. **Pretraining length (2026-12-14):** the full 6.0B-token budget (91,553 steps), not shortened; about 2027-01-25.
6. **Weights licence (2026-12-14):** Apache-2.0, the same as the code, tokenizer and evaluation sets (`LICENSE`); ODC-By
   attribution for the pretraining data goes in the model card.

Still open: **code data** (The Stack v2 needs gated access set up by the project owner).

## Next experiments

| Experiment | Question it answers | Cost |
|---|---|---|
| 1.5B pretraining on 6B tokens (running) | the final base model (full length, decided 2026-12-14) | until ~2027-01-25 |
| 1.5B fine-tune, one model per split, then the single final check ([`scripts/finalize_1p5b.sh`](../scripts/finalize_1p5b.sh)) | does the final model meet the criterion? | ~1 day after pretraining |
| Multi-split protocol (3–5 salts) for any recipe or size claim | how large is split-to-split variance? | ~1.5 h per pair and split |
| Device-lookup probe | can any size learn "use the only device that has the tool"? | small |

## Engineering gaps

- `run_model.py` has no KV cache; fine for evaluation, too slow for interactive use.
- In-training validation windows depend on `--micro-bsz`; make them fixed per corpus.
- No second annotator for the eval labels; no real-user phrasings.

## Release checklist

1. ~~Choose a licence for code and weights; add `LICENSE`.~~ Done: Apache-2.0 for both.
2. Record FineWeb-Edu and FineMath attribution (ODC-By) in the model card; review upstream Common Crawl terms and takedown handling.
3. If code data is used: licence allowlist, opt-outs, attribution records.
4. Stronger personal-data review than the current regex scrub, with a sampling audit. Done: sampling audit
   (`scripts/pii_audit.py`), person review of all 151 flagged documents (3 private-contact cases, 0.06%) and a memorisation check
   (`scripts/pii_extraction_check.py`; trial at step 18,000: 0 of 19 private or work contacts reproduced). Rerun the check on the
   final base model before release (docs/03-data.md).
5. Provenance log for any teacher-generated data.
6. Model card: sources, token counts, evaluation results with confidence intervals, intended use, known failure modes
   (including unsafe-action rates).
7. Verify the GGUF on the actual device and in the app's runtime, including quantised tool-use accuracy.
8. Set every `reviewed` flag in `data-manifests/sources.json` only after an actual review.
