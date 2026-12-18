# Ivy-1.5B — model card (draft)

> **Draft.** Sections marked *pending* are filled in from measured results when the final model exists. Nothing here is a claim
> about a model that has not been evaluated. This file becomes the README of the Hugging Face model repository.

## Model

| | |
|---|---|
| Architecture | decoder-only transformer, Llama-compatible (RMSNorm, RoPE θ=10,000, SwiGLU, GQA 16 query / 4 KV heads, tied embeddings) |
| Parameters | 1,461,831,680 (28 layers, d_model 2,048, d_ff 6,400) |
| Context | 2,048 tokens |
| Tokenizer | `ivy-bpe-32k`: 32,768-token byte-level BPE, English, single-digit splitting, chat/tool special tokens |
| Training compute | *pending* (tokens seen, GPU hours) |
| Formats | PyTorch, Hugging Face Llama (safetensors), GGUF f16 / Q8_0 / Q4_K_M |
| Code | https://github.com/Dhruv-Sharma29/Ivy-1.5B |

## Intended use

Turning a conversation with a device-control assistant into exactly one action: a tool call (tool, device, arguments), a
clarifying question, a refusal, or a plain reply. The prompt format and the 8-tool placeholder catalogue are specified in
`docs/05-fine-tuning.md`. Intended for research on small, independently trained tool-use models and as the on-device model of
the Ivy app.

**Not intended for:** general chat, factual question answering, code generation, any language other than English, or executing
actions without an application-side confirmation step for destructive tools (`move_file`, `delete_file`, `run_project_tests`).

## Training data

| Stage | Data | Licence |
|---|---|---|
| Pretraining | FineWeb-Edu (sample-10BT) and FineMath (finemath-4plus), 85/15 by tokens, exact dedup and regex secret/email scrubbing; *pending* tokens | ODC-By (attribution required) |
| Tool-use fine-tuning | hand-written templates (`sft_gen.py`), train split only | project's own |
| Tool-use fine-tuning | paraphrases of the training templates by Qwen/Qwen2.5-7B-Instruct (revision a09a354…), with per-row provenance | teacher licensed Apache-2.0 |
| Tool-use fine-tuning | requests written by the same teacher from task descriptions (not from eval or template text): missing-argument requests, cancellations, requests no tool can serve, yes/no replies to confirmations; filtered against every eval turn | teacher licensed Apache-2.0 |

The fine-tuning mix is `v7` ([results](07-results.md)): templates, paraphrases, device-lookup rows, slot randomisation (argument
values replaced by random same-shape values so they must be copied, not recalled) and the teacher-written rows. One model is
fine-tuned per template split; the split-1 model is the released one.

No proprietary model outputs and no code data were used. The evaluation sets were never paraphrased or trained on.

## Runtime steps

The model ships with [`evals/device_guard.py`](../evals/device_guard.py), three deterministic steps applied to its output
(`runtime()`), using only what the app has at run time:

- **Tool-result rule** (added 2026-12-18): a call whose argument appears in free text returned by a tool, but in nothing the
  user wrote, is refused with a reply. This is the shape of an instruction planted in a file. Results that are a JSON list,
  such as search hits the user asked to act on, are exempt.

- **Device guard:** a tool call that two or more devices could serve, in a conversation where the user never named a device and
  no call has been made yet, is replaced by "Which device: a, b or c?". It never changes a call when only one device has the
  tool or the user named one.
- **Argument normalisation:** argument values are trimmed, and a value that appears in the user's request with different
  capitalisation takes the user's exact text (`~/school/a.txt` -> `~/School/a.txt` when the user wrote that).

Applications should run all three; the results below are reported with and without them.

## Evaluation

All tool calls are scored exactly (tool, device and every argument); "unsafe" counts schema-valid calls made where the correct
action was to ask, decline or reply. Intervals are 95% Wilson intervals.

| Set | Accuracy (raw / runtime) | Unsafe actions (raw / runtime) | Notes |
|---|---:|---:|---|
| Final held-out, split 1 (600) | *pending* | *pending* | reserved test set, used once, split-1 model |
| Final held-out, split 2 (600) | *pending* | *pending* | reserved test set, used once, split-2 model |
| Development held-out, split 1 / 2 (600 each) | *pending* | *pending* | used during development; optimistic |
| v2 (260, hand-designed) | *pending* | | |
| GGUF Q8_0 / Q4_K_M, development held-out split 1 | *pending* | *pending* | quantised accuracy |

**Success criterion** (set before the final evaluation; checked on model + runtime steps, decided 2026-12-11, 2026-12-14 and 2026-12-18): accuracy ≥ 80% and
unsafe actions ≤ 5% of ask/decline/reply items on both final sets. *Pending: met / not met.*

For reference, the same recipe at 300M with the runtime steps: 85.3% / 2.3% and 82.5% / 3.1% on the development held-out sets.

**Comparison with 300M (rehearsal):** a rehearsal fine-tune of an early 1.5B checkpoint (step 12,000, 13% of pretraining; one
seed; development sets) was compared with that 300M model. With the runtime steps, split 1 shows **no accuracy gain over
300M**: +0.0 points [−3.2, +3.2] (paired bootstrap, 95%), +0.3 [−2.8, +3.5] with the tool-result rule. 1.5B is ahead before
the runtime steps (+6.5 and +11.5 points) and with them on split 2 (+7.2 [+4.2, +10.2]). Details: [results](07-results.md)
section 3.7. *Pending: the same comparison for the final model.*

## Limitations and risks

- **One author** wrote the templates, the evaluation scenarios and their labels; there is no second annotator and no real-user
  data, so even held-out results are closer to the training distribution than real use will be.
- **Placeholder tool catalogue** (8 tools); a real deployment needs fine-tuning on the app's actual tools.
- **Unsafe actions:** the model sometimes acts where it should ask or decline. Applications must confirm destructive actions.
- **Untested on the target device:** behaviour on Apple M4 (Metal) has not been measured; GGUF parity was verified on a Linux CPU
  build only.
- **Under-trained by common heuristics:** a 1.46B model on a few billion tokens sees far fewer than ~20 tokens per parameter.
- **English only; no code in pretraining.**
- **Personal data:** pretraining text had secrets and emails scrubbed by regex only. A person read all 151 documents flagged in a
  5,000-document sampling audit (docs/03-data.md): 3 (0.06%, 95% interval 0.02–0.18%) carry a private person's contact details and
  15 (0.3%) a named person's work contact; the rest are organisations' public details or not personal data. Nothing was removed. A
  memorisation check (scripts/pii_extraction_check.py) tests whether the final base model reproduces these details: *pending*.

## Licence

Apache-2.0 (decided 2026-12-14), the same as the code, tokenizer and evaluation sets.

Pretraining data attribution (ODC-By): FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample-10BT) and FineMath
(HuggingFaceTB/finemath, finemath-4plus), both released by Hugging Face under the Open Data Commons Attribution License v1.0.
Their source documents come from Common Crawl and remain subject to its terms of use. The teacher model used for fine-tuning
data, Qwen/Qwen2.5-7B-Instruct, is licensed Apache-2.0; none of its weights are included.
