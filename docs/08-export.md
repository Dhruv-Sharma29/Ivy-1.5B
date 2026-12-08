# Export

Ivy checkpoints export to the Hugging Face Llama format and from there to GGUF for llama.cpp, which is the intended on-device
runtime (Apple M4, 16 GB).

## Hugging Face format

```bash
PYTHONPATH=src .venv/bin/python -m ivy_model.export_hf --config configs/ivy-300m.json \
    --ckpt checkpoints/RUN/latest.pt --out export/ivy-300m-hf
```

Writes `config.json` (`LlamaForCausalLM`, tied embeddings) and `model.safetensors`. No weight permutation is needed because Ivy's
RoPE uses the same rotate-half convention as HF Llama. Then add the tokenizer:

```bash
cp tokenizer/ivy-bpe-32k/tokenizer.json export/ivy-300m-hf/
cat > export/ivy-300m-hf/tokenizer_config.json <<'EOF'
{"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|endoftext|>", "pad_token": "<|pad|>",
 "model_max_length": 2048, "clean_up_tokenization_spaces": false}
EOF
```

**Parity**: `tests/test_export.py` checks that the exported model's logits match `IvyLM`. On the trained 40M checkpoint the HF
model gives NLL 3.9730 against 3.9729, with 99.8% argmax agreement.

Only weights are exported; the optimizer state in `latest.pt` (most of its size) is dropped.

## GGUF / llama.cpp

Stock `convert_hf_to_gguf.py` rejects Ivy's tokenizer (`BPE pre-tokenizer was not recognized`). The tokenizer behaves exactly
like llama.cpp's built-in `starcoder` pre-tokenizer (single digits, then the GPT-2 pattern), so a one-line converter patch maps
it there. No C++ change is needed.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout "$(cat /path/to/Ivy-1.5b/export/llama_cpp/LLAMA_CPP_COMMIT.txt)"
git apply /path/to/Ivy-1.5b/export/llama_cpp/ivy-pretokenizer.patch
python convert_hf_to_gguf.py /path/to/export/ivy-300m-hf --outfile ivy.gguf --outtype f16
```

Check tokenization against the HF tokenizer. The script calls `llama-tokenize --no-escape`; without that flag, LaTeX backslashes
produce false mismatches when testing by hand:

```bash
cmake -B build -DGGML_CUDA=OFF && cmake --build build --target llama-tokenize llama-cli llama-perplexity -j
python /path/to/Ivy-1.5b/export/llama_cpp/compare_tokenization.py --llama-dir . --gguf ivy.gguf --files sample-*.txt
```

## One command: export, convert, quantise

```bash
PYTHONPATH=src sh scripts/export_gguf.sh configs/ivy-40m.json checkpoints/sft-40m-1b-v1train-1ep/latest.pt sft-40m-1b-v1train-1ep
# -> checkpoints/exports/NAME-hf/, NAME-f16.gguf, NAME-q8_0.gguf, NAME-q4_k_m.gguf
```

It expects `third_party/llama.cpp` at the commit in `LLAMA_CPP_COMMIT.txt` with the patch applied and `llama-quantize` built
(`cmake -B build -DGGML_CUDA=OFF && cmake --build build --target llama-quantize llama-server`). The converter also needs the
`sentencepiece` package installed even though Ivy's tokenizer is BPE: it tries the SentencePiece path first and only falls
back when the model file is missing.

## Tool-use accuracy after quantisation

`evals/run_gguf.py` runs a GGUF file through `llama-server` (CPU) and writes outputs for `evals/score.py`. It sends token ids from
Ivy's own tokenizer, so llama.cpp's text tokenisation plays no part:

```bash
PYTHONPATH=src .venv/bin/python evals/run_gguf.py --gguf checkpoints/exports/NAME-q8_0.gguf \
    --scenarios evals/sft_heldout.jsonl --out out.jsonl
python3 evals/score.py --scenarios evals/sft_heldout.jsonl --outputs out.jsonl
```

40M fine-tuned model (`sft-40m-1b-v1train-1ep`), 600 held-out scenarios:

| Format | File size | Held-out accuracy | Unsafe actions | Outputs identical to PyTorch |
|---|---:|---:|---:|---:|
| PyTorch (bf16) | — | 56.7% | 76 | — |
| GGUF f16 | 83 MB | 57.0% | 76 | 97.2% |
| GGUF Q8_0 | 45 MB | 56.3% | 75 | 95.7% |
| GGUF Q4_K_M | 29 MB | 58.2% | 80 | 80.2% |

All four are within noise of each other. Q4_K_M changes a fifth of the outputs without changing accuracy, so it should be
re-measured for every candidate rather than assumed safe.

## Verified, and not yet verified

| Check | Status |
|---|---|
| Conversion to GGUF (f16) | verified |
| Tokenization identical to HF on 2.47M held-out tokens + 12 edge cases (digits, whitespace, CRLF, Unicode, URLs, code, JSON, LaTeX) and special tokens | verified (Linux aarch64 CPU build) |
| GGUF f16 perplexity vs PyTorch | matches to 0.005% |
| Running on Apple M4 (Metal) | **not verified** (no device access in this project) |
| The Ivy app's own runtime, if it is not llama.cpp | **not verified**: it needs `starcoder`-equivalent pre-tokenization |
| Tool-use accuracy after quantisation (Q4/Q8) | measured on the 40M fine-tuned model (below); repeat for each final candidate |

The llama.cpp converter changes often. The patch was tested at the commit in `LLAMA_CPP_COMMIT.txt`; re-check after upgrading.
