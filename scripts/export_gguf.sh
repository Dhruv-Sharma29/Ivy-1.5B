#!/bin/sh
# Export a checkpoint to Hugging Face format, convert to GGUF (f16) with the patched llama.cpp converter, and quantise.
#   third_party/llama.cpp must be checked out at export/llama_cpp/LLAMA_CPP_COMMIT.txt with ivy-pretokenizer.patch applied and
#   llama-quantize built (see docs/08-export.md). Outputs go to checkpoints/exports/NAME-{hf,f16.gguf,q8_0.gguf,q4_k_m.gguf}.
# Usage: PYTHONPATH=src sh scripts/export_gguf.sh CONFIG CKPT NAME
set -eu
CFG=$1; CKPT=$2; NAME=$3
L=third_party/llama.cpp
O=checkpoints/exports
mkdir -p "$O"
.venv/bin/python -m ivy_model.export_hf --config "$CFG" --ckpt "$CKPT" --out "$O/$NAME-hf"
cp tokenizer/ivy-bpe-32k/tokenizer.json "$O/$NAME-hf/"
cat > "$O/$NAME-hf/tokenizer_config.json" <<'EOF'
{"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|endoftext|>", "pad_token": "<|pad|>",
 "model_max_length": 2048, "clean_up_tokenization_spaces": false}
EOF
PYTHONPATH="$L/gguf-py" .venv/bin/python "$L/convert_hf_to_gguf.py" "$O/$NAME-hf" --outfile "$O/$NAME-f16.gguf" --outtype f16
for q in q8_0 q4_k_m; do
  "$L/build/bin/llama-quantize" "$O/$NAME-f16.gguf" "$O/$NAME-$q.gguf" "$(echo $q | tr a-z A-Z)"
done
ls -la "$O/$NAME"-*.gguf
