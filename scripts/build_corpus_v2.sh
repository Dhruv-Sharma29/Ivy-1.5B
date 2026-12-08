#!/bin/sh
# ~6B-token corpus for the 1.5B run (85/15 FineWeb-Edu / FineMath), frozen tokenizer, CPU only. Same method as build_corpus_v1.sh
# (balanced per-file sampling, exact dedup + scrub, near-dup off, doc-hash val split), larger token budgets.
# Usage: PYTHONPATH=src sh scripts/build_corpus_v2.sh ; then concatenate as in docs/03-data.md into data/tokens/mix-v2/.
set -eu
ulimit -v 40000000   # 40 GB address-space cap: fail this job, never push other users out
echo "=== corpus v2 start $(date -u +%FT%TZ)"
.venv/bin/python -u -m ivy_model.prepare_data --source fineweb-edu --tokenizer tokenizer/ivy-bpe-32k \
  --out data/tokens/v2/fineweb-edu --max-tokens 5100000000 --no-near-dup --balanced-files-prefix sample/10BT/ --progress-every 200000
.venv/bin/python -u -m ivy_model.prepare_data --source finemath --tokenizer tokenizer/ivy-bpe-32k \
  --out data/tokens/v2/finemath --max-tokens 900000000 --no-near-dup --balanced-files-prefix finemath-4plus/ --progress-every 200000
mkdir -p data/tokens/mix-v2
cat data/tokens/v2/fineweb-edu/train-*.bin data/tokens/v2/finemath/train-*.bin > data/tokens/mix-v2/train.bin
cat data/tokens/v2/fineweb-edu/val-*.bin   data/tokens/v2/finemath/val-*.bin   > data/tokens/mix-v2/val.bin
echo "=== corpus v2 end $(date -u +%FT%TZ)"
