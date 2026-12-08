"""Fast evaluation runner: batched greedy decoding with a KV cache on an exported Hugging Face checkpoint.

    PYTHONPATH=src .venv/bin/python evals/run_hf.py --model checkpoints/exports/NAME-hf \
        --scenarios evals/sft_heldout.jsonl --out outputs.jsonl

Same prompts (ivy_model.chat_format, as token ids from the frozen tokenizer), greedy decoding, at most 160 new tokens, stop at
<|end|>, so outputs match evals/run_model.py up to numerics; it is much faster for large models because evals/run_model.py
recomputes the whole sequence at every step. The export is made by `python -m ivy_model.export_hf` (logit parity tested in
tests/test_export.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ivy_model import chat_format as CF  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exported HF directory (config.json + model.safetensors)")
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "ivy-bpe-32k" / "tokenizer.json"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from transformers import LlamaForCausalLM

    tok = Tokenizer.from_file(a.tokenizer)
    end_id, pad_id = tok.token_to_id("<|end|>"), tok.token_to_id("<|pad|>")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LlamaForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    sc = [json.loads(l) for l in Path(a.scenarios).read_text().splitlines() if l.strip()][: a.limit]
    prompts = [CF.encode_prompt(tok, s["devices"], s.get("messages") or [{"role": "user", "content": s["user"]}]) for s in sc]
    order = sorted(range(len(sc)), key=lambda i: len(prompts[i]))  # similar lengths per batch: less padding
    outs: dict[int, str] = {}
    for b in range(0, len(order), a.batch):
        idx = order[b : b + a.batch]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):  # left padding, so every row's generation starts at the same position
            p = prompts[i]
            ids[r, width - len(p):] = torch.tensor(p)
            mask[r, width - len(p):] = 1
        with torch.no_grad():
            gen = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=a.max_new, do_sample=False,
                                 eos_token_id=end_id, pad_token_id=pad_id)
        for r, i in enumerate(idx):
            new = gen[r, width:].tolist()
            if end_id in new:
                new = new[: new.index(end_id)]
            outs[i] = tok.decode([t for t in new if t != pad_id], skip_special_tokens=False)
        print(f"{min(b + a.batch, len(order))}/{len(order)}", flush=True)
    with open(a.out, "w") as f:
        for i, s in enumerate(sc):
            f.write(json.dumps({"id": s["id"], "output": outs[i]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
