"""Paraphrase the user turns of template SFT data with an open-weight teacher model, keeping labels exact.

    PYTHONPATH=src .venv/bin/python -m ivy_model.teacher_paraphrase --data data/sft/v1-train.jsonl \
        --out data/sft/v1-train-para.jsonl --variants 3

Only TRAINING rows are paraphrased; the teacher never sees an eval set or a held-out template. A paraphrase is kept only if:
  * every string argument value of the answer that occurs verbatim in the original turn occurs verbatim in the paraphrase
    (paths, app names, messages, queries), integer arguments keep their digits, and every device id/label the original
    mentions is still mentioned (labels never change silently; a changed request is dropped, not relabelled);
  * it is not a near-copy of the original (word Jaccard < 0.9);
  * it does not overlap any eval utterance (word Jaccard >= 0.6 against v1, v2 AND the in-dist/held-out SFT test sets).
Every output row carries a `provenance` record (teacher, revision, licence, licence-file sha256, source row).

Teacher: Qwen/Qwen2.5-7B-Instruct, Apache-2.0 (LICENSE file in the repo, no additional terms on the model card; checked
2026-12-08). Apache-2.0 places no restriction on using the model's outputs; this is a reading of the licence text, not legal advice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from .cleaning import find_eval_overlap, load_ivy_eval_utterances, words

TEACHER = "Qwen/Qwen2.5-7B-Instruct"
SYSTEM = ("You rewrite requests that a user types to a voice/text assistant which controls their devices. Rewrite the request in "
          "{n} clearly different ways a real person might type it: vary wording, word order, formality and length; casual "
          "phrasing, indirect requests and occasional small typos are welcome. Keep the meaning exactly the same. Copy every "
          "file path, app name, quoted text, number and device name EXACTLY as written (same spelling and capitalisation). "
          "Do not add new information, devices, files or steps. Output only the {n} rewrites, one per line, without numbering "
          "or quotes.")
EVAL_SETS = ["sft_indist.jsonl", "sft_heldout.jsonl", "sft_heldout_s2.jsonl"]
# --style: directed rewrites, added after the first pass came out 51% "can/could you ...?" questions
STYLES = {
    "terse": "Write each rewrite as a short, clipped command, the way people type into a search bar or terminal: no greeting, "
             "no 'please', no question, often just a verb and its object.",
    "indirect": "Write each rewrite as a statement of what the user needs or wants, without a direct command or question "
                "(for example starting with 'I need', 'I'd like', 'it would help if', 'time to').",
    "casual": "Write each rewrite in a rushed, casual texting style: lowercase, abbreviations, missing punctuation and one or two "
              "small typos in ordinary words, but never in a file path, app name, quoted text, number or device name.",
    "context": "Write each rewrite with a short bit of situation before or after the request (why they want it, or what they "
               "are doing), keeping the request itself clear.",
}


def jaccard(a: str, b: str) -> float:
    x, y = set(words(a)), set(words(b))
    return len(x & y) / max(1, len(x | y))


def must_keep(turn: str, row: dict) -> list[str]:
    """Substrings a paraphrase of `turn` must contain for the row's label to stay correct."""
    keep = []
    # the answer's arguments, plus those of earlier assistant calls (later turns refer back to them, e.g. corrections)
    arg_sets = [row["answer"].get("args") or {}] + [m["call"].get("args") or {} for m in row["messages"] if "call" in m]
    for args in arg_sets:
        for v in args.values():
            s = str(v)
            if s in turn and s not in keep:
                keep.append(s)
    for d in row["devices"]:
        for name in (d["id"], d.get("label")):
            if name and re.search(r"\b" + re.escape(name) + r"\b", turn):
                keep.append(name)
    return keep


def clean_line(line: str) -> str:
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line.strip())
    return line.strip().strip('"').strip("“”").strip()


def valid(para: str, turn: str, keep: list[str], evals: dict, max_jaccard: float) -> str | None:
    """None if the paraphrase is acceptable, else the reason it is dropped."""
    if not para or len(para) > 3 * len(turn) + 40:
        return "empty_or_long"
    if any(k not in para for k in keep):
        return "lost_argument_or_device"
    if jaccard(para, turn) >= 0.9:
        return "near_copy"
    if len(words(para)) >= 3 and find_eval_overlap([para], evals, max_jaccard):
        return "eval_overlap"
    return None


def load_guard() -> dict:
    """v1/v2 utterances (cleaning's guard) plus every user turn of the in-dist and held-out SFT test sets."""
    ev = load_ivy_eval_utterances()
    root = Path(__file__).resolve().parents[2] / "evals"
    for f in EVAL_SETS:
        for line in (root / f).read_text().splitlines():
            r = json.loads(line)
            for i, m in enumerate(r["messages"]):
                if m["role"] == "user" and len(words(m["content"])) >= 3:
                    ev[f"{f}:{r['id']}:m{i}"] = m["content"]
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="template SFT rows (training split only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--limit", type=int, help="paraphrase only the first N distinct turns (for a dry run)")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max-jaccard", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--style", choices=sorted(STYLES) + ["cycle"], help="directed style; 'cycle' rotates styles per batch")
    a = ap.parse_args()

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
    # distinct paraphrasable turns: first user turn of each row, 3+ words (short replies like "yes" or "the phone" stay as they are)
    turns: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        t = r["messages"][0]["content"] if r["messages"][0]["role"] == "user" else None
        if t and len(words(t)) >= 3:
            turns.setdefault(t, []).append(i)
    keys = list(turns)[: a.limit] if a.limit else list(turns)
    print(f"{len(rows)} rows, {len(turns)} distinct paraphrasable turns, paraphrasing {len(keys)}", flush=True)

    revision = HfApi().model_info(TEACHER).sha
    lic_sha = hashlib.sha256(Path(hf_hub_download(TEACHER, "LICENSE", revision=revision)).read_bytes()).hexdigest()
    prov = {"teacher": TEACHER, "revision": revision, "license": "apache-2.0", "license_sha256": lic_sha}
    tok = AutoTokenizer.from_pretrained(TEACHER, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(TEACHER, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()  # shards load straight to the GPU (no CPU copy)
    evals = load_guard()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    stats: dict[str, int] = {}
    out = open(a.out, "w")
    kept_total = 0
    for b in range(0, len(keys), a.batch):
        batch = keys[b : b + a.batch]
        style = None if not a.style else (sorted(STYLES)[(b // a.batch) % len(STYLES)] if a.style == "cycle" else a.style)
        system = SYSTEM.format(n=a.variants) + (" " + STYLES[style] if style else "")
        prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": t}],
                                           tokenize=False, add_generation_prompt=True) for t in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=60 * a.variants, do_sample=True, temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for t, text in zip(batch, texts):
            seen = set()
            for line in text.splitlines()[: a.variants + 2]:
                p = clean_line(line)
                if not p or p in seen:
                    continue
                seen.add(p)
                # rows sharing this first turn can differ in labels: pick the target row FIRST and check against it
                i = rng.choice(turns[t])
                why = valid(p, t, must_keep(t, rows[i]), evals, a.max_jaccard)
                stats[why or "kept"] = stats.get(why or "kept", 0) + 1
                if why:
                    continue
                r = json.loads(json.dumps(rows[i]))
                r["messages"][0]["content"] = p
                r["kind"] = r["kind"] + "+para" + (f"-{style}" if style else "")
                r["provenance"] = {**prov, "source_row": i, **({"style": style} if style else {})}
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept_total += 1
        print(f"{min(b + a.batch, len(keys))}/{len(keys)} turns, {kept_total} paraphrases kept, {stats}", flush=True)
    out.close()
    print(json.dumps({"kept": kept_total, **stats, **prov}), flush=True)


if __name__ == "__main__":
    main()
