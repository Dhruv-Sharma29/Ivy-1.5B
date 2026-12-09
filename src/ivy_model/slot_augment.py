"""Slot randomisation: replace argument values in SFT rows with fresh random values of the same shape, consistently everywhere.

    PYTHONPATH=src .venv/bin/python -m ivy_model.slot_augment --data data/sft/v3-train.jsonl --out data/sft/v4-train.jsonl --p 0.5

Why: template and paraphrase rows reuse a small pool of values (~25 directories, 32 file stems, 50 apps), so a model can learn to
RECALL values instead of COPYING them from the request; on held-out phrasing most remaining errors are wrong arguments ("tax" ->
"budget", "/var/log/..." -> "/etc/log/..."). With values that cannot be memorised, copying is the only strategy that works.

For each selected row, every string argument (of the answer and of earlier tool calls) that occurs in a user turn is replaced by
a random value of the same shape (path, file name, app name, message, word), as a whole token, in every message, every call and
the answer. With --user-values, paths and file names found by shape in user turns are randomised too, so rows whose answer has
no arguments (ask_device, decline, ...) also see unfamiliar values: without it, an unfamiliar value predicts "call, don't ask"
(v4 lost most ask_device items on both splits). The row is re-verified (every new value still occurs in a user turn, no old value remains anywhere); if that fails
the original row is kept. Words come from the frozen tokenizer's vocabulary, so values look like real English. Rows keep their
provenance and get "+slots" appended to their kind.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTS = [".txt", ".md", ".pdf", ".docx", ".xlsx", ".csv", ".log", ".json", ".py", ".png", ".pptx", ".yaml", ".jpg", ".zip", ".mp3",
        ".mov", ".html", ".toml", ".sql", ".key", ".pages", ".epub", ".ts", ".rs"]


def load_words(tokenizer_json: Path = ROOT / "tokenizer" / "ivy-bpe-32k" / "tokenizer.json") -> list[str]:
    vocab = json.loads(tokenizer_json.read_text())["model"]["vocab"]
    return sorted({t[1:].lower() for t in vocab if t.startswith("Ġ") and t[1:].isalpha() and t[1:].isascii() and 4 <= len(t) - 1 <= 10})


class Slots:
    def __init__(self, words: list[str], seed: int) -> None:
        self.w, self.r = words, random.Random(seed)

    def word(self) -> str:
        return self.r.choice(self.w)

    def stem(self) -> str:
        k = self.r.random()
        if k < 0.4:
            return self.word()
        if k < 0.7:
            return f"{self.word()}_{self.word()}"
        return f"{self.word()}{self.r.choice(['_', '-', ''])}{self.r.randint(1, 2030)}"

    def filename(self) -> str:
        return self.stem() + self.r.choice(EXTS)

    def directory(self, like: str) -> str:
        parts = [self.r.choice([self.word(), self.word().capitalize(), self.stem()]) for _ in range(self.r.randint(1, 3))]
        root = "~/" if like.startswith("~") else "/"
        return root + "/".join(parts)

    def path(self, like: str) -> str:
        has_file = "." in like.rstrip("/").split("/")[-1]
        d = self.directory(like)
        return f"{d}/{self.filename()}" if has_file else d

    def app(self) -> str:
        return " ".join(self.word().capitalize() for _ in range(self.r.choice([1, 1, 1, 2])))

    def message(self) -> str:
        m = " ".join(self.word() for _ in range(self.r.randint(2, 6)))
        return m[0].upper() + m[1:]

    def like(self, value: str, key: str, tool: str | None) -> str:
        if "/" in value:
            return self.path(value)
        if tool == "open_app" and key == "name":
            return self.app()
        if key == "message":
            return self.message()
        if re.search(r"\.\w{1,5}$", value):
            return self.filename()
        out = self.word()
        return out.capitalize() if value[:1].isupper() else out


def _sub(text: str, mapping: dict[str, str]) -> str:
    for old in sorted(mapping, key=len, reverse=True):  # longest first, whole tokens only
        text = re.sub(r"(?<![\w~/.-])" + re.escape(old) + r"(?![\w/-])", lambda _m, new=mapping[old]: new, text)
    return text


def _walk(obj, mapping):
    if isinstance(obj, str):
        return _sub(obj, mapping)
    if isinstance(obj, dict):
        return {k: _walk(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, mapping) for v in obj]
    return obj


# path and file-name tokens in free text: "~/Documents/a.pdf", "/var/log", "receipt.docx" (trailing punctuation excluded)
SHAPE = re.compile(r"(?<![\w~/.-])(~?/[\w.-]+(?:/[\w.-]+)*|[\w-]+(?:" + "|".join(re.escape(e) for e in EXTS) + r"))(?![\w/-])")


def augment(row: dict, slots: Slots, user_values: bool = False) -> dict | None:
    """The row with its argument values randomised, or None if it has nothing to randomise or fails re-verification."""
    user_text = "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
    calls = [(row["answer"].get("tool"), row["answer"].get("args") or {})] + \
            [(m["call"].get("tool"), m["call"].get("args") or {}) for m in row["messages"] if "call" in m]
    mapping: dict[str, str] = {}
    for tool, args in calls:
        for k, v in args.items():
            if isinstance(v, str) and len(v) >= 2 and v not in mapping and re.search(r"(?<![\w~/.-])" + re.escape(v) + r"(?![\w/-])", user_text):
                mapping[v] = slots.like(v, k, tool)
    if user_values:
        for v in SHAPE.findall(user_text):
            v = v.rstrip(".")
            if len(v) >= 3 and v not in mapping and v != "~/":
                mapping[v] = slots.like(v, "", None)
    if not mapping:
        return None
    new = {**row, "messages": _walk(row["messages"], mapping), "answer": _walk(row["answer"], mapping), "kind": row["kind"] + "+slots"}
    blob = json.dumps([new["messages"], new["answer"]], ensure_ascii=False)
    new_user = "\n".join(m["content"] for m in new["messages"] if m["role"] == "user")
    if any(v not in new_user for v in mapping.values()) or any(
            re.search(r"(?<![\w~/.-])" + re.escape(old) + r"(?![\w/-])", blob) for old in mapping):
        return None
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p", type=float, default=0.5, help="share of rows to randomise (the rest are kept as they are)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--user-values", action="store_true", help="also randomise paths/file names found in user turns (all row kinds)")
    a = ap.parse_args()
    from .cleaning import find_eval_overlap, words
    from .teacher_paraphrase import load_guard
    guard = load_guard()  # v1, v2 and the SFT test sets ...
    for name in ("final_heldout.jsonl", "final_heldout_s2.jsonl"):  # ... plus the reserved final sets
        for line in (ROOT / "evals" / name).read_text().splitlines():
            r = json.loads(line)
            for i, m in enumerate(r["messages"]):
                if m["role"] == "user" and len(words(m["content"])) >= 3:
                    guard[f"{name}:{r['id']}:m{i}"] = m["content"]
    slots = Slots(load_words(), a.seed)
    rng = random.Random(a.seed + 1)
    stats = {"rows": 0, "randomised": 0, "kept": 0, "reverted_eval_overlap": 0}
    with open(a.out, "w") as out:
        for line in Path(a.data).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            stats["rows"] += 1
            new = augment(row, slots, a.user_values) if rng.random() < a.p else None
            if new is not None:  # a random value can turn a short request into a near-copy of an eval utterance
                turns = [m["content"] for m in new["messages"] if m["role"] == "user" and len(words(m["content"])) >= 3]
                if turns and find_eval_overlap(turns, guard, 0.6):
                    stats["reverted_eval_overlap"] += 1
                    new = None
            if new is None:
                stats["kept"] += 1
            else:
                stats["randomised"] += 1
                row = new
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
