"""Sampling audit for personal data left in the pretraining corpus after the regex scrub (release checklist item 4).

    python3 scripts/pii_audit.py --tokens data/tokens/mix-v2/train.bin --docs 5000 --out reports/pii-audit.json

Draws random documents from a token file (documents end with <|endoftext|>), decodes them and runs detectors the training
scrub does not have (phone numbers, IPv4 addresses, Luhn-valid card numbers, US SSN-shaped numbers, IBANs, street addresses),
plus the scrubbed kinds (email, secrets) to see what got through. The JSON report has only counts and rates (95% Wilson
intervals) and is safe to publish. Flagged snippets go to --review (default under checkpoints/, which git ignores) for a person
to read: a regex hit is not personal data by itself (a school's switchboard number, a math constant that looks like a card
number), so the rates are upper bounds until the snippets are reviewed.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))
from ivy_model.cleaning import scrub_secrets  # noqa: E402
from score import wilson  # noqa: E402

DETECTORS = {
    "phone": re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w.])"),
    "ipv4": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "card": re.compile(r"\b(?:(?:\d{4}[ -]){3}\d{1,7}|\d{4}[ -]\d{6}[ -]\d{5}|\d{13,19})\b"),  # 4-4-4-4, Amex 4-6-5, unbroken
    "ssn": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "street_address": re.compile(r"\b\d{1,5} (?:[A-Z][a-z]+ ){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd)\b\.?"),
}


def luhn(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    return sum(x if i % 2 == 0 else (x * 2 - 9 if x > 4 else x * 2) for i, x in enumerate(d)) % 10 == 0


def public_ipv4(addr: str) -> bool:
    """Private, loopback, link-local and 0.x ranges name no one; 1.1.0.1-style strings are usually version numbers."""
    ip = ipaddress.ip_address(addr)
    return ip.is_global and not addr.startswith(("0.", "1."))


def find(text: str) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for name, rx in DETECTORS.items():
        found = [m.group(0) for m in rx.finditer(text)]
        if name == "card":
            found = [f for f in found if 13 <= len(d := re.sub(r"\D", "", f)) <= 19 and len(set(d)) > 2 and luhn(d)]
        if name == "ipv4":
            found = [f for f in found if public_ipv4(f)]
        if found:
            hits[name] = found
    _, counts = scrub_secrets(text)  # what the training scrub would still replace: it ran before tokenising, so ~0 expected
    for name, n in counts.items():
        hits[f"scrub:{name}"] = [f"<{n} match(es)>"]
    return hits


def sample_docs(tokens: np.ndarray, eot: int, n: int, seed: int, max_tokens: int = 4096) -> list[np.ndarray]:
    rng, docs, seen = random.Random(seed), [], set()
    while len(docs) < n:
        i = rng.randrange(len(tokens))
        lo = i
        while lo > 0 and i - lo < max_tokens and tokens[lo - 1] != eot:
            lo -= 1
        if lo in seen or (lo > 0 and tokens[lo - 1] != eot):
            continue  # inside a document longer than max_tokens: skip rather than audit a fragment
        hi = lo
        while hi < len(tokens) and hi - lo < max_tokens and tokens[hi] != eot:
            hi += 1
        seen.add(lo)
        docs.append(np.asarray(tokens[lo:hi]))
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="data/tokens/mix-v2/train.bin")
    ap.add_argument("--tokenizer", default="tokenizer/ivy-bpe-32k")
    ap.add_argument("--docs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/pii-audit.json")
    ap.add_argument("--review", default="checkpoints/pii-audit-review.jsonl", help="flagged snippets; keep out of git")
    ap.add_argument("--labels", default="checkpoints/pii-audit-labels.json", help="a person's label per flagged doc, if done")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(a.tokenizer) / "tokenizer.json"))
    tokens = np.memmap(a.tokens, dtype=np.uint16, mode="r")
    docs = sample_docs(tokens, tok.token_to_id("<|endoftext|>"), a.docs, a.seed)
    per_doc: dict[str, int] = {}
    matches: dict[str, int] = {}
    Path(a.review).parent.mkdir(parents=True, exist_ok=True)
    with open(a.review, "w") as rev:
        for k, ids in enumerate(docs):
            text = tok.decode(ids.tolist())
            hits = find(text)
            for name, found in hits.items():
                per_doc[name] = per_doc.get(name, 0) + 1
                matches[name] = matches.get(name, 0) + len(found)
            if hits:
                rev.write(json.dumps({"doc": k, "hits": {n: f[:5] for n, f in hits.items()},
                                      "snippet": text[:400]}) + "\n")
    n = len(docs)
    report = {"tokens": a.tokens, "docs_sampled": n, "seed": a.seed,
              "docs_with_any_hit": sum(1 for _ in open(a.review)),
              "by_detector": {name: {"docs": per_doc[name], "matches": matches[name], "doc_rate": round(per_doc[name] / n, 4),
                                     "doc_rate_95ci": [round(x, 4) for x in wilson(per_doc[name], n)]}
                              for name in sorted(per_doc)},
              "note": "regex hits, not confirmed personal data; review the snippets file before quoting these as PII rates"}
    if Path(a.labels).exists():  # counts only; the labels file names documents, so it stays out of git with the snippets
        labels = json.load(open(a.labels))["labels"]
        cats = sorted(set(labels.values()))
        report["person_review"] = {c: {"docs": (k := sum(v == c for v in labels.values())), "doc_rate": round(k / n, 4),
                                       "doc_rate_95ci": [round(x, 4) for x in wilson(k, n)]} for c in cats}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
