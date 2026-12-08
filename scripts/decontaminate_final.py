"""Keep the reserved final test sets independent of teacher-generated training data.

    PYTHONPATH=src .venv/bin/python scripts/decontaminate_final.py data/sft/v1-train-para.jsonl data/sft/v1-train-s2-para.jsonl

The final sets were generated after teacher paraphrasing started, so the paraphraser's eval guard did not cover them. This drops
every final-set scenario with a user turn (3+ words) whose word Jaccard to any paraphrased training turn is >= --min-jaccard
(default 0.6, the same threshold as the other guards), rewrites the final sets in place, and prints what was removed. Run it
once, before the final sets are used for anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ivy_model.cleaning import find_eval_overlap, words  # noqa: E402

FINAL = ["final_heldout.jsonl", "final_heldout_s2.jsonl"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("para", nargs="+", help="paraphrase files (*-para.jsonl)")
    ap.add_argument("--min-jaccard", type=float, default=0.6)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cands = [json.loads(l)["messages"][0]["content"] for p in a.para for l in Path(p).read_text().splitlines() if l.strip()]
    for name in FINAL:
        path = ROOT / "evals" / name
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        ev = {f"{r['id']}:m{i}": m["content"] for r in rows for i, m in enumerate(r["messages"])
              if m["role"] == "user" and len(words(m["content"])) >= 3}
        hits = find_eval_overlap(cands, ev, a.min_jaccard)
        bad = {h["eval_id"].split(":")[0] for h in hits}
        keep = [r for r in rows if r["id"] not in bad]
        print(json.dumps({"set": name, "rows": len(rows), "dropped": len(bad), "kept": len(keep),
                          "examples": [(h["text"][:70], ev[h["eval_id"]][:70], h["jaccard"]) for h in hits[:3]]},
                         ensure_ascii=False))
        if not a.dry_run:
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))


if __name__ == "__main__":
    main()
