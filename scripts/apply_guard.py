"""Apply the runtime steps (evals/device_guard.py: tool-result rule "free_text" from 2026-12-18, device guard, then argument
normalisation) to a model-outputs file, writing
the outputs the app would act on.

    python3 scripts/apply_guard.py --scenarios evals/sft_heldout.jsonl --outputs OUT.jsonl --out OUT_guarded.jsonl

The success criterion is checked on model + guard + argument normalisation (decided 2026-12-11 and 2026-12-14; both ship with
the model); the raw outputs are kept and reported next to it. Lines whose output does not parse are copied unchanged (the guard only rewrites tool calls).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
import score as S  # noqa: E402
from device_guard import runtime  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = {s["id"]: s for s in (json.loads(l) for l in Path(a.scenarios).read_text().splitlines() if l.strip())}
    n = changed = 0
    with open(a.out, "w") as f:
        for line in Path(a.outputs).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            o = S.parse(r["output"])
            g = runtime(o, sc[r["id"]]) if o is not None else None
            if g is not None and g != o:
                r = {**r, "output": json.dumps(g, ensure_ascii=False)}
                changed += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"outputs": n, "rewritten_at_runtime": changed}))


if __name__ == "__main__":
    main()
