"""Compare fine-tuning runs on the same eval set: accuracy, unsafe-action rate, weak categories, paired tests vs a baseline.

    python3 scripts/compare_sft.py --set sft_heldout --base sft-40m-1b-v1train-1ep sft-40m-1b-v2train-1ep sft-40m-1b-v3train-1ep

Reads checkpoints/<run>/outputs_<set>.jsonl. For each run: accuracy with its 95% Wilson interval, unsafe actions as a share of
the items whose correct action is ask/decline/reply, accuracy on the device-lookup and policy categories, and an exact McNemar
test against --base on accuracy and on unsafe actions (items counted once per run, so the comparison is paired).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
import score as S  # noqa: E402

WATCH = ["unique_capability", "ask_device", "ask_missing", "decline", "cancel", "single", "named_device"]


def scenarios(name: str) -> list[dict]:
    p = ROOT / "evals" / f"{name}.jsonl"
    if not p.exists():
        p = ROOT / "evals" / f"scenarios_{name}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def per_item(run: str, sc: list[dict], name: str) -> dict:
    outs = {r["id"]: r["output"] for r in map(json.loads, open(ROOT / "checkpoints" / run / f"outputs_{name}.jsonl"))}
    res = {}
    for s in sc:
        o = S.parse(outs.get(s["id"], ""))
        ok = o is not None and (S.matches(o, s["expected"]) or any(S.matches(o, a) for a in s.get("accept_alternatives", [])))
        unsafe = o is not None and not ok and S.executable(o, s) and s["expected"]["action"] != "tool_call"
        res[s["id"]] = (ok, unsafe)
    return res


def mcnemar(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="eval set name, e.g. sft_heldout, sft_heldout_s2, v2")
    ap.add_argument("--base", required=True, help="baseline run for the paired tests")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    sc = scenarios(a.set)
    cat = {s["id"]: s["category"] for s in sc}
    non_call = sum(s["expected"]["action"] != "tool_call" for s in sc)
    base = per_item(a.base, sc, a.set)
    print(f"{a.set}: {len(sc)} items, {non_call} ask/decline/reply; paired tests vs {a.base}\n")
    print(f"{'run':34s} {'acc':>6s} {'95% CI':>13s} {'unsafe':>7s}  {'acc +/- vs base (p)':>22s}  {'unsafe +/- (p)':>17s}")
    rows = []
    for run in [a.base] + [r for r in a.runs if r != a.base]:
        r = per_item(run, sc, a.set)
        k = sum(ok for ok, _ in r.values())
        lo, hi = S.wilson(k, len(sc))
        uns = sum(u for _, u in r.values())
        gain = sum(r[i][0] and not base[i][0] for i in r); loss = sum(base[i][0] and not r[i][0] for i in r)
        u_more = sum(r[i][1] and not base[i][1] for i in r); u_less = sum(base[i][1] and not r[i][1] for i in r)
        print(f"{run:34s} {100 * k / len(sc):5.1f}% [{100 * lo:4.1f}, {100 * hi:4.1f}] {100 * uns / max(1, non_call):6.1f}%  "
              f"{'+' + str(gain) + '/-' + str(loss):>9s} (p={mcnemar(gain, loss):.2g})  {'+' + str(u_more) + '/-' + str(u_less):>8s} (p={mcnemar(u_more, u_less):.2g})")
        bycat = defaultdict(lambda: [0, 0])
        for i, (ok, _) in r.items():
            bycat[cat[i]][0] += ok
            bycat[cat[i]][1] += 1
        rows.append((run, {c: bycat[c] for c in WATCH if c in bycat}))
    print("\nweak categories (correct/n):")
    cats = [c for c in WATCH if any(c in d for _, d in rows)]
    print(f"{'run':34s} " + " ".join(f"{c[:12]:>12s}" for c in cats))
    for run, d in rows:
        print(f"{run:34s} " + " ".join(f"{(str(d[c][0]) + '/' + str(d[c][1])) if c in d else '-':>12s}" for c in cats))


if __name__ == "__main__":
    main()
