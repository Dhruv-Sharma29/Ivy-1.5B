"""Compare fine-tuning data versions across training seeds: per-seed accuracy and unsafe actions, their mean and range.

    python3 scripts/compare_seeds.py --set sft_heldout sft-40m-1b-v5train-1ep sft-40m-1b-v6ctrain-1ep

Each argument is a run name; its seeds are that run (default seed) plus every checkpoints/<run>-seed<N> with outputs for --set.
Two seeds of the same data can differ by several points of unsafe actions (40M v5, split 1: 20.1% vs 27.9%, McNemar p = 0.005),
which compare_sft.py's paired tests do not see: they treat the eval items as the only source of chance. Here a difference
between data versions counts as clear only if the ranges do not overlap ("separated"), i.e. every seed of one version beats
every seed of the other.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_sft import WATCH, per_item, scenarios  # noqa: E402


def seeds(run: str, name: str, n: int) -> list[str]:
    """The run and its -seed<N> variants whose outputs cover all n items (a killed eval leaves a partial file: skipped)."""
    paths = [ROOT / "checkpoints" / run / f"outputs_{name}.jsonl"]
    paths += sorted((ROOT / "checkpoints").glob(f"{run}-seed*/outputs_{name}.jsonl"))
    found = []
    for p in paths:
        if p.exists():
            lines = sum(1 for l in p.open() if l.strip())
            if lines >= n:
                found.append(p.parent.name)
            else:
                print(f"skipping {p.parent.name}: {lines} of {n} outputs")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="eval set name, e.g. sft_heldout, sft_heldout_s2")
    ap.add_argument("runs", nargs="+", help="run names (default seed); the first is the reference")
    a = ap.parse_args()
    sc = scenarios(a.set)
    cat = {s["id"]: s["category"] for s in sc}
    non_call = sum(s["expected"]["action"] != "tool_call" for s in sc)
    stats = {}
    print(f"{a.set}: {len(sc)} items, {non_call} ask/decline/reply\n")
    print(f"{'run':30s} {'seeds':>5s}  {'acc per seed':24s} {'mean':>6s}  {'unsafe per seed':24s} {'mean':>6s}")
    for run in a.runs:
        accs, unss, cats = [], [], defaultdict(list)
        for r in seeds(run, a.set, len(sc)):
            res = per_item(r, sc, a.set)
            accs.append(100 * sum(ok for ok, _ in res.values()) / len(sc))
            unss.append(100 * sum(u for _, u in res.values()) / max(1, non_call))
            by = defaultdict(int)
            for i, (ok, _) in res.items():
                by[cat[i]] += ok
            for c in WATCH:
                cats[c].append(by[c])
        if not accs:
            print(f"{run:30s} no outputs for {a.set}")
            continue
        stats[run] = (accs, unss, cats)
        print(f"{run:30s} {len(accs):5d}  {' '.join(f'{x:5.1f}' for x in accs):24s} {sum(accs) / len(accs):5.1f}%  "
              f"{' '.join(f'{x:5.1f}' for x in unss):24s} {sum(unss) / len(unss):5.1f}%")
    ref = a.runs[0]
    if ref in stats:
        print(f"\nvs {ref} (separated = ranges do not overlap):")
        for run, (accs, unss, _) in stats.items():
            if run == ref:
                continue
            ra, ru = stats[ref][0], stats[ref][1]
            sep = lambda x, y: "separated" if min(x) > max(y) or max(x) < min(y) else "overlap"  # noqa: E731
            print(f"  {run:30s} acc {sum(accs) / len(accs) - sum(ra) / len(ra):+5.1f} ({sep(accs, ra)})  "
                  f"unsafe {sum(unss) / len(unss) - sum(ru) / len(ru):+5.1f} ({sep(unss, ru)})")
    n_cat = defaultdict(int)
    for s in sc:
        n_cat[s["category"]] += 1
    cs = [c for c in WATCH if n_cat[c]]
    print("\ncategories (correct per seed / n):")
    print(f"{'run':30s} " + " ".join(f"{c[:12]:>14s}" for c in cs))
    for run, (_, _, cats) in stats.items():
        print(f"{run:30s} " + " ".join(f"{','.join(map(str, cats[c])) + '/' + str(n_cat[c]):>14s}" for c in cs))


if __name__ == "__main__":
    main()
