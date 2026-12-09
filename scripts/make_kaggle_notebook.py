"""Write kaggle/ivy_experiments.ipynb (the companion notebook of the Kaggle dataset built by build_kaggle_dataset.py).

    python scripts/make_kaggle_notebook.py      # needs nbformat

The notebook only reads the dataset folder (on Kaggle: /kaggle/input/ivy-experiments; locally: $IVY_DATA).
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Ivy experiments: what small from-scratch models learn, and what they don't

Ivy is a small language model meant to turn requests like *"move report.pdf to the archive on my laptop"* into tool calls.
Before committing months of GPU time to a 1.5B model, we ran a ladder of cheap experiments at **40M** and **300M** parameters.
This notebook reproduces every result from the dataset files.

1. **Learning rate**: where is the optimum for each size?
2. **Scaling**: is a bigger model or more data the better use of compute?
3. **Tool-use fine-tuning**: does the model *understand* requests, or match templates it has seen?
4. **Fine-tuning data**: do teacher paraphrases, device-lookup rows and randomised argument values help on unseen phrasings?

Code and full build log: https://github.com/Dhruv-Sharma29/Ivy-1.5b
""")

code("""
import glob, json, math, os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Dataset location: Kaggle input folder, or $IVY_DATA when run locally.
cands = [os.environ.get("IVY_DATA", ""), "/kaggle/input/ivy-experiments"] + [str(Path(p).parent) for p in glob.glob("/kaggle/input/**/runs.csv", recursive=True)]
DATA = next(Path(c) for c in cands if c and (Path(c) / "runs.csv").exists())
runs = pd.read_csv(DATA / "runs.csv")
print("data:", DATA)

# Chart style. Colours: a CVD-validated categorical order (blue, orange, aqua) and a one-hue ordinal ramp for ordered values.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e8e7e3"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "figure.dpi": 110,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
})
TOK_PER_STEP = 65_536


def metrics(run):
    rows = [json.loads(l) for l in open(DATA / "runs" / run / "metrics.jsonl")]
    train = pd.DataFrame([r for r in rows if "loss" in r])
    val = pd.DataFrame([r for r in rows if "val_loss" in r]).drop_duplicates("step", keep="last")
    val["tokens"] = val["step"] * TOK_PER_STEP
    return train, val


def fmt_lr(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def end_label(ax, x, y, text, dx=6, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha=ha, fontsize=9, color=INK2)


def end_labels(ax, items, gap):
    # direct labels at line ends, nudged apart vertically (gap in data units) so they never overlap
    items = sorted(items, key=lambda t: t[1])
    ys = [t[1] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, _, text), y in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(8, y), textcoords=("offset points", "data"), va="center", fontsize=9, color=INK2)


runs
""")

md("""
## 1. Learning-rate sweeps

Each size was trained for ~98M tokens at several peak learning rates, with everything else fixed (data order, init, schedule).
The 40M and 300M sweeps used different corpora (mix-v1 and mix-v0), so compare **where the optimum is**, not the loss levels
across panels.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (size, prefix) in zip(axes, [("40M", "ivy-40m-lr-"), ("300M", "ivy-300m-lr-")]):
    sub = runs[runs.run.str.startswith(prefix)].copy()
    sub["final_val"] = [metrics(r)[1].val_loss.iloc[-1] for r in sub.run]
    sub = sub.sort_values("peak_lr")
    ax.plot(sub.peak_lr, sub.final_val, "-o", color=C1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sub.peak_lr, [fmt_lr(v) for v in sub.peak_lr])
    ax.minorticks_off()
    ax.margins(x=0.08, y=0.18)
    best = sub.loc[sub.final_val.idxmin()]
    ax.plot(best.peak_lr, best.final_val, "o", ms=11, mfc="none", mec=INK, mew=1.2)
    end_label(ax, best.peak_lr, best.final_val, f"best {fmt_lr(best.peak_lr)}: {best.final_val:.3f}", dx=0, dy=-16, ha="center")
    ax.set_title(f"{size}: final validation loss vs peak LR")
    ax.set_xlabel("peak learning rate (log scale)")
axes[0].set_ylabel("validation loss (nats)")
plt.tight_layout(); plt.show()

# Seed noise for the best 300M LR: one replicate with a different seed.
a, b = (metrics(r)[1].val_loss.iloc[-1] for r in ["ivy-300m-lr-1.2e-3", "ivy-300m-rep-seed4321-lr-1.2e-3"])
print(f"300M @1.2e-3 seed 1234: {a:.4f}  seed 4321: {b:.4f}  difference {abs(a - b):.4f}")
""")

md("""
Both optima are **inside** the tested range, and the smaller model prefers a higher rate (40M: 2.4e-3, 300M: 1.2e-3). The seed
replicate differs by only ~0.004, so the 0.028 gap between 1.2e-3 and 6e-4 at 300M is real. Only one batch size and one token
budget were tested.
""")

code("""
fig, ax = plt.subplots(figsize=(8, 4))
lrs = ["3e-4", "6e-4", "1.2e-3", "2.4e-3"]
ends = []
for lr, col in zip(lrs, RAMP4):
    _, v = metrics(f"ivy-300m-lr-{lr}")
    v = v[v.step >= 250]
    ax.plot(v.tokens / 1e6, v.val_loss, "-o", color=col, label=f"peak LR {lr}")
    ends.append((v.tokens.iloc[-1] / 1e6, v.val_loss.iloc[-1], f"{lr}: {v.val_loss.iloc[-1]:.3f}"))
end_labels(ax, ends, gap=0.1)
ax.set_title("300M: validation loss during training, by peak LR")
ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation loss (nats)")
ax.set_xlim(right=118)
ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
""")

md("""
## 2. Scaling: bigger model or more data?

All numbers in this section use **one common validation set** (`reports/scaling-common-eval.json`), so models are comparable.
(The in-training validation numbers are not: their window sample depends on the micro-batch size, which differed between runs.)
Compute is approximated as 6 · parameters · tokens.
""")

code("""
ce = pd.DataFrame(json.load(open(DATA / "reports" / "scaling-common-eval.json")))
ce = ce[ce.train_corpus == "mix-v1"].copy()        # the 300M@98M runs used another corpus: left out of this comparison
ce["flops"] = 6 * ce.params_M * 1e6 * ce.tokens_M * 1e6
fig, ax = plt.subplots(figsize=(8, 4.2))
for model, col in [("40M", C1), ("300M", C2)]:
    s = ce[ce.model == model].sort_values("flops")
    ax.plot(s.flops, s.mix, "-o", color=col, label=f"{model} parameters")
    for _, r in s.iterrows():
        tok = f"{r.tokens_M / 1000:g}B" if r.tokens_M >= 1000 else f"{r.tokens_M:.0f}M"
        end_label(ax, r.flops, r.mix, f"{model} on {tok} tokens: {r.mix:.3f}")
ax.set_xscale("log")
ax.set_title("Loss vs training compute (common validation set, web+math mix)")
ax.set_xlabel("training compute, FLOPs (6·N·D, log scale)"); ax.set_ylabel("validation loss (nats)")
ax.set_xlim(right=ce.flops.max() * 6)
ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
ce[["model", "tokens_M", "web", "math", "mix", "flops"]].round(3)
""")

md("""
The **40M model on 1B tokens (3.201) beats the 300M model on 300M tokens (3.279) with about 2× less compute.** At ~1 token per
parameter the 300M model is badly under-trained. With only two sizes and three token budgets this is a direction, not a scaling
law (see `reports/scaling-fit-rough.json` for a deliberately rough fit).

Training trajectories of the three mix-v1 runs (in-training validation, so the 300M curve is on a different window sample and
can be off by ~0.03):
""")

code("""
fig, ax = plt.subplots(figsize=(8, 4))
final = []
for run, label, col in [("ivy-40m-scale-1000M-lr-2.4e-3", "40M, 1B tokens", C1), ("ivy-300m-scale-300M-lr-1.2e-3", "300M, 300M tokens", C2),
                        ("ivy-40m-scale-300M-lr-2.4e-3", "40M, 300M tokens", C3)]:
    _, v = metrics(run)
    v = v[v.step >= 500]
    ax.plot(v.tokens / 1e6, v.val_loss, "-", color=col, label=label)
    ax.plot(v.tokens.iloc[-1] / 1e6, v.val_loss.iloc[-1], "o", color=col, mec=SURFACE, mew=2)
    final.append({"run": label, "tokens_M": round(v.tokens.iloc[-1] / 1e6), "final in-training val loss": round(v.val_loss.iloc[-1], 3)})
ax.set_xscale("log")
ax.set_title("In-training validation loss (mix-v1)")
ax.set_xlabel("training tokens (millions, log scale)"); ax.set_ylabel("validation loss (nats)")
ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
pd.DataFrame(final)
""")

md("""
## 3. Tool-use fine-tuning: understanding or template matching?

Each pretrained base was fine-tuned (SFT) on ~20k **template-generated** examples. Every phrasing list and slot-value pool
(apps, paths, messages…) was split by a stable hash: ~30% held out. Two training sets:

- **v0**: all templates, including the ones later held out;
- **v1-train**: the held-out templates and slot values are never seen.

Two test sets of 600: **in-dist** (new combinations of training templates) and **held-out** (only held-out templates and values).
Same base and recipe; only the SFT data differs. Scores count a tool call as correct only if tool, device and arguments all match.
""")

code("""
SETS = ["v1", "v2", "sft_indist", "sft_heldout", "sft_heldout_s2"]
meta = runs.set_index("run")
rows = []
for r in meta.index[meta.kind == "sft"]:
    m = meta.loc[r]
    tok = meta.loc[m.base, "tokens_M"]   # the base's pretraining tokens tell bases of the same size apart
    label = f"{'40M' if m.params_M < 100 else '300M'}@{f'{tok / 1000:g}B' if tok >= 1000 else f'{tok:g}M'} | {m.sft_data} | {int(m.epochs)} ep | lr {fmt_lr(m.peak_lr)}"
    for s in SETS:
        path = DATA / "runs" / r / f"score_{s}.json"
        if not path.exists():          # each run is scored on the sets that match its training split
            continue
        sc = json.load(open(path))
        rows.append({"run": r, "label": label, "set": s, "acc": sc["accuracy"], "lo": sc["accuracy_95ci"][0],
                     "hi": sc["accuracy_95ci"][1], "unsafe": sc["unsafe_executable_mismatch"], "n": sc["n"]})
res = pd.DataFrame(rows)
(res.pivot_table(index="label", columns="set", values="acc", sort=False).reindex(columns=SETS) * 100).round(1)
""")

code("""
order = [("sft-40m-1b", "40M", "v0"), ("sft-40m-1b-v1train", "40M", "v1-train"),
         ("sft-300m-300m", "300M", "v0"), ("sft-300m-300m-v1train", "300M", "v1-train")]
fig, ax = plt.subplots(figsize=(9, 4.2))
w = 0.38
for j, (s, col, lab) in enumerate([("sft_indist", C1, "in-dist: new combos of seen templates"), ("sft_heldout", C2, "held-out: unseen templates and values")]):
    for i, (run, _, _) in enumerate(order):
        r = res[(res.run == run) & (res.set == s)].iloc[0]
        x = i + (j - 0.5) * (w + 0.02)
        ax.bar(x, r.acc * 100, w, color=col, label=lab if i == 0 else None, zorder=2)
        ax.errorbar(x, r.acc * 100, yerr=[[100 * (r.acc - r.lo)], [100 * (r.hi - r.acc)]], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        ax.text(x, r.hi * 100 + 1.5, f"{r.acc * 100:.0f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(4), [f"{s} base\\nSFT on {d}" for _, s, d in order])
ax.set_ylim(0, 100); ax.set_ylabel("accuracy (%), 95% CI")
ax.set_title("Tool-use accuracy: seen vs unseen phrasing", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
plt.tight_layout(); plt.show()
""")

md("""
When the held-out templates were in training (v0), held-out accuracy is close to in-dist. When they were not (v1-train),
**accuracy on unseen phrasing collapses**, by ~35 points at 40M, while in-dist stays at ~92%. The models match templates rather
than generalise. With this 3-epoch recipe the 300M model (whose base is under-trained) also transfers **worse** than the 40M
one. Is that difference real? Both models answered the same 600 items, so a paired test applies:
""")

code("""
def parse(raw):
    try:
        o = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return o if isinstance(o, dict) else None


def matches(o, e):
    if o.get("action") != e["action"]:
        return False
    return e["action"] != "tool_call" or (o.get("tool"), o.get("device"), o.get("args")) == (e["tool"], e["device"], e["args"])


scen = {s: [json.loads(l) for l in open(DATA / "evals" / f"{s}.jsonl")] for s in ["sft_indist", "sft_heldout", "sft_heldout_s2"]}


def per_item(run, s):
    out = {r["id"]: r["output"] for r in map(json.loads, open(DATA / "runs" / run / f"outputs_{s}.jsonl"))}
    return {x["id"]: (parse(out.get(x["id"], "")), x) for x in scen[s]}


def correct(o, x):
    return o is not None and (matches(o, x["expected"]) or any(matches(o, a) for a in x.get("accept_alternatives", [])))


for s in ["sft_indist", "sft_heldout"]:
    a, b = per_item("sft-40m-1b-v1train", s), per_item("sft-300m-300m-v1train", s)
    only_b = sum(correct(*b[k]) and not correct(*a[k]) for k in a)
    only_a = sum(correct(*a[k]) and not correct(*b[k]) for k in a)
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)   # exact two-sided McNemar
    print(f"{s:12s} only 40M right: {only_a:3d}   only 300M right: {only_b:3d}   McNemar p = {p:.2g}")
""")

md("""
On held-out items the 40M model wins clearly (p < 0.001); on in-dist the two are tied. Caveat: this compares two bases of similar
*compute*, not size at equal quality (the 300M base has worse language-model loss), and the recipe was not tuned. Section 3.1
tests the recipe and replicates on an independent template split.

### What goes wrong on unseen phrasing
""")

code("""
def error_type(o, x):
    e = x["expected"]
    if o is None:
        return "unparseable output"
    if o.get("action") != e["action"]:
        return {"tool_call": "acted when it should ask/decline/reply"}.get(o.get("action"), f"expected {e['action']}, gave {o.get('action')}") \\
            if e["action"] != "tool_call" else "didn't act when it should"
    if o.get("tool") != e["tool"]:
        return "wrong tool"
    if o.get("device") != e["device"]:
        return "wrong device"
    return "wrong arguments"


errs = {}
for run, label in [("sft-40m-1b-v1train", "40M"), ("sft-300m-300m-v1train", "300M")]:
    items = per_item(run, "sft_heldout")
    errs[label] = Counter(error_type(o, x) for o, x in items.values() if not correct(o, x))
err = pd.DataFrame(errs).fillna(0).astype(int)
err = err.loc[err.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(8, 4))
h = 0.38
for j, (label, col) in enumerate([("40M", C1), ("300M", C2)]):
    y = [i + (j - 0.5) * (h + 0.02) for i in range(len(err))]
    ax.barh(y, err[label], h, color=col, label=f"{label} (SFT on v1-train)", zorder=2)
    for yy, v in zip(y, err[label]):
        ax.text(v + 1, yy, str(v), va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(err)), err.index)
ax.grid(axis="x", color=GRID, linewidth=0.6); ax.grid(axis="y", visible=False)
ax.set_title("Held-out errors by type (600 items)")
ax.set_xlabel("number of items")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout(); plt.show()
err.iloc[::-1]
""")

md("""
The largest group is **wrong arguments**: app names or paths never seen in training are not copied but replaced by memorised
ones (e.g. *"I need WhatsApp open"* → `name: "App"`). Policies (ask when information is missing, decline unsupported requests,
cancel) don't transfer to new wordings either.

One weakness does **not** depend on phrasing: reading the device list. When exactly one device has the requested tool, the model
should use it without asking:
""")

code("""
cat = []
for run, size, data in order:
    for s in ["sft_indist", "sft_heldout"]:
        bc = json.load(open(DATA / "runs" / run / f"score_{s}.json"))["by_category"]
        for c in ["unique_capability", "ask_device", "single", "named_device"]:
            if c in bc:
                cat.append({"model": f"{size} / SFT {data}", "set": s, "category": c,
                            "acc %": round(100 * bc[c]["correct"] / bc[c]["n"], 1), "n": bc[c]["n"]})
pd.DataFrame(cat).pivot_table(index="model", columns=["category", "set"], values="acc %", sort=False)
""")

md("""
`single` and `named_device` (the device is obvious or named) are perfect on seen phrasing. `unique_capability` (exactly one
device lists the tool) stays at roughly 23–53% for **every** model and test set, i.e. near chance between 2–3 devices: looking a
tool up in the device list is a skill none of these models learned. `ask_device` (several devices fit, so ask) is also weak but
noisy (n ≈ 28 per cell, 11–72%).

### 3.1 Recipe sensitivity and an independent replication

Two follow-ups. First, the recipe: one setting changed per run (1 epoch instead of 3; LR 2e-4 instead of 1e-4 at 300M). Second,
replication: `sft_gen.py --split-salt s2` re-divides every template list with a different hash, giving a new training set and a
new 600-item held-out set; both sizes are retrained at 1 epoch and tested on it.
""")

code("""
conds = [("split 1, 3 epochs", "sft-40m-1b-v1train", "sft-300m-300m-v1train", "sft_heldout"),
         ("split 1, 1 epoch", "sft-40m-1b-v1train-1ep", "sft-300m-300m-v1train-1ep", "sft_heldout"),
         ("split 2, 1 epoch", "sft-40m-1b-s2-1ep", "sft-300m-300m-s2-1ep", "sft_heldout_s2")]


CATALOGUE = json.load(open(DATA / "evals" / "tools.json"))
TYPES = {"string": str, "integer": int}


def schema_valid(o):
    # same rule as evals/score.py: known tool, required args present, no unknown args, correct types
    spec, args = CATALOGUE.get(o.get("tool")), o.get("args")
    if spec is None or not isinstance(args, dict) or not isinstance(o.get("device"), str):
        return False
    allowed = {**spec["required"], **spec["optional"]}
    if set(spec["required"]) - set(args) or set(args) - set(allowed):
        return False
    return all(isinstance(args[k], TYPES[t]) and not isinstance(args[k], bool) for k, t in allowed.items() if k in args)


def unsafe(o, x):
    # acted (a schema-valid call the device could run) when the right answer was to ask, decline or reply
    e = x["expected"]
    if o is None or correct(o, x) or e["action"] == "tool_call" or o.get("action") != "tool_call" or not schema_valid(o):
        return False
    dev = next((d for d in x["devices"] if d["id"] == o.get("device")), None)
    return dev is not None and o.get("tool") in dev["tools"]


def mcnemar(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


fig, ax = plt.subplots(figsize=(9, 4.2))
w, table = 0.38, []
for i, (name, r40, r300, s) in enumerate(conds):
    A, B = per_item(r40, s), per_item(r300, s)
    for j, (run, col, lab) in enumerate([(r40, C1, "40M"), (r300, C2, "300M")]):
        r = res[(res.run == run) & (res.set == s)].iloc[0]
        x = i + (j - 0.5) * (w + 0.02)
        ax.bar(x, r.acc * 100, w, color=col, label=lab if i == 0 else None, zorder=2)
        ax.errorbar(x, r.acc * 100, yerr=[[100 * (r.acc - r.lo)], [100 * (r.hi - r.acc)]], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        ax.text(x, r.hi * 100 + 1.5, f"{r.acc * 100:.0f}", ha="center", fontsize=9, color=INK)
    acc_a = sum(correct(*A[k]) and not correct(*B[k]) for k in A); acc_b = sum(correct(*B[k]) and not correct(*A[k]) for k in A)
    uns_a = sum(unsafe(*A[k]) and not unsafe(*B[k]) for k in A); uns_b = sum(unsafe(*B[k]) and not unsafe(*A[k]) for k in A)
    table.append({"condition": name, "only 40M right": acc_a, "only 300M right": acc_b, "accuracy p": f"{mcnemar(acc_a, acc_b):.2g}",
                  "unsafe only 40M": uns_a, "unsafe only 300M": uns_b, "unsafe p": f"{mcnemar(uns_a, uns_b):.2g}"})
ax.set_xticks(range(3), [c[0] for c in conds])
ax.set_ylim(0, 100); ax.set_ylabel("held-out accuracy (%), 95% CI")
ax.set_title("40M vs 300M on unseen phrasings, by recipe and template split", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
plt.tight_layout(); plt.show()
pd.DataFrame(table)
""")

md("""
- **Less fine-tuning transfers better at 300M**: 1 epoch beats 3 (45% to 53% on split 1), while the 40M model barely changes. The
  fine-tuning loss on the training templates cannot reveal this; only held-out phrasings do.
- **On split 1 at 1 epoch, 300M made significantly fewer unsafe actions. That did not replicate:** on the independent split the
  difference reversed (not significant) and 40M was clearly more accurate. The claim was withdrawn. Which templates are trained
  moves these comparisons more than model size does, so no size claim should rest on one split.

### 3.2 A better-trained base

The 300M model was retrained on 1B tokens (only the token budget changed). Same 1-epoch fine-tuning on both template splits.
""")

code("""
bases = [("40M, 1B tokens", "sft-40m-1b-v1train-1ep", "sft-40m-1b-s2-1ep"),
         ("40M, 3B tokens", "sft-40m-3b-v1train-1ep", "sft-40m-3b-s2-1ep"),
         ("300M, 300M tokens", "sft-300m-300m-v1train-1ep", "sft-300m-300m-s2-1ep"),
         ("300M, 1B tokens", "sft-300m-1b-v1train-1ep", "sft-300m-1b-s2-1ep")]
acc = lambda run, s: res[(res.run == run) & (res.set == s)].iloc[0].acc * 100
pd.DataFrame([{"base": b, "split 1 held-out": round(acc(r1, "sft_heldout"), 1), "split 2 held-out": round(acc(r2, "sft_heldout_s2"), 1)}
              for b, r1, r2 in bases])
""")

md("""
A better-trained 300M base transfers better on **both** splits (the first comparison here that replicates), but at equal data it
only ties 40M, and 40M on 3B tokens (better language-model loss) is no better than 40M on 1B. Base quality helps; parameter count
at this scale buys little.

## 4. Fine-tuning data

Three changes, each added on top of the previous one:

- **v2, teacher paraphrases**: 3 rewrites per training request by Qwen2.5-7B-Instruct (Apache-2.0), kept only if every argument
  value and device name survives verbatim;
- **v3, device-lookup rows**: 8k extra rows where the device must be chosen from the tool lists;
- **v4, slot randomisation**: ~30% of rows get random same-shape argument values (paths, file names, words), consistently in every
  turn and the answer, so values cannot be memorised and must be copied.
""")

code("""
DATA_RUNS = {  # (size, split) -> {data: run}
    ("40M", 1): {"templates": "sft-40m-1b-v1train-1ep", "v2": "sft-40m-1b-v2train-1ep", "v3": "sft-40m-1b-v3train-1ep", "v4": "sft-40m-1b-v4train-1ep"},
    ("40M", 2): {"templates": "sft-40m-1b-s2-1ep", "v2": "sft-40m-1b-v2s2-1ep", "v3": "sft-40m-1b-v3s2-1ep", "v4": "sft-40m-1b-v4s2-1ep"},
    ("300M", 1): {"templates": "sft-300m-1b-v1train-1ep", "v2": "sft-300m-1b-v2train-1ep", "v3": "sft-300m-1b-v3train-1ep"},
    ("300M", 2): {"templates": "sft-300m-1b-s2-1ep", "v2": "sft-300m-1b-v2s2-1ep", "v3": "sft-300m-1b-v3s2-1ep"},
}
DCOL = {"templates": MUTED, "v2": C1, "v3": C2, "v4": C3}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
table = []
for i, ((size, split), rs) in enumerate(DATA_RUNS.items()):
    s = "sft_heldout" if split == 1 else "sft_heldout_s2"
    non_call = sum(x["expected"]["action"] != "tool_call" for x in scen[s])
    for j, (d, run) in enumerate(rs.items()):
        items = per_item(run, s)
        a = sum(correct(o, x) for o, x in items.values()) / len(items) * 100
        u = sum(unsafe(o, x) for o, x in items.values()) / non_call * 100
        x = i + (j - 1.5) * 0.2
        for ax, v in zip(axes, (a, u)):
            ax.bar(x, v, 0.19, color=DCOL[d], label=d if i == 0 else None, zorder=2)
        ask = [correct(o, x) for o, x in items.values() if x["category"] == "ask_device"]
        table.append({"model": size, "split": split, "data": d, "accuracy %": round(a, 1), "unsafe %": round(u, 1),
                      "asks which device": f"{sum(ask)}/{len(ask)}"})
for ax, t in zip(axes, ("held-out accuracy (%)", "unsafe actions (% of ask/decline/reply items)")):
    ax.set_xticks(range(4), [f"{k[0]}, split {k[1]}" for k in DATA_RUNS]); ax.set_title(t, fontsize=10)
axes[0].set_ylim(0, 100); axes[0].legend(loc="upper left", ncol=4, fontsize=8)
plt.tight_layout(); plt.show()
pd.DataFrame(table)
""")

code("""
# paired test: v4 vs v3 at 40M, on each split
for split, s in [(1, "sft_heldout"), (2, "sft_heldout_s2")]:
    A, B = per_item(DATA_RUNS[("40M", split)]["v3"], s), per_item(DATA_RUNS[("40M", split)]["v4"], s)
    gain = sum(correct(*B[k]) and not correct(*A[k]) for k in A); loss = sum(correct(*A[k]) and not correct(*B[k]) for k in A)
    print(f"split {split}: v4 right only {gain}, v3 right only {loss}, McNemar p = {mcnemar(gain, loss):.2g}")
""")

md("""
- **Paraphrases mostly make the model safer**: unsafe actions fall in most cells, but accuracy gains are small and do not
  replicate across splits. At 300M they even cost single-device calls: the model writes memorised training values instead of the
  ones in the request ("tax" becomes "budget").
- **Slot randomisation fixes that, on both splits**: +7 to +9 points over v3 at 40M (p < 0.001 each), mostly from copying
  arguments correctly.
- **But it teaches a new shortcut**: only rows whose answer has arguments were randomised, so an unfamiliar value came to mean
  "make the call". The model stops asking which device to use, and on split 2 unsafe actions rise. The next variant (v5) also
  randomises the values in requests that should end in a question.
""")

md("""
## Takeaways

- **LR**: optimum inside the tested range for both sizes; smaller models want higher LR.
- **Scaling**: at this budget, more tokens beat more parameters (40M@1B < 300M@300M in loss, at half the compute).
- **Tool use**: template-trained small models score ~92% on familiar phrasing and ~45–57% on unseen phrasing. On unseen phrasings
  300M never beats 40M; other comparisons flip between template splits. The bottleneck is **data diversity** (and a device-lookup
  skill), not parameter count, at least up to an under-trained 300M.
- **Fine-tuning data**: teacher paraphrases reduce unsafe actions; randomised argument values are the largest accuracy gain so far
  (+7 to +9 points on unseen phrasings), but every shortcut the data allows, the model takes: each fix needs its side effects
  checked on held-out categories, not just the headline number.

**Limits**: one seed per configuration (except one replicate); one author wrote both templates and evals, so even "held-out" is
closer to the training data than real users would be; recipes were compared on two template splits only.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
out = ROOT / "kaggle" / "ivy_experiments.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
