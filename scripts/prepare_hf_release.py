"""Assemble the Hugging Face model repository for the released model; uploads nothing.

    python3 scripts/prepare_hf_release.py --name 1p5b-final --out checkpoints/release/ivy-1.5b
    hf upload <user>/ivy-1.5b checkpoints/release/ivy-1.5b .      # by hand, with your own login

Takes the outputs of scripts/finalize_1p5b.sh (checkpoints/exports/<name>-hf, the GGUF files, checkpoints/sft-<name>/success_check*.json)
and adds: the model card as README.md with Hugging Face metadata and relative links pointed at GitHub, LICENSE, the runtime steps
(evals/device_guard.py; the success criterion was checked with them) and generation_config.json. Large files are hardlinked.
Refuses while the model card still has *pending* sections or the success check or the memorisation check
(scripts/pii_extraction_check.py) is missing, unless --draft (for a rehearsal).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/Dhruv-Sharma29/Ivy-1.5B/blob/main"
FRONT = """---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- tool-use
- function-calling
- device-control
- gguf
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/finemath
---

"""


def link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def card(text: str) -> str:
    """Relative links in docs/model-card.md point into the GitHub repo once the card is the HF README."""
    def fix(m: re.Match) -> str:
        target = m.group(1)
        if re.match(r"[a-z]+:|#", target):
            return m.group(0)
        return f"]({GITHUB}/{os.path.normpath(os.path.join('docs', target))})"
    return FRONT + re.sub(r"\]\(([^)\s]+)\)", fix, text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="1p5b-final", help="NAME used by finalize_1p5b.sh")
    ap.add_argument("--out", default="checkpoints/release/ivy-1.5b")
    ap.add_argument("--draft", action="store_true", help="allow pending model-card sections and a missing success check")
    a = ap.parse_args()
    hf, sft, out = ROOT / f"checkpoints/exports/{a.name}-hf", ROOT / f"checkpoints/sft-{a.name}", ROOT / a.out
    text = (ROOT / "docs/model-card.md").read_text()
    problems = []
    if not (hf / "model.safetensors").exists():
        sys.exit(f"no Hugging Face export at {hf}; run scripts/finalize_1p5b.sh first")
    if "pending" in text:
        problems.append(f"docs/model-card.md still has {text.count('pending')} 'pending' marker(s)")
    if not (ROOT / "reports/pii-extraction.json").exists():
        problems.append("reports/pii-extraction.json missing (run scripts/pii_extraction_check.py on the final base model)")
    if not (sft / "success_check.json").exists():
        problems.append(f"{sft}/success_check.json missing (the final check has not run)")
    if problems and not a.draft:
        sys.exit("not releasing:\n  " + "\n  ".join(problems))

    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(hf.iterdir()):
        link_or_copy(f, out / f.name)
    cfg = json.loads((hf / "config.json").read_text())
    (out / "generation_config.json").write_text(json.dumps(
        {"eos_token_id": cfg["eos_token_id"], "pad_token_id": cfg["pad_token_id"], "do_sample": False}, indent=1) + "\n")
    ggufs = sorted((ROOT / "checkpoints/exports").glob(f"{a.name}-*.gguf"))
    for g in ggufs:
        link_or_copy(g, out / g.name.replace(a.name, "ivy-1.5b"))
    (out / "runtime").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "evals/device_guard.py", out / "runtime/device_guard.py")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    for f in ("success_check.json", "success_check_raw.json"):
        if (sft / f).exists():
            shutil.copy2(sft / f, out / f)
    (out / "README.md").write_text(card(text))
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    print(json.dumps({"out": str(out), "files": files, "ggufs": len(ggufs), "draft_problems": problems}, indent=1))


if __name__ == "__main__":
    main()
