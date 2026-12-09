"""Draw the Kaggle cover images (560x280; Kaggle crops the centre 280x280 as the thumbnail, so the content sits there).

    python3 scripts/make_kaggle_covers.py     # -> kaggle/covers/ivy-experiments.png, kaggle/covers/ivy-tool-use-sft.png

The covers live outside the dataset folders so they are not uploaded as data; dataset-metadata.json points at them ("image").
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, INK2, MUTED, GRID = "#1a1a19", "#f2f1ee", "#b9b8b3", "#8a8984", "#3a3a37"
C1, C3 = "#2a78d6", "#1baf7a"  # validated on the dark surface (dataviz validate_palette.js --mode dark)


def canvas():
    fig = plt.figure(figsize=(5.6, 2.8), dpi=100, facecolor=SURFACE)
    return fig


def results(out: Path) -> None:
    # 40M, template split 1: held-out accuracy as each fine-tuning data change is added (docs/07-results.md, section 3.3)
    labels, vals = ["templates", "+para", "+device", "+slots"], [56.7, 62.2, 62.2, 69.3]
    fig = canvas()
    fig.text(0.5, 0.9, "Ivy experiments", ha="center", va="center", color=INK, fontsize=15, fontweight="bold")
    fig.text(0.5, 0.77, "held-out tool-call accuracy, 40M", ha="center", va="center", color=INK2, fontsize=8)
    ax = fig.add_axes([0.27, 0.16, 0.46, 0.5], facecolor=SURFACE)
    ax.bar(range(4), vals, 0.62, color=[C1, C1, C1, C3], zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", color=INK, fontsize=7.5)
    ax.set_ylim(0, 80)
    ax.set_xticks(range(4), labels, color=INK2, fontsize=6.5)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", length=0, pad=3)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def sft(out: Path) -> None:
    fig = canvas()
    fig.text(0.5, 0.9, "Ivy tool-use data", ha="center", va="center", color=INK, fontsize=15, fontweight="bold")
    fig.text(0.5, 0.65, "“open Spotify on my phone”", ha="center", va="center", color=INK, fontsize=9,
             bbox={"boxstyle": "round,pad=0.5", "facecolor": GRID, "edgecolor": "none"})
    fig.text(0.5, 0.5, "↓", ha="center", va="center", color=MUTED, fontsize=11)
    call = '{"tool": "open_app",\n "device": "phone",\n "args": {"name": "Spotify"}}'
    fig.text(0.5, 0.25, call, ha="center", va="center", multialignment="left", color=C3, fontsize=8, family="monospace",
             linespacing=1.5, bbox={"boxstyle": "round,pad=0.6", "facecolor": SURFACE, "edgecolor": C3, "linewidth": 1})
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    d = ROOT / "kaggle" / "covers"
    d.mkdir(parents=True, exist_ok=True)
    results(d / "ivy-experiments.png")
    sft(d / "ivy-tool-use-sft.png")
    print(d)


if __name__ == "__main__":
    main()
