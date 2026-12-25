#!/usr/bin/env python3
"""Regenerate the two report figures from the archived derived CSV tables.

Inputs:
  report/data/action_traces.csv
  report/data/validation_metrics.csv
Outputs:
  report/figures/pipeline.pdf/.png
  report/figures/diagnosis_and_loss.pdf/.png

Requires: matplotlib (tested with 3.11).
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2F5D8A"
BLUE_FILL = "#EAF1F8"
ORANGE = "#B95B12"
ORANGE_FILL = "#FCEBD7"
GRAY = "#555555"
GRAY_FILL = "#F3F3F2"
INK = "#1F2933"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Figure 1: system and adaptation schematic
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, title, lines, fc, ec, title_size=8.4, body_size=7.4, lw=0.8):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK, zorder=4)
    if lines:
        ax.text(x + w / 2, y + h - 5.9, "\n".join(lines), ha="center", va="top",
                fontsize=body_size, color=INK, linespacing=1.25, zorder=4)


def arrow(ax, xy_from, xy_to, rad=0.0, color="#46515E", lw=0.9):
    ax.add_patch(FancyArrowPatch(
        xy_from, xy_to, arrowstyle="-|>", mutation_scale=8,
        connectionstyle=f"arc3,rad={rad}", linewidth=lw, color=color, zorder=1,
        shrinkA=1.5, shrinkB=1.5,
    ))


def make_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 2.28), dpi=240)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((72.0, 38.1), 2.0, 1.8, boxstyle="round,pad=0.15,rounding_size=0.3",
                                facecolor=BLUE_FILL, edgecolor=BLUE, linewidth=0.6))
    ax.text(74.7, 39.0, "frozen base", va="center", fontsize=6.6, color=INK)
    ax.add_patch(FancyBboxPatch((87.0, 38.1), 2.0, 1.8, boxstyle="round,pad=0.15,rounding_size=0.3",
                                facecolor=ORANGE_FILL, edgecolor=ORANGE, linewidth=0.6))
    ax.text(89.7, 39.0, "trained", va="center", fontsize=6.6, color=INK)

    box(ax, 0.8, 10.5, 19.0, 24.5, "Task 1 input",
        ["head + wrist RGB", "640$\\times$480, 10 Hz", "state $s_t$: 18-D", "prompt: Pick and Place"],
        GRAY_FILL, GRAY, title_size=8.3, body_size=7.3)
    ax.text(10.3, 7.2, "fixed contract in\nall compared runs", ha="center", va="center",
            fontsize=6.5, color=GRAY, style="italic", linespacing=1.15)

    ax.add_patch(FancyBboxPatch((23.6, 5.4), 37.2, 32.2, boxstyle="round,pad=0.25,rounding_size=1.1",
                                facecolor="#FBFBF9", edgecolor="#B7BEC7", linewidth=0.7,
                                linestyle=(0, (3, 2)), zorder=0))
    ax.text(42.2, 35.6, "Qwen3-VL backbone", ha="center", va="center", fontsize=8.5,
            fontweight="bold", color=INK)

    box(ax, 25.4, 20.8, 15.8, 11.8, "ViT $\\times$ 24",
        ["base frozen", "+ LoRA $r{=}8$", "3.15 M tuned"], ORANGE_FILL, ORANGE, title_size=8.1, body_size=7.0)
    box(ax, 44.2, 20.8, 14.4, 11.8, "Mergers",
        ["109.1 M", "fully tuned"], ORANGE_FILL, ORANGE, title_size=8.1, body_size=7.0)
    box(ax, 32.4, 8.0, 21.4, 8.2, "Language model", ["4.0 B, frozen"], BLUE_FILL, BLUE,
        title_size=8.1, body_size=7.2)

    box(ax, 64.0, 19.3, 34.6, 14.0, "Action expert",
        ["36 layers, 32-expert MoE", "1.79 B, fully tuned"], ORANGE_FILL, ORANGE, title_size=8.4, body_size=7.3)
    box(ax, 72.8, 5.9, 25.8, 8.4, "Flow-matching head", ["50$\\times$18 action chunk"], GRAY_FILL, GRAY,
        title_size=8.1, body_size=7.2)
    ax.text(85.7, 2.5, "to controller at 10 Hz", ha="center", va="center", fontsize=6.6, color=GRAY)

    arrow(ax, (19.8, 22.9), (27.4, 26.0), rad=-0.05)
    arrow(ax, (41.2, 26.7), (44.2, 26.7))
    arrow(ax, (51.4, 20.8), (51.4, 16.2))
    arrow(ax, (53.8, 11.8), (66.4, 24.7), rad=-0.16)
    ax.text(61.3, 16.1, "conditioning", fontsize=6.5, color=GRAY, rotation=24, ha="center", va="center")
    arrow(ax, (85.7, 19.3), (85.7, 14.3))

    ax.text(42.2, 1.7, "Step 0: $B=0$ in every LoRA branch, so the adapted model reproduces the 40k policy.",
            ha="center", va="center", fontsize=6.8, color=GRAY, style="italic")

    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG / "pipeline.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(FIG / "pipeline.png", bbox_inches="tight", pad_inches=0.015, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: diagnostic action trace and validation loss
# ---------------------------------------------------------------------------
def make_results_figure() -> None:
    traces = read_csv(DATA / "action_traces.csv")
    metrics = read_csv(DATA / "validation_metrics.csv")
    h50 = [float(r["elbow_j3_h50"]) for r in traces]
    let = [float(r["elbow_j3_let"]) for r in traces]
    steps = [int(r["step"]) for r in metrics]
    total = [float(r["total_loss"]) for r in metrics]
    vla = [float(r["vla_loss"]) for r in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.08), dpi=240,
                                   gridspec_kw={"width_ratios": [1.0, 1.06], "wspace": 0.32})

    ax1.plot(range(len(h50)), h50, color=ORANGE, lw=0.85, label="OpenLET-40k ($H{=}50$)", zorder=3)
    ax1.plot(range(len(let)), let, color=BLUE, lw=0.75, alpha=0.9, label="LET zero-shot", zorder=2)
    ax1.set_xlim(0, 700)
    ax1.set_ylim(-2.50, -0.95)
    ax1.set_xlabel("Environment step", labelpad=1.5)
    ax1.set_ylabel("Executed elbow action $j_3$ (rad)", labelpad=1.5)
    ax1.set_title("(a) Diagnosis: reaching cycles vs. no grasp attempt", fontsize=8.0, pad=4)
    ax1.set_xticks([0, 200, 400, 600])
    ax1.set_yticks([-2.0, -1.5, -1.0])
    ax1.tick_params(labelsize=7.0, pad=1.5, length=2.5)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.52, -0.01), fontsize=6.2, frameon=False,
               handlelength=1.6, ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax1.grid(axis="y", color="#E6E8EB", lw=0.45, zorder=0)

    ax2.plot(steps, total, color="#6B7280", lw=1.15, marker="o", ms=2.3, label="Total loss", zorder=2)
    ax2.plot(steps, vla, color="#16805C", lw=1.15, marker="s", ms=2.3, label="VLA flow loss", zorder=3)
    ax2.set_xlim(-200, 10600)
    ax2.set_ylim(0.0335, 0.0565)
    ax2.set_xticks([0, 4000, 8000, 10000])
    ax2.set_yticks([0.035, 0.045, 0.055])
    ax2.tick_params(labelsize=7.0, pad=1.5, length=2.5)
    ax2.set_xlabel("Optimization step", labelpad=1.5)
    ax2.set_ylabel("Validation loss", labelpad=1.5)
    ax2.set_title("(b) Adaptation: validation loss on 50 episodes", fontsize=8.0, pad=4)
    ax2.grid(axis="y", color="#E6E8EB", lw=0.45, zorder=0)
    ax2.legend(loc="lower left", fontsize=6.2, frameon=False, handlelength=1.6,
               handletextpad=0.4, borderaxespad=0.2)
    ax2.annotate("0.0355\n($-32.9\\%$)", xy=(10000, vla[-1]), xytext=(6650, 0.0435),
                 fontsize=6.4, color="#16805C", ha="center", va="center",
                 arrowprops=dict(arrowstyle="-", color="#16805C", lw=0.6, shrinkA=1, shrinkB=2))

    fig.subplots_adjust(left=0.09, right=0.995, top=0.91, bottom=0.19)
    fig.savefig(FIG / "diagnosis_and_loss.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(FIG / "diagnosis_and_loss.png", bbox_inches="tight", pad_inches=0.015, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    make_pipeline()
    make_results_figure()
    print("wrote figures to", FIG)
