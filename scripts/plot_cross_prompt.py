"""Render cross-prompt transitions and Condition B's accuracy-cost ceiling."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aca.storage import read_json


def render(report, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.7), gridspec_kw={"width_ratios": [1, 1.35]})
    labels = ["Both wrong", "Rescue", "Harm", "Both correct"]
    matrix = np.asarray(report["transitions"]["counts"])
    fractions = matrix / matrix.sum(axis=1, keepdims=True)
    left.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    left.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels,
             xlabel="Condition B", ylabel="Condition A", title="Paired correctness transitions")
    left.tick_params(axis="x", labelrotation=25)
    for i, j in np.ndindex(matrix.shape):
        left.text(j, i, f"{matrix[i, j]}\n{100*fractions[i, j]:.0f}%", ha="center",
                  va="center", color="white" if fractions[i, j] > .57 else "#20252a")

    oracle = report["condition_b_oracle"]
    right.plot(oracle["budget"], 100*np.array(oracle["em"]), color="#263d52", linewidth=1.6,
               label="B hindsight oracle")
    b = report["endpoints"]["B"]
    right.plot([b["small_seconds"], b["strong_seconds"]], [100*b["small_em"], 100*b["strong_em"]],
               color="#808080", linestyle="--", label="Random preselection")
    points = report["fixed_allocation"]
    rescue = points["rescue_informed"]
    at_cost = rescue["mean_seconds"]["estimate"]
    right.axvline(at_cost, linestyle=":", color="#aaaaaa", linewidth=1)
    for name, label, mark, color in (("rescue_informed", "A rescue-informed", "o", "#0072B2"),
                                     ("error_informed", "A error-informed", "s", "#D55E00"),
                                     ("unconditional_random", "Equal-call random", "x", "#404040")):
        row = points[name]
        right.scatter(row["mean_seconds"]["estimate"], 100*row["em"]["estimate"], color=color,
                      marker=mark, s=58, label=label, zorder=3)
    matched = report["cost_matched"]["error_informed"]["em"]["estimate"]
    if matched is not None:
        right.scatter(at_cost, 100*matched, marker="s", facecolors="none", edgecolors="#D55E00",
                      s=65, label="A error-informed, same cost", zorder=3)
    right.grid(axis="y", alpha=.2)
    right.set(xlabel="Condition B warm service time (s/query)", ylabel="Expected exact match (%)",
              title="Targeting and the cost ceiling")
    right.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.subplots_adjust(left=.11, right=.985, bottom=.22, top=.92, wspace=.34)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"transfer.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(read_json(args.analysis), args.out)
