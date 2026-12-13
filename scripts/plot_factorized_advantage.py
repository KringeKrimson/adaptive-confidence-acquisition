"""Render publication-ready plots from the saved offline aggregate."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aca.storage import read_json

STYLES = {
    "correctness": ("Correctness", "#686868", "o"),
    "direct": ("Direct benefit", "#0072B2", "s"),
    "direct_cost_control": ("Cost-adjusted direct", "#272727", "x"),
    "separate": ("Separate rescue / harm", "#D55E00", "^"),
    "disagreement": ("Disagreement × win", "#009E73", "D"),
    "harm_prior": ("Rescue + harm prior", "#A04B8A", "v"),
}
ARCHITECTURES = {"query_first": "Query-only preselection", "answer_first": "Answer-first cascade"}


def save(figure, out, stem):
    for suffix in ("pdf", "png"):
        figure.savefig(out / f"{stem}.{suffix}", bbox_inches="tight", dpi=210)
    plt.close(figure)


def midpoint_mark(ax, x, m, color, interval):
    lo, hi = np.array(m[interval]) * 100
    ax.vlines(x, lo, hi, color=color, alpha=.68, linewidth=1.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = read_json(args.analysis)["architecture"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})
    fig, grid = plt.subplots(2, 2, figsize=(10, 6.7), sharey="row")
    offsets = {"separate": -1, "disagreement": 0, "harm_prior": 1}
    for col, (kind, title) in enumerate(ARCHITECTURES.items()):
        alloc, budgets = (data[kind][key] for key in ("allocation", "budget"))
        for ax, family, field, scale in [(grid[0, col], alloc, "allocation", 100),
                                         (grid[1, col], budgets, "mean_seconds", 1)]:
            keys = [field] if field == "allocation" else ["mean_seconds", "budget_fraction"]
            ax.axhline(0, color="#888888", linestyle="--", linewidth=1)
            for name, (label, color, mark) in STYLES.items():
                if name not in family:
                    continue
                rows = family[name]
                x = [r[keys[0]] * scale for r in rows]
                y = [r["gain_vs_random"] * 100 for r in rows]
                ax.plot(x, y, marker=mark, ms=4, color=color, linewidth=1.2, label=label)
                if name in ("separate", "disagreement", "harm_prior"):
                    i = next(i for i, r in enumerate(rows) if r[keys[-1]] == .5)
                    jitter = 1.4 if field == "allocation" else .019
                    midpoint_mark(ax, x[i] + jitter * offsets[name], rows[i], color, "random_pointwise_95")
            ax.grid(axis="y", alpha=.18)
        grid[0, col].set_title(title)
        grid[0, col].set_xlabel("Strong-model allocation (%)")
        grid[1, col].set_xlabel("Total warm service time (s/query)")
    grid[0, 0].set_ylabel("EM gain vs. rate-matched random (pp)")
    grid[1, 0].set_ylabel("EM gain vs. cost-matched random (pp)")
    handles, labels = grid[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .012))
    fig.subplots_adjust(left=.10, bottom=.17, top=.92, right=.985, wspace=.12, hspace=.45)
    save(fig, args.out, "matched_comparisons")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, sharey=True)
    base = read_json(args.analysis)["cohorts"]["holdback"]
    for ax, (kind, title) in zip(axes, ARCHITECTURES.items()):
        rows = data[kind]["allocation"]
        maxr = 100 * base["rescue"] / base["n"]
        maxh = 100 * base["harm"] / base["n"]
        ax.plot([0, maxh], [0, maxr], linestyle="--", color="#777777", linewidth=1,
                label="Random rates")
        ax.scatter(maxh / 2, maxr / 2, marker="+", s=95, color="#222222", label="Random at 50%")
        for name, series in rows.items():
            label, color, mark = STYLES[name]
            x = [100 * r["harms_per_query"] for r in series]
            y = [100 * r["rescues_per_query"] for r in series]
            ax.plot(x, y, color=color, linewidth=1, alpha=.75)
            ax.scatter(x[2], y[2], label=label, color=color, marker=mark, s=34, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Harmful escalations per 100 queries")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Rescues per 100 queries")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .02))
    fig.subplots_adjust(left=.095, bottom=.29, top=.89, right=.99, wspace=.13)
    save(fig, args.out, "rescue_harm")


if __name__ == "__main__":
    main()
