"""Reproduce the exploratory routing budget frontier from archived development data."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[1]


def read_result(name):
    return json.loads((REPO / "results" / f"{name}.json").read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def oracle_knots(archive, n, small, strong):
    """Verify the archived knots for the unit-gain, positive-cost oracle."""
    counts = archive["complementarity"]
    rescues = counts["rescues"]
    harms = counts["harms"]
    expected_em = (counts["both_correct"] + harms + np.arange(rescues + 1)) / n
    costs = np.asarray(archive["mean_seconds"], dtype=float)
    increments = np.diff(costs)

    if (
        not archive["free_label_oracle"]
        or sum(counts.values()) != n
        or len(costs) != rescues + 1
        or not np.all(np.isfinite(costs))
        or not np.isclose(costs[0], small["mean_seconds"], rtol=0, atol=1e-12)
        or np.any(increments <= 0)
        or np.any(np.diff(increments) < -1e-12)
        or expected_em[0] != small["accuracy"]
        or (counts["both_correct"] + rescues) / n != strong["accuracy"]
    ):
        raise ValueError("Oracle costs, complementarity or model endpoints are inconsistent")
    np.testing.assert_allclose(archive["accuracy"], expected_em, rtol=0, atol=1e-12)
    return costs, expected_em


def random_at_budget(budgets, small, strong):
    small_cost, strong_cost = small["mean_seconds"], strong["mean_seconds"]
    if not (strong_cost > small_cost and strong["accuracy"] >= small["accuracy"]):
        raise ValueError("Expected the archived Qwen endpoints to increase in cost and quality")
    p = np.clip((np.asarray(budgets) - small_cost) / (strong_cost - small_cost), 0, 1)
    return small["accuracy"] + p * (strong["accuracy"] - small["accuracy"])


def adaptive_under_cap(points):
    """Best observed single frozen rule per cap, without policy interpolation."""
    best = -1.0
    frontier = []
    for cost, accuracy in sorted(points, key=lambda point: (point[0], -point[1])):
        if accuracy > best:
            best = accuracy
            frontier.append((cost, accuracy))
    return np.array(frontier).T


def assess(development_cache=None):
    protocol = read_result("pregeneration_protocol")
    audit = read_result("pregeneration_audit")
    development = read_result("qwen15_development")
    n = audit["n_assessment"]
    if (
        fingerprint(protocol) != audit["protocol_hash"]
        or protocol["original_methods_hash"] != development["methods_hash"]
        or n != development["n_assessment"]
        or not audit["no_new_gpu_inference"]
        or audit["original_test_records_read"]
        or audit["reserved_test_records_read"]
        or development["test_predictions_read"]
    ):
        raise ValueError("Expected matching, development-only inputs with frozen methods")

    rows = development["results"]
    small = next(r for r in rows if r["method"] == "small-only")
    strong = next(r for r in rows if r["method"] == "strong-only")
    adaptive = {r["penalty"]: r for r in rows if r["method"] == "adaptive"}
    audited = {r["penalty"]: r for r in audit["families"]["original-adaptive"]["points"]}
    if adaptive.keys() != audited.keys() or adaptive.keys() != set(protocol["penalties"]):
        raise ValueError("Original adaptive penalties do not match the audit")
    for penalty, row in adaptive.items():
        if row["n"] != n:
            raise ValueError("Adaptive rule has the wrong assessment size")
        saved = audited[penalty]["assessment"]
        fields = ("accuracy", "mean_seconds", "ic_rate", "strong_rate")
        np.testing.assert_allclose(
            [row[key] for key in fields], [saved[key] for key in fields], rtol=0, atol=1e-12
        )
    components = audit["components"]["assessment"]
    np.testing.assert_allclose(
        [small["mean_seconds"], strong["mean_seconds"]],
        [components["small_seconds"], components["strong_seconds"]],
        rtol=0,
        atol=1e-12,
    )

    if development_cache is not None:
        from aca.pregeneration import load_development, oracle

        _, assessment, _ = load_development(
            development_cache, REPO / "results" / "qwen15_methods.json"
        )
        for key, answer_first in (("oracle_preselection", False), ("oracle_answer_first", True)):
            rebuilt = oracle(assessment, answer_first=answer_first)
            original = audit[key]
            if rebuilt["complementarity"] != original["complementarity"]:
                raise ValueError(f"Cached counts differ for {key}")
            for field in ("mean_seconds", "accuracy"):
                np.testing.assert_allclose(rebuilt[field], original[field], rtol=0, atol=1e-12)
            audit[key] = rebuilt

    oracle = oracle_knots(audit["oracle_preselection"], n, small, strong)
    answer_first = oracle_knots(audit["oracle_answer_first"], n, small, strong)
    return n, small, strong, adaptive, oracle, answer_first


def plot(out, development_cache=None):
    n, small, strong, adaptive, (oracle_cost, oracle_em), answer_first = assess(development_cache)
    points = sorted({(r["mean_seconds"], r["accuracy"]) for r in adaptive.values()})
    adaptive_cost, adaptive_em = adaptive_under_cap(points)
    highlight = adaptive[0.4]
    budget = highlight["mean_seconds"]
    random_em = float(random_at_budget(budget, small, strong))
    # Between knots, randomize the next equal-value rescue. At a hard deterministic
    # cap, use the last affordable knot instead.
    oracle_value = float(np.interp(budget, oracle_cost, oracle_em))
    oracle_hard = oracle_em[np.searchsorted(oracle_cost, budget, side="right") - 1]
    answer_first_value = float(np.interp(budget, *answer_first))
    gap = 100 * (oracle_value - random_em)
    right = max(points[-1][0], strong["mean_seconds"], oracle_cost[-1]) + 0.055
    random_cost = [small["mean_seconds"], strong["mean_seconds"], right]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "aca-oracle-routing",
    })
    fig, ax = plt.subplots(figsize=(9.2, 5.35))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.78, bottom=0.26)
    fig.text(0.105, 0.915, "Routing headroom under a compute budget",
             fontsize=18, weight="bold", color="#172138")
    fig.text(0.105, 0.855, f"TriviaQA development assessment ({n} questions)  |  Qwen2.5 1.5B and 14B",
             fontsize=10.5, color="#45516a")

    ax.plot([*oracle_cost, right], 100 * np.r_[oracle_em, oracle_em[-1]],
            color="#693d96", lw=2.4, label="Oracle preselection")
    ax.plot(random_cost, 100 * random_at_budget(random_cost, small, strong),
            "--", color="#315b78", lw=2.2, label="Random preselection")
    ax.step([*adaptive_cost, right], 100 * np.r_[adaptive_em, adaptive_em[-1]], where="post",
            color="#a84919", lw=2.0, label="Frozen adaptive IC")
    point_cost, point_em = np.asarray(points).T
    ax.scatter(point_cost, 100 * point_em, color="#a84919", edgecolor="white", s=39, zorder=4)
    ax.annotate("", xy=(budget, 100 * oracle_value), xytext=(budget, 100 * random_em),
                arrowprops={"arrowstyle": "<->", "color": "#8a71a2", "linewidth": 1.15})
    ax.annotate(f"{gap:.1f} pp at {budget:.3f} s", xy=(budget, 50),
                xytext=(8, 0), textcoords="offset points", color="#634584", fontsize=9)

    ax.set(xlim=(small["mean_seconds"] - 0.026, right), ylim=(34.5, 63),
           xlabel="Budget cap (mean warm seconds per query)", ylabel="Exact match (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2eb", lw=0.7)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.20), ncol=3, frameon=False,
              borderaxespad=0, fontsize=9)
    fig.text(0.105, 0.076,
             "Oracle uses observed correctness and costs. Oracle and random curves use expected budgets.\n"
             "Adaptive steps show the best affordable frozen rule; dots are measured operating points.",
             fontsize=8.4, color="#45516a", linespacing=1.35)

    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Date": None} if out.suffix == ".svg" else None
    fig.savefig(out, dpi=180, metadata=metadata)
    plt.close(fig)
    print(f"At {budget:.6f} s/query (lambda=0.4): adaptive {highlight['accuracy']:.4%}, "
          f"random {random_em:.4%}, oracle {oracle_value:.4%}, hard-cap oracle {oracle_hard:.4%}, "
          f"answer-first oracle {answer_first_value:.4%}; oracle minus random {gap:.4f} pp.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output figure, e.g. oracle_routing.svg")
    parser.add_argument("--development-cache", type=Path,
                        help="Optional original development cache for rebuilding and checking both oracles")
    args = parser.parse_args()
    plot(args.out, args.development_cache)


if __name__ == "__main__":
    main()
