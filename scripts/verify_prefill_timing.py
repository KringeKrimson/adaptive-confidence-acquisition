"""Verify Noah Breidung's PR #2 analysis from its exported CSV, without inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def verify(directory, methods=None):
    with (directory / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    report = json.loads((directory / "report.json").read_text())
    assert len(rows) == len({row["query_id"] for row in rows}) == 256
    names = ("small_seconds", "small_prefill_seconds", "small_decode_seconds",
             "probe_seconds", "answer_first_small_seconds", "strong_seconds")
    data = {}
    check = np.testing.assert_allclose

    for split, id_field in (("calibration", "selection_ids"),
                            ("assessment", "assessment_ids_excluded_from_selection")):
        cohort = [row for row in rows if row["split"] == split]
        assert len(cohort) == report["measurement"][split]["queries"] == 128
        if methods is not None:
            assert [r["query_id"] for r in cohort] == methods[id_field]
        c = np.array([float(r["confidence"]) for r in cohort])
        labels = [[r[key] for r in cohort] for key in ("small_correct", "strong_correct")]
        assert all(set(label) <= {"True", "False"} for label in labels)
        ys, yt = (np.array(label) == "True" for label in labels)
        small, prefill, decode, probe, late, strong = (np.array([float(r[k]) for r in cohort]) for k in names)
        check([np.mean([float(r[k]) for r in cohort]) for k in names],
              [report["measurement"][split]["mean_component_seconds"][k] for k in names])
        check(ys.mean(), report["measurement"][split]["direct_small_exact_match"])
        check(yt.mean(), report["measurement"][split]["direct_strong_exact_match"])
        data[split] = c, ys.astype(float), yt.astype(float), small, prefill, decode, probe, late, strong

    def replay(split, thresholds, weight, route):
        c, ys, yt, small, prefill, decode, probe, late, strong = data[split]
        a = (1 - weight) * (c <= thresholds[0]) + weight * (c <= thresholds[1])
        # These expressions reproduce the export. Inclusion of probe time in
        # the answer-first column requires the collection code to verify.
        cost = prefill + probe + (1 - a) * decode if route == "prefill" else late
        return cost + a * strong, ys + a * (yt - ys), a

    _, ys, yt, small, _, _, probe, _, strong = data["assessment"]
    delta = yt - ys
    # This seed reproduces the stored pointwise intervals exactly.
    draws = np.random.default_rng(4907).integers(0, 128, size=(10000, 128))
    mean = lambda v: v[draws].mean(axis=1)
    interval = lambda v: np.quantile(v, [.025, .975])

    def match(cost, outcome, saved):
        p = (cost.mean() - small.mean()) / (strong - small).mean()
        assert 0 <= p <= 1 and saved["feasible"]
        expected = (ys + p * delta).mean()
        check([cost.mean(), p, expected, outcome.mean() - expected],
              [saved["mean_seconds"], saved["strong_probability"], saved["exact_match"],
               saved["router_minus_random_exact_match"]], atol=1e-12, rtol=0)
        if "router_minus_random_paired_95_ci" in saved:
            p_draws = (mean(cost) - mean(small)) / mean(strong - small)
            valid = (0 <= p_draws) & (p_draws <= 1)
            assert int(valid.sum()) == saved["bootstrap_draws_cost_matched"]
            assert len(valid) == saved["bootstrap_draws_total"]
            diff = mean(outcome - ys) - p_draws * mean(delta)
            check(interval(diff[valid]), saved["router_minus_random_paired_95_ci"], atol=1e-12, rtol=0)

    for budget in [report["primary"], *report["frontier"]]:
        target = budget["budget_seconds"]
        switch = strong - small
        assert np.all(switch > 0)
        knots = small.mean() + np.r_[0, np.cumsum(np.sort(switch[delta == 1]))] / 128
        oracle = budget["direct_model_oracle_at_budget_cap"]
        check(np.interp(target, knots, ys.mean() + np.arange(len(knots))/128), oracle["exact_match"])
        check(min(target, knots[-1]), oracle["mean_seconds"])
        for route in ("prefill", "answer_first"):
            record = budget[route]
            plan = record["calibration_plan"]
            thresholds, weight = plan["thresholds"], plan["weight_on_second"]
            cost, outcome, _ = replay("calibration", thresholds, weight, route)
            check([cost.mean(), outcome.mean()], [target, plan["exact_match"]])
            cost, outcome, a = replay("assessment", thresholds, weight, route)
            frozen = record["assessment_frozen"]
            check([cost.mean(), outcome.mean(), a.mean()],
                  [frozen["mean_seconds"], frozen["exact_match"], frozen["strong_probability"]])
            match(cost, outcome, frozen["cost_matched_random_direct"])
            endpoints = [replay("assessment", thresholds, w, route)[0].mean() for w in (0, 1)]
            check(sorted(endpoints), record["assessment_frozen_policy_cost_range_seconds"])
            interpolated = record["assessment_cost_only_interpolation"]
            assert (interpolated is not None) == (min(endpoints) <= target <= max(endpoints))
            if interpolated is not None:
                cost, outcome, a = replay("assessment", thresholds, interpolated["weight_on_second"], route)
                check([cost.mean(), outcome.mean(), a.mean()],
                      [target, interpolated["exact_match"], interpolated["strong_probability"]])
                match(cost, outcome, interpolated["cost_matched_random_direct"])

    plan = report["primary"]["prefill"]["calibration_plan"]
    arguments = ("assessment", plan["thresholds"], plan["weight_on_second"])
    early, outcome, _ = replay(*arguments, "prefill")
    late, late_outcome, _ = replay(*arguments, "answer_first")
    check(outcome, late_outcome)
    same = report["same_decisions"]
    check([early.mean(), late.mean(), (late - early).mean(), (late - early).mean() / late.mean()],
          [same["prefill_mean_seconds"], same["answer_first_mean_seconds"],
           same["seconds_saved_per_query"], same["relative_service_time_saved"]])

    check(interval(mean(late - early)), same["seconds_saved_per_query_paired_95_ci"], atol=1e-12, rtol=0)
    print("All saved intervals, matched costs, and exported frontier point estimates reproduced.")
    print(f"Exported saving: {1000*(late-early).mean():.3f} ms/query.")
    print(f"If answer-first timing excludes the probe, charging it saves {1000*(late+probe-early).mean():.3f} ms/query.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding the PR #2 CSV and JSON")
    parser.add_argument("--methods", type=Path, help="Optional original frozen methods JSON to verify exact split IDs")
    args = parser.parse_args()
    verify(args.directory, json.loads(args.methods.read_text()) if args.methods else None)
