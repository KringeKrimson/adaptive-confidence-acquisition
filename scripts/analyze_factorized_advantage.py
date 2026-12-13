"""Reproduce the factorized advantage development holdback on CPU."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

from aca.benefit import PROTOCOL as BENEFIT
from aca.factorized_advantage import (
    FORMULATIONS, NEW, PROTOCOL_SHA256, Predictors, cost_arrays, cost_weights,
    full_oracle, interpolate, load_cohort, percentile, prepare_split, quota_cutoff, quota_draws,
    random_probability, threshold_actions,
)
from aca.storage import atomic_json, fingerprint, read_json


def routed(cohort, architecture, score, cutoffs, overhead):
    actions = [threshold_actions(score, cutoff) for cutoff in cutoffs]
    return family(cohort, architecture, actions, overhead)


def family(cohort, architecture, actions, overhead):
    # Shared direct endpoints bypass features and duplicated inference.
    return (np.asarray([np.zeros_like(cohort.small), np.ones_like(cohort.small), *actions]),
            np.asarray([cohort.small_time, cohort.strong_time,
                        *[cost_arrays(cohort, architecture, a, overhead) for a in actions]]))


def calibrated_cost_control(train, cal, architecture, prediction, overhead):
    increment = prediction[:, 2] - (prediction[:, 1] if architecture == "query_first" else 0)
    definitions, actions = [], []
    for penalty in BENEFIT["penalties"]:
        score = prediction[:, 0] - penalty * increment / train.strong_time.mean()
        candidates = []
        for threshold in np.r_[-3., np.linspace(-2, 2, 81), 3.]:
            a = score > threshold
            cost = cost_arrays(cal, architecture, a, overhead).mean()
            utility = (cal.small + a * cal.delta).mean() - penalty * cost / cal.strong_time.mean()
            candidates.append((utility, -cost, threshold, a))
        _, _, threshold, a = max(candidates, key=lambda row: row[:3])
        definitions.append((penalty, float(threshold)))
        actions.append(a)
    return definitions, family(cal, architecture, actions, overhead)


def cost_control(train, cohort, architecture, prediction, overhead, definitions):
    increment = prediction[:, 2] - (prediction[:, 1] if architecture == "query_first" else 0)
    actions = [prediction[:, 0] - penalty * increment / train.strong_time.mean() > threshold
               for penalty, threshold in definitions]
    return family(cohort, architecture, actions, overhead)


def population(cohort):
    d = cohort.delta
    return dict(n=len(d), small_em=float(cohort.small.mean()), strong_em=float(cohort.strong.mean()),
                both_correct=int(cohort.small.sum() - (d == -1).sum()),
                both_wrong=int((cohort.small + cohort.strong == 0).sum()),
                rescue=int((d == 1).sum()), harm=int((d == -1).sum()),
                small_seconds=float(cohort.small_time.mean()), strong_seconds=float(cohort.strong_time.mean()),
                faster_strong_queries=int((cohort.strong_time < cohort.small_time).sum()))


def discrimination(cohort, name, prediction):
    d = cohort.delta
    def metrics(target, score):
        if len(np.unique(target)) != 2:
            return dict(auroc=None, average_precision=None)
        return dict(auroc=float(roc_auc_score(target, score)),
                    average_precision=float(average_precision_score(target, score)))

    result = dict(rescue_rank=metrics(d == 1, prediction[:, 0]),
                  harm_from_low_rank=metrics(d == -1, -prediction[:, 0]))
    if name in NEW:
        result.update(rescue_probability=metrics(d == 1, prediction[:, 1]),
                      harm_probability=metrics(d == -1, prediction[:, 2]),
                      benefit_mse=float(np.mean((d - prediction[:, 0]) ** 2)))
    if name == "correctness":
        result["small_correctness"] = metrics(cohort.small, 1 - prediction[:, 0])
    if name == "direct":
        result["benefit_mse"] = float(np.mean((d - prediction[:, 0]) ** 2))
    return result


def estimate(accuracy, rescue, harm, allocation, small, random, oracle, rescue_base):
    gain = accuracy - random
    denom = oracle - random
    if not np.allclose(accuracy - small, rescue - harm, atol=1e-12):
        raise ValueError("Signed benefit must equal rescue minus harm")
    return dict(em=float(accuracy), expected_signed_benefit=float(accuracy - small),
                signed_benefit_per_escalation=float((accuracy - small) / allocation) if allocation else None,
                strong_fraction=float(allocation), rescue_recall=float(rescue / rescue_base) if rescue_base else None,
                rescues_per_query=float(rescue), harms_per_query=float(harm),
                harms_per_escalation=float(harm / allocation) if allocation else None,
                random_em=float(random), gain_vs_random=float(gain),
                oracle_em=float(oracle), oracle_headroom_recovered=float(gain / denom) if denom > 1e-12 else None)


def allocation_summary(cohort, predictions, draws, fractions):
    n = len(cohort.delta)
    d = cohort.delta
    draws = np.vstack((np.arange(n), draws))
    sampled = d[draws]
    rescue_base = (sampled == 1).mean(axis=1)
    harm_base = (sampled == -1).mean(axis=1)
    small = cohort.small[draws].mean(axis=1)
    results = {}
    for frac in fractions:
        random = small + frac * (rescue_base - harm_base)
        ceiling = small + np.minimum(frac, rescue_base) - np.maximum(0, frac - (1 - harm_base))
        vectors = {}
        for name, prediction in predictions.items():
            a = quota_draws(prediction[draws, 0], frac)
            rescue = (a * (sampled == 1)).mean(axis=1)
            harm = (a * (sampled == -1)).mean(axis=1)
            vectors[name] = small + rescue - harm, rescue, harm
        for name, (em, rescue, harm) in vectors.items():
            direct = vectors["direct"][0]
            correctness = vectors["correctness"][0]
            m = estimate(em[0], rescue[0], harm[0], frac, small[0], random[0], ceiling[0], rescue_base[0])
            m.update(gain_vs_direct=float(em[0] - direct[0]), random_pointwise_95=percentile((em - random)[1:]),
                     direct_pointwise_95=percentile((em - direct)[1:]),
                     gain_vs_correctness=float((em - correctness)[0]),
                     correctness_pointwise_95=percentile((em - correctness)[1:]),
                     em_pointwise_95=percentile(em[1:]), harm_pointwise_95=percentile(harm[1:]))
            if frac == .5 and name in NEW:
                m["direct_familywise_95"] = percentile((em - direct)[1:], 6)
            results.setdefault(name, []).append(dict(allocation=frac, **m))
    return results


def draw_weights(draws, n):
    flat = (np.arange(len(draws))[:, None] * n + draws).ravel()
    counts = np.bincount(flat, minlength=len(draws) * n).reshape(-1, n)
    return np.vstack((np.ones(n), counts)) / n


def economic_summary(cal, cohort, families, cal_families, draws, fractions):
    weights = draw_weights(draws, len(cohort.delta))
    sc, tc = weights @ cohort.small_time, weights @ cohort.strong_time
    small = weights @ cohort.small
    d = cohort.delta
    rescue_base, harm_base = weights @ (d == 1), weights @ (d == -1)
    incremental = tc - sc
    if np.any(incremental <= 0):
        raise ValueError("The random benchmark requires more expensive strong-only service in aggregate")
    means = {name: (weights @ costs.T, weights @ actions.T,
                    weights @ (actions * (d == 1)).T, weights @ (actions * (d == -1)).T)
             for name, (actions, costs) in families.items()}
    result = {}
    for frac in fractions:
        target = sc + frac * incremental
        random = small + frac * (rescue_base - harm_base)
        ceiling = full_oracle(cohort, weights, target)
        points = {}
        cal_budget = cal.small_time.mean() + frac * (cal.strong_time - cal.small_time).mean()
        for name, (costs, actions, rescue, harm) in means.items():
            matched = cost_weights(costs, target)
            if not np.allclose(interpolate(costs, matched), target, atol=1e-12):
                raise ValueError("Inexact interpolation")
            points[name] = tuple(interpolate(x, matched) for x in (actions, rescue, harm))
        for name, (actions, rescue, harm) in points.items():
            em = small + rescue - harm
            direct = small + points["direct"][1] - points["direct"][2]
            adjusted = small + points["direct_cost_control"][1] - points["direct_cost_control"][2]
            correctness = small + points["correctness"][1] - points["correctness"][2]
            selected = cost_weights(cal_families[name][1].mean(axis=1), cal_budget)
            costs, a, r, h = [values[:, selected[0][0]] * (1 - selected[2][0])
                              + values[:, selected[1][0]] * selected[2][0] for values in means[name]]
            deploy_random_rate = random_probability(costs, sc, tc)
            deploy_gain = r - h - deploy_random_rate * (rescue_base - harm_base)
            m = estimate(em[0], rescue[0], harm[0], actions[0], small[0], random[0], ceiling[0], rescue_base[0])
            m.update(budget_fraction=frac, mean_seconds=float(target[0]), gain_vs_direct=float(em[0]-direct[0]),
                     gain_vs_direct_cost_control=float(em[0] - adjusted[0]),
                     random_pointwise_95=percentile((em - random)[1:]),
                     direct_pointwise_95=percentile((em - direct)[1:]),
                     gain_vs_correctness=float((em - correctness)[0]),
                     correctness_pointwise_95=percentile((em - correctness)[1:]),
                     em_pointwise_95=percentile(em[1:]), harm_pointwise_95=percentile(harm[1:]),
                     calibration_frozen=dict(mean_seconds=float(costs[0]), strong_fraction=float(a[0]),
                                             em=float(small[0] + r[0] - h[0]), gain_vs_random=float(deploy_gain[0]),
                                             random_pointwise_95=percentile(deploy_gain[1:]),
                                             exact_match=bool(sc[0] <= costs[0] <= tc[0])))
            if name in NEW:
                m["random_familywise_95"] = percentile((em - random)[1:], 48)
                m["direct_familywise_95"] = percentile((em - direct)[1:], 48)
            result.setdefault(name, []).append(m)
    return result


def cutoffs_for(prediction, protocol):
    return [quota_cutoff(prediction[:, 0], frac)
            for frac in protocol["evaluation"]["threshold_calibration_fractions"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-cache", type=Path, required=True)
    parser.add_argument("--original-methods", type=Path, default=Path("results/qwen15_methods.json"))
    parser.add_argument("--protocol", type=Path, default=Path("results/factorized_advantage/protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha256(args.protocol.read_bytes()).hexdigest()
    if protocol_sha != PROTOCOL_SHA256:
        raise ValueError("Frozen protocol checksum mismatch")
    protocol = read_json(args.protocol)
    train_q, cal_q, holdback_q = prepare_split(args.paired_cache, args.original_methods, protocol)
    manifest = protocol["manifest_fingerprint"]
    train = load_cohort(args.paired_cache, train_q, manifest)
    cal = load_cohort(args.paired_cache, cal_q, manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    arch = ("query_first", "answer_first")
    fitted, cutoffs, cal_families, direct_controls, cal_times = {}, {}, {}, {}, {}
    for kind in arch:
        model = fitted[kind] = Predictors(kind, train)
        cutoffs[kind], cal_families[kind], cal_times[kind] = {}, {}, {}
        for name in FORMULATIONS:
            pred, overhead = model.timed(name, cal)
            cutoffs[kind][name] = cutoffs_for(pred, protocol)
            cal_families[kind][name] = routed(cal, kind, pred[:, 0], cutoffs[kind][name], overhead)
            cal_times[kind][name] = float(overhead.mean())
            if name == "direct":
                direct_controls[kind], cal_families[kind]["direct_cost_control"] = calibrated_cost_control(
                    train, cal, kind, pred, overhead)
    # Seal thresholds before opening holdback labels/timings.
    frozen = dict(protocol_sha256=protocol_sha,
                  split_hashes=[fingerprint([q["id"] for q in rows]) for rows in (train_q, cal_q, holdback_q)],
                  thresholds={kind: {name: [[x if np.isfinite(x) else None, p] for x, p in cuts]
                                      for name, cuts in cutoffs[kind].items()} for kind in arch},
                  direct_controls=direct_controls,
                  calibration_prediction_mean_seconds=cal_times,
                  source_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in
                                 (Path(__file__), Path(__file__).parent.parent / "src/aca/factorized_advantage.py")})
    atomic_json(args.out / "calibration_freeze.json", frozen)
    print("Calibration frozen:", fingerprint(frozen), flush=True)
    holdback = load_cohort(args.paired_cache, holdback_q, manifest)
    print("Evaluating fixed scores and costs on the retrospective holdback.", flush=True)
    n = len(holdback.delta)
    draws = np.random.default_rng(49126).integers(n, size=(10000, n))
    summary = dict(protocol_sha256=protocol_sha, calibration_freeze_fingerprint=fingerprint(frozen),
                   cohorts=dict(fit=population(train), calibration=population(cal), holdback=population(holdback)),
                   timing_environment=dict(platform=platform.platform(), python=platform.python_version(),
                                           sklearn=sklearn.__version__, numpy=np.__version__),
                   architecture={}, gate_passes=[])
    private = {}
    for kind in arch:
        predictions, families = {}, {}
        private[kind] = {}
        response = summary["architecture"][kind] = dict(timing={}, discrimination={})
        for name in FORMULATIONS:
            pred, overhead = fitted[kind].timed(name, holdback)
            predictions[name] = pred
            private[kind][name] = dict(scores=pred.tolist(), cpu_seconds=overhead.tolist())
            families[name] = routed(holdback, kind, pred[:, 0], cutoffs[kind][name], overhead)
            response["timing"][name] = dict(mean_cpu_seconds=float(overhead.mean()),
                                            median_cpu_seconds=float(np.median(overhead)))
            response["discrimination"][name] = discrimination(holdback, name, pred)
            if name == "direct":
                families["direct_cost_control"] = cost_control(train, holdback, kind, pred, overhead,
                                                               direct_controls[kind])
        ev = protocol["evaluation"]
        response["allocation"] = allocation_summary(holdback, predictions, draws, ev["allocation_fractions"])
        response["budget"] = economic_summary(cal, holdback, families, cal_families[kind], draws,
                                              ev["budget_fractions_of_endpoint_span"])
        for name in NEW:
            midpoint = next(m for m in response["allocation"][name] if m["allocation"] == .5)
            for point in response["budget"][name]:
                if (midpoint["direct_familywise_95"][0] > 0 and point["gain_vs_random"] >= .03
                    and point["random_familywise_95"][0] > 0 and point["direct_familywise_95"][0] > 0
                    and point["gain_vs_direct_cost_control"] > 0):
                    summary["gate_passes"].append([kind, name, point["budget_fraction"]])
    # Keep per-query predictions/timing in an ignored directory; aggregates contain no question text.
    atomic_json(args.out / "private_scores.json", private)
    atomic_json(args.out / "analysis.json", summary)
    print("Retrospective gate:", "PASS" if summary["gate_passes"] else "STOP")


if __name__ == "__main__":
    main()
