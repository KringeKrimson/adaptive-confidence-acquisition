"""Reproduce the development-only ACA information and routing diagnostics."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import norm

from aca.information_headroom import acquisition_frontier, decomposition, restricted_frontier
from aca.pregeneration import load_development, oracle, random_match
from aca.confirmatory import portable_probe
from aca.metrics import exact_match
from aca.routing import Policy, replay
from aca.storage import atomic_json, fingerprint, load_records, read_json


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "random": "Random preselection", "small": "Small correctness",
    "strong": "Strong correctness", "disagreement": "Disagreement",
    "rescue": "Rescue", "full": "Full labels and costs",
}
COLORS = dict(zip(LABELS, ["#394659", "#228a78", "#8057a1", "#bb7030", "#527ac2", "#ac3b43"]))
SEED = 4908
REPEATS = 10000


def audit(cache, methods_path, decisions_path, timing_csv):
    manifest_path = cache / "queries.json"
    manifest = read_json(manifest_path)["queries"]
    if any(row["split"] not in {"train", "validation"} for row in manifest):
        raise ValueError("This audit only accepts the original development cache")
    cal, assess, methods = load_development(cache, methods_path)
    if set(cal["ids"]) & set(assess["ids"]):
        raise ValueError("Overlapping development partitions")
    queries = {row["id"]: row for row in manifest}
    config = fingerprint(methods["inference_manifest"])
    archived = read_json(decisions_path) if decisions_path else None
    expected = read_json(ROOT/"results/pregeneration_audit.json")
    summary = {}
    probe_model = portable_probe(methods["probe"])
    for data in (cal, assess):
        split = str(data["partition"][0])
        selected = [queries[i] for i in data["ids"]]
        for stage in ("small", "strong"):
            records = load_records(cache, stage, selected)
            for idx, record in enumerate(records):
                if (record["id"] != selected[idx]["id"] or record["split"] != "validation"
                        or record["config_hash"] != config
                        or record["correct"] != data[f"{stage}_correct"][idx]
                        or exact_match(record["prediction"], selected[idx]["aliases"]) != record["correct"]
                        or record["elapsed_seconds"] != data[f"{stage}_seconds"][idx]):
                    raise ValueError("Development labels or timings disagree with component records")
            if stage == "small":
                features = np.asarray([record["features"] for record in records])
                assert features.shape == (128, 1536) and np.isfinite(features).all()
                np.testing.assert_allclose(probe_model.predict_proba(features)[:,1], data["cheap"],
                                           atol=1e-12, rtol=0)
        for key in ("cheap", "ic"):
            assert np.isfinite(data[key]).all() and np.all((0 <= data[key]) & (data[key] <= 1))
        mean = {}
        for key in ("small_seconds", "strong_seconds", "ic_seconds", "probe_seconds"):
            x = data[key]
            assert np.isfinite(x).all() and np.all(x > 0)
            mean[key] = float(x.mean())
            np.testing.assert_allclose(mean[key], expected["components"][split][key], atol=1e-12, rtol=0)
        if split == "assessment":
            for index, config_point in enumerate(methods["selected"]):
                for kind in ("adaptive", "cheap-only", "always-ic"):
                    row = replay(Policy(**config_point[kind]), data)
                    if kind == "always-ic":
                        continue
                    key = "original-adaptive" if kind == "adaptive" else "original-cheap"
                    point = expected["families"][key]["points"][index]
                    observed = point["assessment"]
                    assert point["penalty"] == config_point["penalty"] and point["policy"] == config_point[kind]
                    np.testing.assert_allclose(
                        [row[x].mean() for x in ("correct", "seconds", "strong", "acquire")],
                        [observed[x] for x in ("accuracy", "mean_seconds", "strong_rate", "ic_rate")],
                        atol=1e-12, rtol=0)
                    if archived is not None:
                        assert archived[key][index]["penalty"] == config_point["penalty"]
                        for k in row:
                            np.testing.assert_array_equal(row[k], archived[key][index][k])
        ys, yt = data["small_correct"], data["strong_correct"]
        counts = {name: int(((ys == s) & (yt == t)).sum()) for name, s, t in
                  [("rescue", 0, 1), ("harm", 1, 0), ("shared_success", 1, 1), ("shared_failure", 0, 0)]}
        summary[split] = dict(n=len(selected), counts=counts, component_means_seconds=mean,
                              min_increment=float(np.min(data["strong_seconds"]-data["small_seconds"])))

    timing = None
    if timing_csv is not None:
        with timing_csv.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len({row["query_id"] for row in rows}) == 256
        by_id = {r["query_id"]: r for r in rows}
        for data in (cal, assess):
            for idx, qid in enumerate(data["ids"]):
                row = by_id[qid]
                assert row["split"] == data["partition"][idx]
                assert float(row["confidence"]) == data["cheap"][idx]
                for k in ("small_correct", "strong_correct"):
                    assert row[k] in {"True", "False"} and (row[k] == "True") == data[k][idx]
        timing = {
            "rows": len(rows), "aligned_ids_scores_labels": True,
            "assessment_strong_seconds": float(np.mean([float(r["strong_seconds"]) for r in rows
                                                        if r["split"] == "assessment"])),
            "used_in_frontiers": False, "sha256": hashlib.sha256(timing_csv.read_bytes()).hexdigest(),
        }
    return cal, assess, methods, dict(
        counts=summary, training_manifest_entries=sum(row["split"] == "train" for row in manifest),
        methods_hash=fingerprint(methods), development_rows_hash=fingerprint(read_json(cache/"viability_rows.json")),
        ic_matrix_shape=[6, 29], reference_alias_labels_verified=True, portable_probe_scores_verified=True,
        saved_decision_arrays_verified=archived is not None, separate_timing_export=timing)


def curves(d, constant=False):
    ys, yt, small, strong = (d[k] for k in ("small_correct", "strong_correct", "small_seconds", "strong_seconds"))
    if constant:
        small, strong = np.full(len(ys), small.mean()), np.full(len(ys), strong.mean())
    signals = {
        "random": np.zeros(len(ys)), "small": ys, "strong": yt,
        "disagreement": ys != yt, "rescue": (ys == 0) & (yt == 1), "full": np.arange(len(ys)),
    }
    return {name: restricted_frontier(ys, yt, small, strong, signal) for name, signal in signals.items()}


def oracle_diagnostics(d, budget):
    calcs = {}
    for constant in (True, False):
        fronts = curves(d, constant)
        lo = fronts["random"].cost[0]
        hi = fronts["random"].cost[-1]
        points = [("archived_adaptive_0.4", budget), *((str(p), lo+p*(hi-lo)) for p in (.25, .5, .75, 1))]
        comparisons = {}
        for name, cap in points:
            values = {k: float(front.at(cap)) for k, front in fronts.items()}
            base = values["random"]
            gap = values["full"]-base
            comparisons[name] = dict(budget=float(cap), accuracy=values,
                share_of_full_gain={k: float((v-base)/gap) for k,v in values.items()} if gap > 0 else None,
                tolerable_fee_for_tie_seconds={k: finite(cap-front.cost_for(base)) for k,front in fronts.items()},
                tolerable_fee_for_plus3pp_seconds={k: finite(cap-front.cost_for(base+.03)) for k,front in fronts.items()})
        calcs["constant" if constant else "conditional"] = dict(
            curves={k: dict(cost=v.cost.tolist(), accuracy=v.accuracy.tolist()) for k,v in fronts.items()},
            budget_comparisons=comparisons)
    actual = calcs["conditional"]["curves"]["full"]
    archived = oracle(d)
    np.testing.assert_allclose(actual["cost"], archived["mean_seconds"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual["accuracy"], archived["accuracy"], atol=1e-12, rtol=0)
    calcs["hard_cap_at_reference"] = float(np.asarray(actual["accuracy"])[np.searchsorted(actual["cost"], budget, side="right")-1])
    return calcs


def finite(x):
    return float(x) if np.isfinite(x) else None


def wilson(success, total):
    if not total:
        return None
    z = norm.ppf(.975)
    p = success/total
    center = (p+z*z/(2*total))/(1+z*z/total)
    radius = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [max(0., center-radius), min(1., center+radius)]


def confidence_diagnostic(cal, assess):
    cuts = np.quantile(cal["cheap"], [.2, .4, .6, .8])
    assert np.all(np.diff(cuts) > 0)
    report = dict(cutpoints=cuts.tolist())
    for split, d in (("calibration", cal), ("assessment", assess)):
        ys, yt = d["small_correct"], d["strong_correct"]
        bins = np.searchsorted(cuts, d["cheap"], side="right")
        delta = yt-ys
        rng = np.random.default_rng(SEED)
        fall = []
        for k in range(5):
            member = bins == k
            n = int(member.sum())
            a,b = ys[member],yt[member]
            gain = delta[member]
            def rate(mask, condition=None):
                width = n if condition is None else int(condition.sum())
                count = int(mask.sum())
                return dict(count=count, denominator=width, value=count/width if width else None,
                            pointwise_95=wilson(count,width))
            samples = rng.choice(gain, (REPEATS, n)).mean(axis=1) if n else None
            fall.append(dict(n=n, score_mean=float(d["cheap"][member].mean()) if n else None,
                small_correctness=rate(a == 1), strong_correctness=rate(b == 1),
                rescue=rate((a == 0)&(b == 1)), harm=rate((a == 1)&(b == 0)),
                shared_failure=rate((a == 0)&(b == 0)),
                strong_correct_given_small_wrong=rate((a == 0)&(b == 1), a == 0),
                strong_wrong_given_small_right=rate((a == 1)&(b == 0), a == 1),
                gain=dict(value=float(gain.mean()) if n else None,
                          pointwise_95=np.quantile(samples,[.025,.975]).tolist() if n else None)))
        # Two predeclared contrasts: pooled central three bins against each tail.
        contrast = {}
        for name,target in (("lowest", 0), ("highest", 4)):
            mid = delta[(0 < bins)&(bins < 4)]
            tail = delta[bins == target]
            draws = rng.choice(mid,(REPEATS,len(mid))).mean(axis=1)-rng.choice(tail,(REPEATS,len(tail))).mean(axis=1)
            contrast[name] = dict(value=float(mid.mean()-tail.mean()),
                                  bonferroni_95=np.quantile(draws,[.0125,.9875]).tolist())
        report[split] = dict(bins=fall, middle_minus_tail=contrast)
    return report


def routing_diagnostics(d, methods):
    ys, yt, small, strong, probe, ic = (d[k] for k in (
        "small_correct", "strong_correct", "small_seconds", "strong_seconds", "probe_seconds", "ic_seconds"))
    records = []
    indices = np.random.default_rng(SEED).integers(0,len(ys),(REPEATS,len(ys)))
    small_draws, strong_draws = small[indices].mean(axis=1), strong[indices].mean(axis=1)
    random = restricted_frontier(ys,yt,small,strong,np.zeros(len(ys)))

    def uncertainty(policy):
        boot_cost = policy["seconds"][indices].mean(axis=1)
        feasible = (small_draws <= boot_cost) & (boot_cost <= strong_draws)
        delta = random_match(policy,d,indices)
        return dict(pointwise_95=np.quantile(delta,[.025,.975]).tolist(),
                    exact_match_draws=int(feasible.sum()), total_draws=REPEATS,
                    comparator="rematched random, clipped to endpoint outside feasible range")

    for row in methods["selected"]:
        for kind in ("cheap-only", "always-ic", "adaptive"):
            p = Policy(**row[kind])
            frozen = replay(p, d)
            a,b = frozen["strong"], frozen["acquire"]
            charge = np.zeros_like(probe) if kind == "always-ic" else probe
            decomp = decomposition(ys, yt, small, strong, a, a*small, charge, b*ic)
            matched = random_match(frozen, d)
            np.testing.assert_allclose([decomp["cost"], decomp["accuracy"], decomp["gain_vs_clipped"]],
                [frozen["seconds"].mean(), frozen["correct"].mean(), matched["gain"]], atol=1e-12, rtol=0)
            if decomp["exact_match"]:
                np.testing.assert_allclose(decomp["exact_gain"], matched["gain"], atol=1e-12, rtol=0)
            entry = dict(kind=kind, penalty=row["penalty"], policy=row[kind], decomposition=decomp,
                         acquire_rate=float(b.mean()), random_gain_uncertainty=uncertainty(frozen))
            if kind != "cheap-only":
                free = dict(frozen, seconds=frozen["seconds"]-b*ic)
                entry["free_ic"] = dict(cost=float(free["seconds"].mean()), accuracy=float(free["correct"].mean()),
                                        random_comparison=random_match(free,d),
                                        random_gain_uncertainty=uncertainty(free))
            if kind == "adaptive":
                base = replay(Policy("cheap-only", cheap_threshold=p.cheap_threshold),d)
                choose_ic = d["ic"] < p.ic_threshold
                alt_correct = np.where(choose_ic,yt,ys)
                alt_cost = small+probe+ic+choose_ic*strong
                benefit = alt_correct-base["correct"]
                changed = choose_ic != base["strong"]
                def counts(mask):
                    return dict(eligible=int(mask.sum()), changed=int((mask&changed).sum()),
                                improved=int((mask&(benefit > 0)).sum()),
                                harmed=int((mask&(benefit < 0)).sum()),
                                neutral_cost_saving=int((mask&changed&(benefit == 0)&(alt_cost < base["seconds"])).sum()))
                gates = {}
                for gate, eligible in (("within_window", b.astype(bool)), ("any_query", np.ones(len(b), bool))):
                    bound = acquisition_frontier(base["correct"],base["seconds"],alt_correct,alt_cost,eligible)
                    cap = float(frozen["seconds"].mean())
                    gates[gate] = dict(
                        opportunities=counts(eligible), minimum_feasible_cost=float(bound.cost[0]),
                        max_accuracy_at_frozen_cost=finite(bound.at(cap)),
                        gain_vs_random_at_frozen_cap=finite(bound.at(cap)-random.at(cap))
                            if cap <= random.cost[-1] else None,
                        unconstrained_accuracy=float(bound.accuracy[-1]), cost_at_max_accuracy=float(bound.cost[-1]),
                        gain_vs_random_at_saturation=finite(bound.accuracy[-1]-random.at(bound.cost[-1]))
                            if bound.cost[-1] <= random.cost[-1] else None,
                        frontier=dict(cost=bound.cost.tolist(),accuracy=bound.accuracy.tolist()))
                entry["perfect_acquisition"] = dict(cheap_same_threshold_accuracy=float(base["correct"].mean()),
                    cheap_same_threshold_cost=float(base["seconds"].mean()), gates=gates)
            records.append(entry)
    return records


def plot_results(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "legend.fontsize": 9})
    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(out/f"{name}.{suffix}", dpi=190)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, mode, title in zip(axes, ("constant","conditional"),
                               ("Constant costs set to cohort means", "Measured conditional costs")):
        report = result["frontiers"]["assessment"][mode]
        start, stop = report["curves"]["random"]["cost"]
        end = stop*1.04
        point = report["budget_comparisons"]["archived_adaptive_0.4"]
        for k, label in LABELS.items():
            curve = report["curves"][k]
            x, y = curve["cost"], curve["accuracy"]
            linestyle = "--" if k in {"random","full"} else "-"
            ax.plot([*x,end], 100*np.r_[y,y[-1]], color=COLORS[k], label=label, lw=2, ls=linestyle)
        ax.axvline(point["budget"], color="#909090", ls=":", lw=1.2)
        ax.set(title=title, xlabel="Budget cap (warm seconds/query)", xlim=(start-.02, end), ylim=(35,63))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Exact match (%)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Development assessment · Free retrospective information (128 queries)")
    save(fig,"information_frontiers")

    conf = result["confidence"]
    fig, axes = plt.subplots(2, 2, figsize=(11,7), layout="constrained", sharex=True)
    panels = [
        ("Paired outcomes", [("rescue", "Rescue", "#228a78"), ("harm", "Harm", "#ac3b43"),
                              ("shared_failure", "Shared failure", "#394659")]),
        ("Strong-model correctness", [("strong_correctness","All queries","#527ac2"),
                                       ("strong_correct_given_small_wrong","Among small errors","#228a78")]),
        ("Net escalation benefit", [("gain", "Rescue − harm", "#8057a1")]),
        ("Conditional risk of harm", [("strong_wrong_given_small_right","Among correct small answers","#ac3b43")]),
    ]
    for ax,(title,series) in zip(axes.flat,panels):
        for i,(key,label,color) in enumerate(series):
            rows = conf["assessment"]["bins"]
            values = np.array([r[key]["value"] if r[key]["value"] is not None else np.nan for r in rows])
            intervals = np.array([r[key]["pointwise_95"] or [np.nan,np.nan] for r in rows])
            ax.errorbar(np.arange(5)+(i-(len(series)-1)/2)*.10,100*values,
                        yerr=100*np.maximum(0,np.stack([values-intervals[:,0],intervals[:,1]-values])),
                        marker="o",color=color,lw=1.5,capsize=3,label=label)
            ax.plot(np.arange(5), 100*np.array([r[key]["value"] if r[key]["value"] is not None else np.nan
                                              for r in conf["calibration"]["bins"]]),
                    color=color, linestyle=":", alpha=.67, lw=1)
        if title == "Net escalation benefit":
            ax.axhline(0,color="gray",lw=.8)
        else:
            ax.set_ylim(-3,103)
        ax.set(title=title,ylabel="Percentage points" if title.startswith("Net") else "Rate (%)")
        ax.grid(axis="y",alpha=.22)
        ax.legend(loc="best",frameon=False)
    ticks = [f"Q{i+1}\n(n={r['n']})" for i,r in enumerate(conf["assessment"]["bins"])]
    for ax in axes[-1]:
        ax.set(xticks=range(5),xticklabels=ticks,xlabel="Cheap-confidence band (calibration cutpoints)")
    fig.suptitle("Solid: assessment with pointwise 95% intervals · Dotted: calibration")
    save(fig,"confidence_benefit")

    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    rows = result["frozen_routes"]["assessment"]
    anchor = next(row for row in rows if row["kind"] == "adaptive" and row["penalty"] == .4)
    terms = anchor["decomposition"]["terms"]
    labels = ["Targeting", "Selected-query cost", "Duplicate small QA", "Cheap probe", "IC acquisition"]
    vals = 100*np.array(list(terms.values()))
    ax.barh(np.arange(len(vals)),vals,color=np.where(vals>0,"#228a78","#ac3b43"))
    ax.axvline(0,color="#394659",lw=.9)
    ax.set(yticks=np.arange(len(vals)),yticklabels=labels,xlabel="Contribution to matched-cost gain (pp)",
           title=f"Frozen adaptive λ=0.4 · Assessment gain {vals.sum():+.2f} pp")
    ax.invert_yaxis()
    ax.margins(x=.18)
    for idx,val in enumerate(vals):
        ax.annotate(f"{val:+.3f}", (val,idx), xytext=(5 if val>=0 else -5,0),
                    textcoords="offset points",va="center",ha="left" if val>=0 else "right",fontsize=9)
    save(fig,"routing_decomposition")


def analyze(cache, methods, out, decisions=None, timing_csv=None):
    cal, assess, frozen, availability = audit(cache, methods, decisions, timing_csv)
    result = dict(scope="Retrospective development analysis. Original 128 calibration and 128 assessment questions.",
                  audit=availability, confidence=confidence_diagnostic(cal,assess),
                  bootstrap=dict(seed=SEED, replicates=REPEATS, confidence_bin_rate_intervals="pointwise Wilson",
                                 net_benefit_intervals="pointwise within-band paired percentile",
                                 middle_tail_intervals="paired outcomes within each group, Bonferroni over two assessment contrasts"),
                  frontiers={}, frozen_routes={})
    for split,data in (("calibration",cal),("assessment",assess)):
        rows = routing_diagnostics(data, frozen)
        reference = next(row for row in rows if row["kind"]=="adaptive" and row["penalty"]==.4)
        result["frontiers"][split] = oracle_diagnostics(data,reference["decomposition"]["cost"])
        result["frozen_routes"][split] = rows
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"analysis.json",result)
    plot_results(result,out)
    print(f"Saved development-only aggregate diagnostics to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cache", type=Path, required=True)
    parser.add_argument("--methods", type=Path, default=ROOT/"results/qwen15_methods.json")
    parser.add_argument("--saved-decisions", type=Path)
    parser.add_argument("--separate-timing-csv", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/information-headroom")
    args = parser.parse_args()
    analyze(args.development_cache, args.methods, args.out, args.saved_decisions, args.separate_timing_csv)
