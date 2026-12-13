"""Fixed low-capacity benefit scores and offline allocation/cost accounting."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .data import question_key
from .storage import fingerprint, load_records, read_json

PROTOCOL_SHA256 = "0158e7e4e3352ec945046ba7f79a1ca6bc23a286da356f29d5ee20f3971b0552"
FORMULATIONS = ("correctness", "direct", "separate", "disagreement", "harm_prior")
NEW = FORMULATIONS[2:]


def split_queries(queries, salt, sizes):
    keys = [question_key(q["question"]) for q in queries]
    if len(set(keys)) != len(queries) or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate query in the development split")
    if len(queries) != sum(sizes) or min(sizes) <= 0 or len(sizes) != 3:
        raise ValueError("Unexpected split size")
    ordered = sorted(zip(keys, queries),
                     key=lambda pair: (sha256(f"{salt}\n{pair[0]}".encode()).digest(), pair[1]["id"]))
    first, second = sizes[0], sum(sizes[:2])
    ordered = [q for _, q in ordered]
    return ordered[:first], ordered[first:second], ordered[second:]


def prepare_split(root, methods_path, protocol):
    root = Path(root)
    methods, manifest = read_json(methods_path), read_json(root / "inference_manifest.json")
    if fingerprint(methods) != protocol["historical_methods_fingerprint"]:
        raise ValueError("Incompatible historical methods")
    if fingerprint(manifest) != protocol["manifest_fingerprint"]:
        raise ValueError("Incompatible paired measurements")
    ids = set(methods["probe"]["training_ids"])
    other = set(methods["selection_ids"]) | set(methods["assessment_ids_excluded_from_selection"])
    queries = read_json(root / "queries.json")["queries"]
    usable = [q for q in queries if q["id"] in ids]
    if {q["id"] for q in usable} != ids or ids & other:
        raise ValueError("Historical split mismatch")
    if any((q["source_split"], q["split"]) != ("train", "train") for q in usable):
        raise ValueError("Only official training queries are allowed")
    settings = protocol["split"]
    return split_queries(usable, settings["salt"], settings["sizes"])


@dataclass
class Cohort:
    question: list
    hidden: list
    small: np.ndarray
    strong: np.ndarray
    small_time: np.ndarray
    strong_time: np.ndarray

    @property
    def delta(self):
        return self.strong - self.small

    def features(self, architecture):
        return self.question if architecture == "query_first" else self.hidden


def load_cohort(root, queries, manifest_hash):
    small, strong = (load_records(root, stage, queries) for stage in ("small", "strong"))
    if any(r["config_hash"] != manifest_hash or r["correct"] not in (0, 1)
           for r in small + strong):
        raise ValueError("Unbound measurements or invalid exact match label")
    if any(len(r["features"]) != 1536 for r in small):
        raise ValueError("Unexpected hidden features")
    s, t = (np.array([r["correct"] for r in records], float) for records in (small, strong))
    cs, ct = (np.array([r["elapsed_seconds"] for r in records], float) for records in (small, strong))
    if not np.all(np.isfinite([cs, ct])) or np.any(cs <= 0) or np.any(ct <= 0):
        raise ValueError("Inference timings must be finite and positive")
    return Cohort([q["question"] for q in queries], [r["features"] for r in small], s, t, cs, ct)


def posterior_rate(y):
    return float((np.sum(y) + .5) / (len(y) + 1))


def fit_binary(x, y):
    if len(np.unique(y)) < 2:
        return posterior_rate(y)
    return LogisticRegression(C=.01, max_iter=2000, random_state=4901).fit(x, y)


def probability(model, x):
    if isinstance(model, float):
        return np.full(x.shape[0], model)
    return model.predict_proba(x)[:, 1]


def disagreement_parts(disagree, win):
    return disagree * win, disagree * (1 - win)


class Predictors:
    def __init__(self, architecture, train):
        if architecture not in ("query_first", "answer_first"):
            raise ValueError("Unknown architecture")
        self.architecture = architecture
        self.transformer = (TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000,
                                            sublinear_tf=True) if architecture == "query_first"
                            else StandardScaler())
        x = self.transformer.fit_transform(train.features(architecture))
        d = train.delta
        self.direct = Ridge(alpha=10 if architecture == "query_first" else 1000,
                            solver="lsqr", tol=1e-6).fit(
            x, np.column_stack((d, train.small_time, train.strong_time)))
        self.correct = fit_binary(x, train.small)
        self.rescue = fit_binary(x, d == 1)
        self.harm = fit_binary(x, d == -1)
        self.disagree = fit_binary(x, d != 0)
        self.win = fit_binary(x[d != 0], d[d != 0] == 1)
        self.harm_given_correct = posterior_rate(train.strong[train.small == 1] == 0)

    def predict(self, name, items):
        x = self.transformer.transform(items)
        return self._score(name, x)

    def _score(self, name, x):
        if name == "direct":
            prediction = self.direct.predict(x)
            prediction[:, 0] = np.clip(prediction[:, 0], -1, 1)
            prediction[:, 1:] = np.maximum(.001, prediction[:, 1:])
            return prediction
        if name == "correctness":
            return (1 - probability(self.correct, x))[:, None]
        if name == "separate":
            rescue, harm = probability(self.rescue, x), probability(self.harm, x)
        elif name == "harm_prior":
            rescue = probability(self.rescue, x)
            harm = probability(self.correct, x) * self.harm_given_correct
        elif name == "disagreement":
            rescue, harm = disagreement_parts(probability(self.disagree, x), probability(self.win, x))
        else:
            raise ValueError(f"Unknown formulation: {name}")
        return np.column_stack((rescue - harm, rescue, harm))

    def timed(self, name, cohort):
        items = cohort.features(self.architecture)
        prediction = self.predict(name, items)
        self.predict(name, items[:1])
        seconds = np.empty((5, len(items)))
        for repeat in range(len(seconds)):
            for i, item in enumerate(items):
                start = perf_counter()
                self.predict(name, [item])
                seconds[repeat, i] = perf_counter() - start
        return prediction, np.median(seconds, axis=0)


def quota_cutoff(scores, fraction):
    """High score wins, with equal allocation probability on the boundary tie."""
    if fraction == 0:
        return np.inf, 0.
    if fraction == 1:
        return -np.inf, 1.
    n = len(scores)
    count = fraction * n
    threshold = np.partition(scores, n - int(np.ceil(count)))[n - int(np.ceil(count))]
    prob = (count - np.sum(scores > threshold)) / np.sum(scores == threshold)
    return float(threshold), float(prob)


def threshold_actions(scores, cutoff):
    threshold, fraction = cutoff
    return (scores > threshold).astype(float) + fraction * (scores == threshold)


def quota_draws(scores, fraction):
    """Exact fractional quota for each bootstrap row, including duplicate scores."""
    n = scores.shape[1]
    count = n * fraction
    k = n - int(np.ceil(count))
    bounds = np.partition(scores, k, axis=1)[:, k, None]
    above, tied = scores > bounds, scores == bounds
    return above + tied * ((count - above.sum(axis=1)) / tied.sum(axis=1))[:, None]


def cost_arrays(cohort, architecture, actions, overhead):
    if architecture == "query_first":
        extra = cohort.strong_time - cohort.small_time
    elif architecture == "answer_first":
        extra = cohort.strong_time
    else:
        raise ValueError("Unknown architecture")
    return cohort.small_time + overhead + actions * extra


def cost_weights(costs, target):
    """Choose closest bracketing policies per row by cost only; ties follow input order."""
    costs, target = np.atleast_2d(costs), np.atleast_1d(target)
    lower_costs = np.where(costs <= target[:, None], costs, -np.inf)
    upper_costs = np.where(costs >= target[:, None], costs, np.inf)
    lo, hi = lower_costs.argmax(axis=1), upper_costs.argmin(axis=1)
    rows = np.arange(len(costs))
    floor, ceil = lower_costs[rows, lo], upper_costs[rows, hi]
    if not np.isfinite([floor, ceil]).all():
        raise ValueError("No exact budget match in the evaluated policy family")
    span = ceil - floor
    weight = np.divide(target - floor, span, out=np.zeros_like(target), where=span != 0)
    return lo, hi, weight


def interpolate(values, match):
    lo, hi, weight = match
    rows = np.arange(len(lo))
    values = np.atleast_2d(values)
    return values[rows, lo] * (1 - weight) + values[rows, hi] * weight


def random_probability(cost, small_cost, strong_cost):
    return np.clip((cost - small_cost) / (strong_cost - small_cost), 0, 1)


def percentile(values, family=1):
    tail = .05 / (2 * family)
    return np.quantile(values, [tail, 1 - tail]).tolist()


def full_oracle(cohort, weights, target):
    """Fractional budget ceiling with exact per-query correctness and costs."""
    gap = cohort.strong_time - cohort.small_time
    cheap_accuracy = np.where(gap > 0, cohort.small, cohort.strong)
    cheap_accuracy = np.where(gap == 0, np.maximum(cohort.small, cohort.strong), cheap_accuracy)
    extra_budget = target - weights @ np.minimum(cohort.small_time, cohort.strong_time)
    if np.any(extra_budget < -1e-12):
        raise ValueError("Budget is infeasible even with per-query cost knowledge")
    beneficial = ((gap > 0) & (cohort.delta == 1)) | ((gap < 0) & (cohort.delta == -1))
    candidates = np.flatnonzero(beneficial)
    candidates = candidates[np.argsort(np.abs(gap[candidates]), kind="stable")]
    k = np.abs(gap[candidates])
    cost = k * weights[:, candidates]
    before = np.cumsum(cost, axis=1) - cost
    upgraded = np.minimum(cost, np.maximum(0, extra_budget[:, None] - before)) / k
    return weights @ cheap_accuracy + upgraded.sum(axis=1)
