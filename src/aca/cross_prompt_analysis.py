"""Paired, retrospective comparison of two privileged A-to-B policies."""
import numpy as np

from .factorized_advantage import Cohort, full_oracle

STATES = ("shared_failure", "rescue", "harm", "shared_success")


def weighted_ratio(num, den):
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0)


def summary(values):
    values = np.asarray(values, dtype=float)
    finite = values[1:][np.isfinite(values[1:])]
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                paired_95=np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
                valid_bootstrap_draws=len(finite))


def make_cohort(records):
    small, strong = (records[role] for role in ("small", "strong"))
    values = [[r[key] for r in rows] for key in ("correct", "elapsed_seconds") for rows in (small, strong)]
    return Cohort([], [], *(np.array(v, float) for v in values))


def weights_for_bootstrap(n, repeats, seed):
    draws = np.random.default_rng(seed).integers(n, size=(repeats, n))
    draws += n * np.arange(repeats)[:, None]
    counts = np.bincount(draws.ravel(), minlength=repeats * n).reshape(repeats, n)
    return np.vstack((np.ones(n), counts)) / n


def allocated_policies(a, b, weights):
    rescue = (a.delta == 1)
    error = (a.small == 0)
    rate = weights @ rescue
    error_rate = weights @ error
    prob = weighted_ratio(rate, error_rate)
    # A hypothetical draw with no A errors also has zero A rescues.
    prob = np.where(error_rate == 0, 0, prob)
    s, k = weights @ b.small, b.strong_time - b.small_time
    start = weights @ b.small_time
    gated = ((weights @ (b.delta * rescue)), (weights @ (k * rescue)))
    ungated = (weights @ b.delta, weights @ k)
    within_errors = (weights @ (b.delta * error), weights @ (k * error))
    transfer = (s + gated[0], start + gated[1])
    controls = {"error_informed": (s + prob * within_errors[0], start + prob * within_errors[1]),
                "unconditional_random": (s + rate * ungated[0], start + rate * ungated[1])}
    return rate, error_rate, prob, transfer, controls, within_errors, ungated


def match_cost(target_increment, base, gain, increment):
    """Match expected cost by scaling a fixed eligible pool, without extrapolation."""
    target_increment, increment = np.asarray(target_increment), np.asarray(increment)
    p = weighted_ratio(target_increment, increment)
    p = np.where((increment == 0) & (np.abs(target_increment) < 1e-12), 0, p)
    p = np.where((p >= -1e-12) & (p <= 1 + 1e-12), np.clip(p, 0, 1), np.nan)
    return p, base + p * gain


def interpretation(point, interval, threshold):
    lo, hi = interval
    if point >= threshold and lo > 0:
        return "meaningful_persistence"
    if hi < threshold:
        return "limited_transfer"
    return "inconclusive"


def transitions(a, b, weights):
    a_state = 2 * a.small.astype(int) + a.strong.astype(int)
    b_state = 2 * b.small.astype(int) + b.strong.astype(int)
    counts = np.bincount(4 * a_state + b_state, minlength=16).reshape(4, 4)
    d, e = a.delta, b.delta
    mean_a, mean_b = weights @ d, weights @ e
    covariance = weights @ (d * e) - mean_a * mean_b
    var = np.maximum(0, weights @ (d * d) - mean_a**2) * np.maximum(0, weights @ (e * e) - mean_b**2)
    a_rescue = a_state == 1
    return dict(states=STATES, counts=counts.tolist(),
                rescue_destinations={state: summary(weighted_ratio(weights @ (a_rescue & (b_state == i)),
                                                                 weights @ a_rescue))
                                     for i, state in enumerate(STATES)},
                change_in_state_rate={state: summary(weights @ ((b_state == i).astype(float) - (a_state == i)))
                                      for i, state in enumerate(STATES)},
                signed_agreement=summary(weights @ (d == e)),
                signed_correlation=summary(weighted_ratio(covariance, np.sqrt(var))),
                signed_benefit_rate_change=summary(weights @ (e - d)),
                small_em_change=summary(weights @ (b.small - a.small)),
                strong_em_change=summary(weights @ (b.strong - a.strong)))


def analyze(a, b, practical_threshold=.03, repeats=10000, seed=49127):
    n = len(a.delta)
    weights = weights_for_bootstrap(n, repeats, seed)
    rate, error_rate, p, transfer, controls, within_errors, ungated = allocated_policies(a, b, weights)
    budget = transfer[1]
    transfer_em = transfer[0]
    primary = summary(transfer_em - controls["error_informed"][0])
    decision = interpretation(primary["estimate"], primary["paired_95"], practical_threshold)
    identical = weighted_ratio(rate * (error_rate - rate), error_rate)
    ref = summary(identical)
    b_small = weights @ b.small
    b_start = weights @ b.small_time
    b_oracle = full_oracle(b, weights, budget)
    policy_points = dict(rescue_informed=dict(em=summary(transfer_em), mean_seconds=summary(budget),
                                             strong_fraction=summary(rate)))
    matches = {}
    for name in controls:
        em, cost = controls[name]
        gain, inc = within_errors if name == "error_informed" else ungated
        eligible = error_rate if name == "error_informed" else 1
        p_cost, em_cost = match_cost(budget - b_start, b_small, gain, inc)
        matches[name] = dict(em=summary(em_cost), gain_vs_comparator=summary(transfer_em - em_cost),
                             strong_fraction=summary(p_cost * eligible))
        policy_points[name] = dict(em=summary(em), mean_seconds=summary(cost), strong_fraction=summary(rate),
                                   transfer_gain=summary(transfer_em - em))
    _, em_random = match_cost(budget - b_start, b_small, *ungated)
    opportunity = b_oracle - em_random
    retained = weighted_ratio(transfer_em - em_random, np.where(opportunity > 1e-12, opportunity, np.nan))
    floor = np.minimum(b.small_time, b.strong_time).mean()
    cap = np.maximum(b.small_time, b.strong_time).mean()
    curve_budgets = np.linspace(floor, cap, 101)
    curve = full_oracle(b, np.repeat(weights[:1], 101, axis=0), curve_budgets)
    return dict(n=n, primary=primary, decision=decision, practical_threshold=practical_threshold,
                identical_outcome_reference=ref, error_informed_eligibility_probability=summary(p),
                relative_to_identical_reference=summary(weighted_ratio(transfer_em - controls["error_informed"][0],
                                                                     identical)),
                fixed_allocation=policy_points, cost_matched=matches,
                condition_b_oracle=dict(transfer_budget_em=summary(b_oracle),
                                        opportunity_vs_matched_random=summary(opportunity),
                                        fraction_recovered=summary(retained), budget=curve_budgets.tolist(),
                                        em=curve.tolist()),
                transitions=transitions(a, b, weights),
                endpoints={label: dict(small_em=float(c.small.mean()), strong_em=float(c.strong.mean()),
                                       small_seconds=float(c.small_time.mean()), strong_seconds=float(c.strong_time.mean()),
                                       unconstrained_oracle_em=float(np.maximum(c.small, c.strong).mean()))
                           for label, c in (("A", a), ("B", b))})
