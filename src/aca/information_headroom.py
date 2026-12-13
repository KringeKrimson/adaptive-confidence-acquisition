"""Offline bounds and accounting for two-model routing with paired observations."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frontier:
    """Concave budget-cap curve with randomized allocations between knots."""

    cost: np.ndarray
    accuracy: np.ndarray

    def at(self, budgets):
        return np.interp(budgets, self.cost, self.accuracy, left=np.nan)

    def cost_for(self, accuracy):
        return np.interp(accuracy, self.accuracy, self.cost, right=np.nan)


def fractional_frontier(base_cost, base_accuracy, cost, gain):
    """Optimize masses of independent beneficial switches at positive incremental cost."""
    cost, gain = np.asarray(cost, float), np.asarray(gain, float)
    if cost.shape != gain.shape or not np.isfinite(cost).all() or not np.isfinite(gain).all() or np.any(cost <= 0):
        raise ValueError("Aligned finite gains and positive incremental costs required")
    positive = np.flatnonzero(gain > 0)
    ordered = positive[np.argsort(-gain[positive] / cost[positive], kind="stable")]
    return Frontier(base_cost + np.r_[0, np.cumsum(cost[ordered])],
                    base_accuracy + np.r_[0, np.cumsum(gain[ordered])])


def restricted_frontier(ys, yt, small, strong, signal):
    """Permit one escalation probability per observed information cell."""
    ys, yt, small, strong = (np.asarray(x, dtype=float) for x in (ys, yt, small, strong))
    signal = np.asarray(signal)
    if ys.ndim != 1 or not (ys.shape == yt.shape == small.shape == strong.shape == signal.shape) or not len(ys):
        raise ValueError("Aligned nonempty cohort required")
    if np.any(strong <= small):
        raise ValueError("These oracle calculations assume strictly positive switch costs")
    _, cells = np.unique(signal, return_inverse=True)
    cost = np.bincount(cells, weights=strong-small) / len(ys)
    gain = np.bincount(cells, weights=yt-ys) / len(ys)
    return fractional_frontier(small.mean(), ys.mean(), cost, gain)


def decomposition(ys, yt, small, strong, escalate, duplicate, probe, ic):
    """Exact expected-cost contrast against random direct model preselection.

    Each input is aligned by query. Overheads are already charged per query,
    e.g. duplicate=a*S and ic=b*I for the original answer-first adaptive rule.
    """
    ys, yt, small, strong, a, duplicate, probe, ic = map(
        lambda x: np.asarray(x, dtype=float), (ys, yt, small, strong, escalate, duplicate, probe, ic))
    if not ys.ndim == 1 or not len(ys) or any(
        x.shape != ys.shape or not np.isfinite(x).all()
        for x in (ys, yt, small, strong, a, duplicate, probe, ic)
    ):
        raise ValueError("Aligned finite per-query values required")
    if np.any((a < 0) | (a > 1)) or any(np.any(x < 0) for x in (duplicate, probe, ic)):
        raise ValueError("Invalid escalation probability or overhead")
    benefit, increment = yt-ys, strong-small
    gap = increment.mean()
    if gap <= 0:
        raise ValueError("Random model endpoints must have increasing mean cost")
    rate = a.mean()
    slope = benefit.mean()/gap
    selected_cost = np.mean((a-rate)*increment)
    cost = small.mean() + np.mean(a*increment+duplicate+probe+ic)
    probability = (cost-small.mean())/gap
    match = -1e-12 <= probability <= 1+1e-12
    accuracy = np.mean(ys+a*benefit)
    terms = dict(targeting=float(np.mean((a-rate)*benefit)),
                 selected_query_cost=float(-slope*selected_cost),
                 duplicated_inference=float(-slope*duplicate.mean()),
                 probe_overhead=float(-slope*probe.mean()),
                 ic_overhead=float(-slope*ic.mean()))
    gap_vs_clipped = float(accuracy-ys.mean()-np.clip(probability, 0, 1)*benefit.mean())
    return dict(cost=float(cost), accuracy=float(accuracy), strong_rate=float(rate),
                random_probability_unclipped=float(probability), exact_match=bool(match),
                terms=terms, exact_gain=float(sum(terms.values())) if match else None,
                gain_vs_clipped=gap_vs_clipped,
                cost_terms=dict(selected_query=float(selected_cost), duplicated=float(duplicate.mean()),
                                probe=float(probe.mean()), ic=float(ic.mean())))


def acquisition_frontier(cheap_accuracy, cheap_cost, ic_accuracy, ic_cost, eligible):
    """Clairvoyance over a fixed cheap/IC action pair, constrained against harming individual EM.

    Take feasible non-worsening IC alternatives that are cheaper or free first.
    The remaining useful switches have positive cost and gain. This permits
    fractional allocation of the last switch and uses hindsight outcomes/costs.
    """
    cheap_accuracy, cheap_cost, ic_accuracy, ic_cost = (
        np.asarray(x, dtype=float) for x in (cheap_accuracy, cheap_cost, ic_accuracy, ic_cost))
    eligible = np.asarray(eligible, dtype=bool)
    if cheap_accuracy.ndim != 1 or not len(cheap_accuracy) or any(
        x.shape != cheap_accuracy.shape for x in (cheap_cost, ic_accuracy, ic_cost, eligible)
    ):
        raise ValueError("Aligned nonempty action pairs required")
    dc = ic_cost-cheap_cost
    dy = ic_accuracy-cheap_accuracy
    take = eligible & (dy >= 0) & (dc <= 0)
    optional = eligible & (dy > 0) & (dc > 0)
    n = len(dy)
    return fractional_frontier(np.mean(np.where(take, ic_cost, cheap_cost)),
                               np.mean(np.where(take, ic_accuracy, cheap_accuracy)),
                               dc[optional]/n, dy[optional]/n)
