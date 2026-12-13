import numpy as np
import pytest

from aca.factorized_advantage import (
    Cohort, Predictors, cost_arrays, cost_weights, disagreement_parts, fit_binary, interpolate,
    posterior_rate, quota_cutoff, quota_draws, random_probability, split_queries, threshold_actions,
)


def test_disagreement_factorization_and_rare_harm_prior():
    rescue, harm = disagreement_parts(np.array([0., .4, 1.]), np.array([.7, .75, .1]))
    np.testing.assert_allclose(rescue - harm, [0, .2, -.8])
    np.testing.assert_allclose(rescue + harm, [0, .4, 1.])
    assert posterior_rate(np.zeros(9)) == .05
    assert fit_binary(np.zeros((0, 3)), np.array([])) == .5
    assert fit_binary(np.zeros((9, 3)), np.zeros(9)) == .05


def test_salt_split_independent_of_order_and_disallows_duplicates():
    queries = [{"id": str(i), "question": f"What is question {i}?"} for i in range(8)]
    sets = split_queries(queries, "x", [4, 2, 2])
    assert sets == split_queries(queries[::-1], "x", [4, 2, 2])
    assert [len(a) for a in sets] == [4, 2, 2]
    queries[-1]["question"] = "WHAT IS QUESTION 0!"
    with pytest.raises(ValueError, match="Duplicate"):
        split_queries(queries, "x", [4, 2, 2])


def test_bootstrap_quota_ties_identical_to_single_calculation():
    scores = np.array([[3, 2, 2, 0], [1, 1, 1, 1], [4, 4, 1, 1]])
    for fraction in [.1, .25, .75]:
        actions = quota_draws(scores, fraction)
        np.testing.assert_allclose(actions.mean(axis=1), fraction)
        for row, act in zip(scores, actions):
            np.testing.assert_allclose(act, threshold_actions(row, quota_cutoff(row, fraction)))
    np.testing.assert_allclose(quota_draws(scores, .5)[0], [1, .5, .5, 0])


def test_actual_architecture_cost_and_exact_budget_weights():
    cohort = Cohort([], [], np.array([0, 1]), np.array([1, 0]),
                    np.array([.3, .5]), np.array([1., 2.]))
    actions, overhead = np.array([1, 0]), np.array([.02, .04])
    pre = cost_arrays(cohort, "query_first", actions, overhead)
    cascade = cost_arrays(cohort, "answer_first", actions, overhead)
    np.testing.assert_allclose(pre, [1.02, .54])
    np.testing.assert_allclose(cascade - pre, cohort.small_time * actions)
    cost = np.array([[.4, 1.5, .78, 4.], [.4, 1.5, .93, 4.]])
    target = np.array([.81, .93])
    matched = cost_weights(cost, target)
    np.testing.assert_array_equal(matched[:2], [[2, 2], [1, 2]])
    np.testing.assert_allclose(interpolate(cost, matched), target)
    np.testing.assert_allclose(random_probability(target, .4, 1.5), (target - .4) / 1.1)
    with pytest.raises(ValueError, match="No exact"):
        cost_weights(cost, [.2, .4])


@pytest.mark.parametrize("architecture", ["query_first", "answer_first"])
def test_predictors_fit_and_signed_scores_equal_paired_label_targets(architecture):
    s = np.array([0, 1, 0, 1] * 4)
    t = np.array([1, 0, 0, 1] * 4)
    questions = [f"shared topic number {'one' if i % 2 else 'two'}" for i in range(len(s))]
    hidden = [[i % 3, i % 4, 1] for i in range(len(s))]
    cohort = Cohort(questions, hidden, s, t, s + .25, t + 2.)
    model = Predictors(architecture, cohort)
    for name in ["separate", "harm_prior", "disagreement"]:
        output = model.predict(name, cohort.features(architecture))
        np.testing.assert_allclose(output[:, 0], output[:, 1] - output[:, 2])
        assert np.all((output[:, 1:] >= 0) & (output[:, 1:] <= 1))
    assert np.all(abs(model.predict("direct", cohort.features(architecture))[:, 0]) <= 1)


def test_full_oracle_handles_both_runtime_orderings_and_ties():
    from scipy.optimize import linprog
    from aca.factorized_advantage import full_oracle

    cohort = Cohort([], [], np.array([0, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 0]),
                    np.array([.3, .7, .5, .5, .5]), np.array([1., .4, .5, .2, 1.]))
    weights = np.array([[.2] * 5, [.1, .2, 0., .4, .3]])
    for fraction in [0, .1, .5, 1]:
        low = weights @ np.minimum(cohort.small_time, cohort.strong_time)
        high = weights @ np.maximum(cohort.small_time, cohort.strong_time)
        target = low + fraction * (high - low)
        for w, budget, expected in zip(weights, target, full_oracle(cohort, weights, target)):
            lp = linprog(-w * cohort.delta,
                         A_ub=[w * (cohort.strong_time - cohort.small_time)],
                         b_ub=[budget - w @ cohort.small_time], bounds=[(0, 1)] * len(w))
            assert lp.success
            assert expected == pytest.approx(w @ cohort.small - lp.fun)
