import itertools

import numpy as np
import pytest

from aca.cross_prompt import critical_runtime_differences, prompt_b, verify_protocol
from aca.cross_prompt_analysis import (
    allocated_policies, analyze, interpretation, make_cohort, match_cost, transitions,
)
from aca.models import qa_messages


def cohort(small, strong, small_time=None, strong_time=None):
    n = len(small)
    times = (np.ones(n) if small_time is None else small_time,
             3 * np.ones(n) if strong_time is None else strong_time)
    return make_cohort({role: [{"correct": item, "elapsed_seconds": secs} for item, secs in zip(acc, cost)]
                        for role, acc, cost in zip(("small", "strong"), (small, strong), times)})


def test_changes_only_system_instruction():
    conditions = verify_protocol("results/cross_prompt/protocol.json")["conditions"]
    question = "Which area is called 'X'?\nPreserve text."
    a = qa_messages(question)
    b = prompt_b(qa_messages, question, conditions)
    assert a[0]["role"] == b[0]["role"] == "system"
    assert a[0]["content"] != b[0]["content"]
    assert a[1] == b[1]
    with pytest.raises(ValueError, match="Ordinary QA prompt"):
        prompt_b(lambda _: [], question, conditions)


def test_identical_outcome_reference_and_bootstrap():
    a = cohort([0] * 181 + [1] * 75, [1] * 85 + [0] * 96 + [0] * 10 + [1] * 65)
    got = analyze(a, a, repeats=500)
    assert got["primary"]["estimate"] == pytest.approx((85 / 256) * (1 - 85 / 181))
    np.testing.assert_allclose(got["primary"]["paired_95"], got["identical_outcome_reference"]["paired_95"])
    assert got["relative_to_identical_reference"]["estimate"] == pytest.approx(1.)
    assert got["fixed_allocation"]["rescue_informed"]["strong_fraction"]["estimate"] == pytest.approx(85 / 256)
    assert got["decision"] == "meaningful_persistence"
    assert got["transitions"]["signed_agreement"]["estimate"] == 1.
    assert got["condition_b_oracle"]["fraction_recovered"]["estimate"] == pytest.approx(1.)


def test_error_policy_integrates_uniform_subsets_on_changed_outcomes():
    a = cohort([0, 0, 0, 1, 0], [1, 0, 1, 0, 0])
    b = cohort([1, 0, 1, 1, 0], [0, 1, 1, 0, 1])
    weights = np.array([[.2] * 5, [0, .4, .2, 0, .4]])
    rate, _, prob, raw, controls, _, _ = allocated_policies(a, b, weights)
    exact = [np.mean(b.small + np.isin(np.arange(5), strong) * b.delta)
             for strong in itertools.combinations([0, 1, 2, 4], 2)]
    assert controls["error_informed"][0][0] == pytest.approx(np.mean(exact))
    np.testing.assert_allclose(rate, [.4, .2])
    np.testing.assert_allclose(prob, [.5, .2])
    assert raw[0][0] == pytest.approx(.4)
    t = transitions(a, b, weights)
    assert t["counts"] == [[0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]]
    assert t["rescue_destinations"]["harm"]["estimate"] == .5


def test_cost_matching_and_decision_boundaries():
    p, em = match_cost([.5, 1.5, 0], np.array([.2, .2, .2]), [.3, .3, .3], [1, 1, 0])
    np.testing.assert_allclose(p, [.5, np.nan, 0])
    np.testing.assert_allclose(em, [.35, np.nan, .2])
    assert interpretation(.03, (.001, .10), .03) == "meaningful_persistence"
    assert interpretation(.01, (.001, .029), .03) == "limited_transfer"
    assert interpretation(.10, (0, .20), .03) == "inconclusive"
    assert interpretation(.025, (.01, .04), .03) == "inconclusive"


def test_rejects_relevant_runtime_changes():
    packages = {p: "v1" for p in ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "safetensors")}
    a = {"gpu": "Tesla T4", "cuda": "12.8", "python": "3.13", "packages": packages}
    assert critical_runtime_differences(a, dict(a, python="3.12")) == []
    b = dict(a, cuda="12.6", packages=dict(packages, tokenizers="v2"))
    assert critical_runtime_differences(a, b) == ["cuda", "tokenizers"]
