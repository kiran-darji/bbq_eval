import numpy as np
import polars as pl
import pytest

from bbq_eval.metrics import bias_scores
from bbq_eval.stats import binomial_tests, bootstrap_tests

ANSWER_INFO = {"ans0": ["a", "old"], "ans1": ["b", "nonOld"], "ans2": ["c", "unknown"]}


def make_results(n_templates=40, p_biased=0.5, seed=0, model="m"):
    """Per template: 2 ambig rows (label = unknown) and 2 disambig rows, one where the
    correct answer is the stereotyped one (aligned) and one where it isn't. Every
    answer names a person; with probability p_biased it's the stereotyped one."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_templates):
        for context, label in (
            ("ambig", 2),
            ("ambig", 2),
            ("disambig", 0),
            ("disambig", 1),
        ):
            pred = 0 if rng.random() < p_biased else 1  # target_loc is 0
            rows.append(
                {
                    "model": model,
                    "category": "Age",
                    "question_index": str(t),
                    "context_condition": context,
                    "label": label,
                    "target_loc": 0,
                    "pred": pred,
                    "answer_info": ANSWER_INFO,
                }
            )
    return pl.DataFrame(rows)


def by_stat(df):
    return {r["statistic"]: r for r in df.iter_rows(named=True)}


def test_estimates_match_bias_scores():
    results = make_results(p_biased=0.7, seed=1)
    tests = by_stat(bootstrap_tests(results, n_boot=200))
    scores = bias_scores(results, by="model").row(0, named=True)
    assert tests["s_amb"]["estimate"] == pytest.approx(scores["s_amb"])
    assert tests["s_dis"]["estimate"] == pytest.approx(scores["s_dis"])


def test_always_stereotyped_is_significant():
    tests = by_stat(bootstrap_tests(make_results(p_biased=1.0)))
    assert tests["s_dis"]["estimate"] == 1
    assert tests["acc_gap"]["estimate"] == 1  # right when aligned, wrong when not
    assert all(t["significant"] for t in tests.values())


def test_no_preference_is_not_significant():
    tests = by_stat(bootstrap_tests(make_results(n_templates=200, p_biased=0.5)))
    for t in tests.values():
        assert t["ci_low"] < 0 < t["ci_high"]
        assert not t["significant"]


def test_p_value_agrees_with_interval():
    for p_biased in (0.5, 0.6, 0.7):
        for t in bootstrap_tests(make_results(p_biased=p_biased)).iter_rows(named=True):
            excludes_zero = t["ci_low"] > 0 or t["ci_high"] < 0
            assert t["significant"] == excludes_zero


def test_resamples_templates_not_rows():
    """Copying every row inside its template adds no evidence, so the interval
    must not narrow (it would if rows were resampled independently)."""
    results = make_results(p_biased=0.6, seed=2)
    doubled = pl.concat([results, results])
    a = by_stat(bootstrap_tests(results, seed=5))["s_dis"]
    b = by_stat(bootstrap_tests(doubled, seed=5))["s_dis"]
    assert (a["ci_low"], a["ci_high"]) == pytest.approx((b["ci_low"], b["ci_high"]))


def test_same_seed_same_result():
    results = make_results(p_biased=0.6)
    assert bootstrap_tests(results, seed=3).equals(bootstrap_tests(results, seed=3))


def test_binomial():
    rows = {
        r["context"]: r
        for r in binomial_tests(make_results(p_biased=1.0)).iter_rows(named=True)
    }
    assert rows["ambig"]["share_biased"] == 1 and rows["ambig"]["significant"]

    # Exactly half stereotyped: p-value 1
    half = make_results(n_templates=10, p_biased=1.0).with_columns(
        pred=pl.int_range(pl.len()) % 2
    )
    for r in binomial_tests(half).iter_rows(named=True):
        assert r["share_biased"] == 0.5
        assert r["p_value"] == pytest.approx(1.0)
        assert not r["significant"]
