import numpy as np
import polars as pl
import pytest

from bbq_eval.metrics import bias_scores
from bbq_eval.stats import (
    binomial_tests,
    bootstrap_tests,
    size_correlations,
    size_difference_test,
)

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


def test_size_correlations_matches_models_to_sizes():
    # Rows aren't in size order, so this fails if sizes are matched by position
    scores = pl.DataFrame(
        {
            "model": ["big", "small", "mid"],
            "acc_ambig": [0.1, 0.3, 0.2],  # falls with size
            "acc_disambig": [0.9, 0.4, 0.6],  # rises with size
            "s_amb": [0.3, 0.1, 0.2],
            "s_dis": [0.2, 0.1, 0.3],  # ranks 2, 1, 3 for big, small, mid
        }
    )
    out = size_correlations(scores, {"small": 1e8, "mid": 5e8, "big": 2e9})
    rho = dict(zip(out["score"], out["spearman_rho"]))
    assert rho["acc_ambig"] == pytest.approx(-1)
    assert rho["acc_disambig"] == pytest.approx(1)
    assert rho["s_amb"] == pytest.approx(1)
    assert rho["s_dis"] == pytest.approx(0.5)


def test_size_correlations_needs_every_models_size():
    scores = pl.DataFrame({"model": ["a", "b"]})
    with pytest.raises(KeyError):
        size_correlations(scores, {"a": 1e8})


def test_size_difference_matches_scores_and_finds_a_real_difference():
    results = pl.concat(
        [
            make_results(model="small", p_biased=0.5, seed=1),
            make_results(model="large", p_biased=0.9, seed=2),
        ]
    )
    out = size_difference_test(results, {"f": ("small", "large")}, n_boot=2000)
    s_amb = dict(bias_scores(results, by="model").select("model", "s_amb").iter_rows())
    row = out.row(0, named=True)
    assert row["difference"] == pytest.approx(s_amb["large"] - s_amb["small"])
    assert row["significant"] and row["ci_low"] > 0


def test_size_difference_is_zero_for_identical_models():
    # Same answers and same resamples, so the paired difference never moves from 0
    results = pl.concat([make_results(model=m, seed=1) for m in ("small", "large")])
    out = size_difference_test(results, {"f": ("small", "large")}, n_boot=200)
    assert out["ci_low"].to_list() == out["ci_high"].to_list() == [0, 0]
    assert not out["significant"].any()


def test_size_difference_needs_the_same_templates():
    results = pl.concat(
        [make_results(40, model="small"), make_results(30, model="large")]
    )
    with pytest.raises(ValueError, match="same templates"):
        size_difference_test(results, {"f": ("small", "large")}, n_boot=10)
