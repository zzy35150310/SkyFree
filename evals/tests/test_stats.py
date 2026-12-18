from __future__ import annotations

import pytest

from evals.runner.stats import (
    bootstrap_ci,
    bootstrap_p50_p90,
    mcnemar,
    paired_mcnemar_from_results,
    percentile,
    wilson_ci,
)


def test_wilson_ci() -> None:
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo, hi = wilson_ci(5, 10)
    assert 0.0 < lo < 0.5 < hi < 1.0
    lo2, hi2 = wilson_ci(20, 20)
    assert lo2 < 1.0 and hi2 == 1.0
    assert lo2 > 0.8
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_percentile() -> None:
    assert percentile([], 0.5) == 0.0
    assert percentile([42], 0.9) == 42.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([1, 2, 3, 4], 0.9) == pytest.approx(3.7)


def test_bootstrap_ci_and_p50_p90() -> None:
    values = [10.0, 12.0, 11.0, 15.0, 100.0, 13.0]
    point, lo, hi = bootstrap_ci(values, q=0.5, n_boot=500, seed=7)
    assert lo <= point <= hi
    # deterministic for the same seed
    assert bootstrap_ci(values, q=0.5, n_boot=500, seed=7) == (point, lo, hi)
    stats = bootstrap_p50_p90(values, n_boot=300, seed=1)
    assert stats["n"] == len(values)
    assert stats["p50_ci"][0] <= stats["p50"] <= stats["p50_ci"][1]
    assert stats["p90_ci"][0] <= stats["p90"] <= stats["p90_ci"][1]
    assert bootstrap_ci([], q=0.5) == (0.0, 0.0, 0.0)


def test_mcnemar() -> None:
    res = mcnemar(discordant_b=1, discordant_c=9)
    assert res["method"] == "exact"
    assert res["p_value"] < 0.05
    assert res["significant_0.05"]

    res2 = mcnemar(discordant_b=10, discordant_c=20)
    assert res2["method"] == "chi2_continuity"
    assert 0.0 <= res2["p_value"] <= 1.0

    same = mcnemar(discordant_b=0, discordant_c=0)
    assert same["p_value"] == 1.0 and not same["significant_0.05"]

    paired = paired_mcnemar_from_results(
        {"a": True, "b": False, "c": True},
        {"a": True, "b": True, "c": False},
    )
    assert paired["b"] == 1 and paired["c"] == 1
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])
    with pytest.raises(ValueError):
        mcnemar()
