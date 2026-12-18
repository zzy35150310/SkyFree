"""Statistics helpers: Wilson CI, bootstrap p50/p90, McNemar test."""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%)."""
    if n <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > n:
        raise ValueError("successes must be within [0, n]")
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile; q in [0, 1]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    if q <= 0:
        return ordered[0]
    if q >= 1:
        return ordered[-1]
    pos = (len(ordered) - 1) * q
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return ordered[lower]
    frac = pos - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[Sequence[float]], float] = percentile,
    *,
    q: float = 0.5,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point, lo, hi) using percentile bootstrap."""
    if not values:
        return (0.0, 0.0, 0.0)
    data = [float(v) for v in values]
    point = stat_fn(data, q) if stat_fn is percentile else stat_fn(data)
    rng = random.Random(seed)
    n = len(data)
    samples: list[float] = []
    for _ in range(max(1, n_boot)):
        resample = [data[rng.randrange(n)] for _ in range(n)]
        samples.append(stat_fn(resample, q) if stat_fn is percentile else stat_fn(resample))
    samples.sort()
    lo = percentile(samples, alpha / 2.0)
    hi = percentile(samples, 1.0 - alpha / 2.0)
    return (point, lo, hi)


def bootstrap_p50_p90(
    values: Sequence[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict[str, Any]:
    p50 = bootstrap_ci(values, q=0.5, n_boot=n_boot, alpha=alpha, seed=seed)
    p90 = bootstrap_ci(values, q=0.9, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "p50": p50[0],
        "p50_ci": [p50[1], p50[2]],
        "p90": p90[0],
        "p90_ci": [p90[1], p90[2]],
        "n": len(values),
        "n_boot": n_boot,
    }


def _exact_binomial_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar(
    a: Sequence[bool] | None = None,
    b: Sequence[bool] | None = None,
    *,
    discordant_b: int | None = None,
    discordant_c: int | None = None,
) -> dict[str, Any]:
    """McNemar paired test comparing two systems' binary outcomes.

    Either pass paired sequences ``a`` and ``b`` or the discordant counts
    ``discordant_b`` / ``discordant_c`` directly. Uses exact binomial test when
    b + c < 25, otherwise chi-square with continuity correction.
    """
    if a is not None and b is not None:
        if len(a) != len(b):
            raise ValueError("paired sequences must have equal length")
        bc = sum(1 for x, y in zip(a, b) if x and not y)
        cb = sum(1 for x, y in zip(a, b) if not x and y)
    elif discordant_b is not None and discordant_c is not None:
        bc, cb = int(discordant_b), int(discordant_c)
    else:
        raise ValueError("provide paired sequences or discordant counts")
    n = bc + cb
    if n == 0:
        return {
            "b": bc,
            "c": cb,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact",
            "significant_0.05": False,
        }
    if n < 25:
        p_value = _exact_binomial_two_sided(bc, cb)
        statistic = float(min(bc, cb))
        method = "exact"
    else:
        statistic = (abs(bc - cb) - 1.0) ** 2 / n
        p_value = math.erfc(math.sqrt(statistic / 2.0))
        method = "chi2_continuity"
    return {
        "b": bc,
        "c": cb,
        "statistic": statistic,
        "p_value": p_value,
        "method": method,
        "significant_0.05": p_value < 0.05,
    }


def paired_mcnemar_from_results(
    baseline: dict[str, bool], candidate: dict[str, bool]
) -> dict[str, Any]:
    common = sorted(set(baseline) & set(candidate))
    return mcnemar(
        [bool(baseline[k]) for k in common], [bool(candidate[k]) for k in common]
    )
