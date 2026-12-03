#!/usr/bin/env python3
"""rstat normality cross-validation fixture generator.

Generates deterministic datasets and SciPy reference values for:
- Anderson-Darling (A^2 via scipy.stats.anderson, plus Stephens A*^2 and D'Agostino-Stephens p)
- Shapiro-Wilk (W and p-value via scipy.stats.shapiro)
- Jarque-Bera (JB and p-value via scipy.stats.jarque_bera)

Usage:
    uv run --with scipy --with numpy python3 scripts/crossvalidate_normality.py
"""

import json
import math
import warnings
import numpy as np
from scipy import stats


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def irwin_hall_normal(seed: int, n: int) -> list[float]:
    """Deterministic N(0, 1)-like variates via sum of 12 uniforms - 6 (IEEE-754 exact)."""
    state = seed
    scale = 1.0 / (1 << 53)
    out = []
    for _ in range(n):
        total = 0.0
        for _ in range(12):
            state, z = splitmix64(state)
            total += (z >> 11) * scale
        out.append(total - 6.0)
    return out


def gen_skewed(seed: int, n: int) -> list[float]:
    state = seed
    scale = 1.0 / (1 << 53)
    out = []
    for _ in range(n):
        state, z = splitmix64(state)
        u = (z >> 11) * scale
        out.append(u ** 4)
    return out


def gen_bimodal(seed: int, n_half: int) -> list[float]:
    a = [-3.0 + 0.4 * v for v in irwin_hall_normal(seed, n_half)]
    b = [3.0 + 0.4 * v for v in irwin_hall_normal(seed + 1, n_half)]
    return a + b


def gen_heavy_tailed(seed: int, n: int) -> list[float]:
    z1 = irwin_hall_normal(seed, n)
    z2 = irwin_hall_normal(seed + 1000, n)
    return [a / (0.1 + abs(b)) for a, b in zip(z1, z2)]


def stephens_modified_a2(a2: float, n: int) -> float:
    return a2 * (1.0 + 0.75 / n + 2.25 / (n * n))


def dagostino_stephens_pvalue(a_star_sq: float) -> float:
    if a_star_sq > 150.0:
        return 0.0
    if a_star_sq <= 0.20:
        p = 1.0 - math.exp(-13.436 + 101.14 * a_star_sq - 223.73 * a_star_sq * a_star_sq)
    elif a_star_sq <= 0.34:
        p = 1.0 - math.exp(-8.318 + 42.796 * a_star_sq - 59.938 * a_star_sq * a_star_sq)
    elif a_star_sq < 0.60:
        p = math.exp(0.9177 - 4.279 * a_star_sq - 1.38 * a_star_sq * a_star_sq)
    else:
        p = math.exp(1.2937 - 5.709 * a_star_sq + 0.0186 * a_star_sq * a_star_sq)
    return min(1.0, max(0.0, p))


def anderson_statistic(arr: np.ndarray) -> float:
    try:
        return float(stats.anderson(arr, dist="norm", method="interpolate").statistic)
    except TypeError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(stats.anderson(arr, dist="norm").statistic)


def evaluate_case(name: str, data: list[float]) -> dict:
    arr = np.asarray(data, dtype=float)
    n = int(arr.size)
    a2 = anderson_statistic(arr)
    a_star_sq = stephens_modified_a2(a2, n)
    ad_p = dagostino_stephens_pvalue(a_star_sq)

    sw = stats.shapiro(arr) if n <= 5000 else None
    jb = stats.jarque_bera(arr)

    return {
        "name": name,
        "n": n,
        "anderson_darling": {
            "statistic_a2": a2,
            "modified_a_star_sq": a_star_sq,
            "p_value_stephens": ad_p,
        },
        "shapiro_wilk": (
            {
                "statistic_w": float(sw.statistic),
                "p_value": float(sw.pvalue),
            }
            if sw is not None
            else None
        ),
        "jarque_bera": {
            "statistic_jb": float(jb.statistic),
            "p_value": float(jb.pvalue),
        },
    }


def main() -> None:
    datasets = {
        "n3_sym": [0.0, 1.0, 2.0],
        "n3_skew": [0.0, 0.0, 1.0],
        "n3_general": [1.0, 2.0, 5.0],
        "n4": [-1.5, -0.3, 0.4, 1.6],
        "n5": [2.1, 2.5, 2.3, 2.8, 2.0],
        "n6": [10.1, 10.3, 9.8, 10.0, 10.2, 9.9],
        "n11": irwin_hall_normal(12345 + 11, 11),
        "n12": irwin_hall_normal(12345 + 12, 12),
        "n30": irwin_hall_normal(12345 + 30, 30),
        "n100": irwin_hall_normal(12345 + 100, 100),
        "n1000": irwin_hall_normal(12345 + 1000, 1000),
        "n5000": irwin_hall_normal(12345 + 5000, 5000),
        "skewed": gen_skewed(99001, 120),
        "bimodal": gen_bimodal(99002, 50),
        "heavy_tailed": gen_heavy_tailed(99003, 120),
        "extreme_outlier_11": [
            10.0, 10.1, 9.9, 10.05, 9.95, 10.02, 9.98, 10.01, 9.99, 10.0, 10000.0
        ],
        "extreme_outlier_1000": irwin_hall_normal(99004, 999) + [1_000_000.0],
        "large_offset": [1e8 + 0.1, 1e8 + 0.2, 1e8 + 0.5, 1e8 + 0.9, 1e8 + 1.1, 1e8 + 1.5],
    }

    fixtures = [evaluate_case(name, vals) for name, vals in datasets.items()]
    print(
        json.dumps(
            {
                "tolerances": {
                    "anderson_darling_a2": 1e-12,
                    "shapiro_wilk_w": 1e-10,
                    "shapiro_wilk_p": 1e-7,
                    "jarque_bera": 1e-10,
                },
                "fixtures": fixtures,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
