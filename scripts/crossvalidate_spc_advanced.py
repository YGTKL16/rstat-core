#!/usr/bin/env python3
"""rstat advanced SPC cross-validation fixture generator & verifier.

Generates deterministic datasets and SciPy/NumPy reference values (<= 1e-12) for:
- Log-Gamma c4(n), A3(n), B3(n), B4(n) for unbounded n >= 2 (incl. n = 25, 100, 500)
- Fixed and variable-n_i Xbar-S charts
- EWMA (exact time-varying sigma_Zt and steady-state asymptotic limits)
- Tabular CUSUM (with and without FIR head-start)
- Attribute P, NP, C, U charts
- Laney P' and Laney U' overdispersion/underdispersion charts

Usage:
    uv run --with scipy --with numpy python3 scripts/crossvalidate_spc_advanced.py
"""

import json
import math
import numpy as np
from scipy import special

D2_SPAN_2 = 2.0 / math.sqrt(math.pi)


def c4_ref(n: int) -> float:
    # Exact Gamma recurrence from c4(2)=sqrt(2/pi), c4(3)=sqrt(pi)/2,
    # cross-checked against scipy.special.gammaln.
    c = math.sqrt(2.0 / math.pi) if n % 2 == 0 else math.sqrt(math.pi) / 2.0
    k = 4 if n % 2 == 0 else 5
    while k <= n:
        c *= (k - 2) / math.sqrt((k - 1) * (k - 3))
        k += 2
    g = math.sqrt(2.0 / (n - 1)) * math.exp(
        float(special.gammaln(n / 2.0) - special.gammaln((n - 1) / 2.0))
    )
    assert abs(c - g) < 1e-12
    return c


def xbar_s_constants(n: int) -> dict:
    c4 = c4_ref(n)
    a3 = 3.0 / (c4 * math.sqrt(n))
    term = (3.0 / c4) * math.sqrt(max(0.0, 1.0 - c4 * c4))
    b3 = max(0.0, 1.0 - term)
    b4 = 1.0 + term
    return {"n": n, "c4": c4, "a3": a3, "b3": b3, "b4": b4}


def xbar_s_fixed_ref(data: list[float], subgroup_size: int) -> dict:
    m = len(data) // subgroup_size
    trimmed = data[: m * subgroup_size]
    arr = np.asarray(trimmed, dtype=float).reshape(m, subgroup_size)
    means = np.mean(arr, axis=1)
    stds = np.std(arr, axis=1, ddof=1)
    grand_mean = float(np.mean(means))
    s_bar = float(np.mean(stds))
    consts = xbar_s_constants(subgroup_size)
    sigma_w = s_bar / consts["c4"]
    return {
        "subgroup_size": subgroup_size,
        "dropped_trailing": len(data) - m * subgroup_size,
        "grand_mean": grand_mean,
        "mean_std_dev": s_bar,
        "estimated_sigma": sigma_w,
        "c4": consts["c4"],
        "a3": consts["a3"],
        "b3": consts["b3"],
        "b4": consts["b4"],
        "xbar_lcl": grand_mean - consts["a3"] * s_bar,
        "xbar_cl": grand_mean,
        "xbar_ucl": grand_mean + consts["a3"] * s_bar,
        "s_lcl": consts["b3"] * s_bar,
        "s_cl": s_bar,
        "s_ucl": consts["b4"] * s_bar,
        "means": [float(x) for x in means],
        "std_devs": [float(s) for s in stds],
    }


def xbar_s_variable_ref(subgroups: list[list[float]]) -> dict:
    ns = [len(g) for g in subgroups]
    means = [float(np.mean(g)) for g in subgroups]
    stds = [float(np.std(g, ddof=1)) for g in subgroups]
    total_n = sum(ns)
    total_df = sum(n - 1 for n in ns)
    grand_mean = sum(n * xbar for n, xbar in zip(ns, means)) / total_n
    s_pool = math.sqrt(sum((n - 1) * (s ** 2) for n, s in zip(ns, stds)) / total_df)
    c4_pool = c4_ref(1 + total_df)
    sigma_w = s_pool / c4_pool

    per_sg = []
    for n, m, s in zip(ns, means, stds):
        c4_i = c4_ref(n)
        term_i = (3.0 / c4_i) * math.sqrt(max(0.0, 1.0 - c4_i * c4_i))
        b3_i = max(0.0, 1.0 - term_i)
        b4_i = 1.0 + term_i
        cl_s = c4_i * sigma_w
        per_sg.append(
            {
                "n": n,
                "mean": m,
                "std_dev": s,
                "xbar_lcl": grand_mean - 3.0 * sigma_w / math.sqrt(n),
                "xbar_cl": grand_mean,
                "xbar_ucl": grand_mean + 3.0 * sigma_w / math.sqrt(n),
                "s_lcl": b3_i * cl_s,
                "s_cl": cl_s,
                "s_ucl": b4_i * cl_s,
            }
        )
    return {
        "grand_mean": grand_mean,
        "pooled_std_dev": s_pool,
        "estimated_sigma": sigma_w,
        "total_observations": total_n,
        "total_df": total_df,
        "subgroups": per_sg,
    }


def imr_sigma_ref(data: list[float]) -> float:
    mrs = [abs(data[i] - data[i - 1]) for i in range(1, len(data))]
    return (sum(mrs) / len(mrs)) / D2_SPAN_2


def ewma_ref(
    data: list[float],
    lam: float,
    l_mult: float,
    target: float | None = None,
    sigma: float | None = None,
    asymptotic: bool = False,
) -> dict:
    mu0 = float(np.mean(data)) if target is None else target
    sig = imr_sigma_ref(data) if sigma is None else sigma
    z_prev = mu0
    asym_sigma_z = sig * math.sqrt(lam / (2.0 - lam))
    points = []
    for idx, x in enumerate(data):
        t = idx + 1
        z = lam * x + (1.0 - lam) * z_prev
        if asymptotic:
            sigma_z = asym_sigma_z
        else:
            sigma_z = sig * math.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * t)))
        lcl = mu0 - l_mult * sigma_z
        ucl = mu0 + l_mult * sigma_z
        points.append(
            {
                "index": idx,
                "ewma": z,
                "sigma_z": sigma_z,
                "lcl": lcl,
                "cl": mu0,
                "ucl": ucl,
                "ooc": bool(z < lcl or z > ucl),
            }
        )
        z_prev = z
    return {
        "target": mu0,
        "process_sigma": sig,
        "asymptotic_sigma_z": asym_sigma_z,
        "points": points,
    }


def cusum_ref(
    data: list[float],
    k_sigma: float,
    h_sigma: float,
    target: float | None = None,
    sigma: float | None = None,
    fir_sigma: float | None = None,
) -> dict:
    mu0 = float(np.mean(data)) if target is None else target
    sig = imr_sigma_ref(data) if sigma is None else sigma
    k_val = k_sigma * sig
    h_val = h_sigma * sig
    c0 = 0.0 if fir_sigma is None else fir_sigma * sig
    cp_prev = c0
    cm_prev = c0
    points = []
    for idx, x in enumerate(data):
        cp = max(0.0, x - (mu0 + k_val) + cp_prev)
        cm = max(0.0, (mu0 - k_val) - x + cm_prev)
        points.append(
            {
                "index": idx,
                "c_plus": cp,
                "c_minus": cm,
                "upper_signal": cp > h_val,
                "lower_signal": cm > h_val,
            }
        )
        cp_prev = cp
        cm_prev = cm
    return {
        "target": mu0,
        "process_sigma": sig,
        "k_value": k_val,
        "h_value": h_val,
        "initial_head_start": c0,
        "points": points,
    }


def p_and_laney_p_ref(defectives: list[int], sizes: list[int]) -> dict:
    p_bar = sum(defectives) / sum(sizes)
    ps = [d / n for d, n in zip(defectives, sizes)]
    sigmas = [math.sqrt(p_bar * (1.0 - p_bar) / n) for n in sizes]
    std_points = [
        {
            "p": p,
            "sigma": s,
            "lcl": max(0.0, p_bar - 3.0 * s),
            "cl": p_bar,
            "ucl": min(1.0, p_bar + 3.0 * s),
        }
        for p, s in zip(ps, sigmas)
    ]
    if p_bar == 0.0 or p_bar == 1.0:
        zs = [0.0 for _ in ps]
        mr_z = 0.0
        sigma_z = 1.0
    else:
        zs = [(p - p_bar) / s for p, s in zip(ps, sigmas)]
        mrs = [abs(zs[i] - zs[i - 1]) for i in range(1, len(zs))]
        mr_z = sum(mrs) / len(mrs)
        sigma_z = mr_z / D2_SPAN_2
    laney_points = [
        {
            "p": p,
            "z": z,
            "sigma_adj": s * sigma_z,
            "lcl": max(0.0, p_bar - 3.0 * s * sigma_z),
            "cl": p_bar,
            "ucl": min(1.0, p_bar + 3.0 * s * sigma_z),
        }
        for p, s, z in zip(ps, sigmas, zs)
    ]
    return {
        "p_bar": p_bar,
        "standard": std_points,
        "mean_mr_z": mr_z,
        "sigma_z": sigma_z,
        "laney": laney_points,
    }


def np_ref(defectives: list[int], n: int) -> dict:
    p_bar = sum(defectives) / (len(defectives) * n)
    cl = n * p_bar
    sigma_np = math.sqrt(n * p_bar * (1.0 - p_bar))
    return {
        "cl": cl,
        "sigma": sigma_np,
        "lcl": max(0.0, cl - 3.0 * sigma_np),
        "ucl": min(float(n), cl + 3.0 * sigma_np),
    }


def c_ref(defects: list[int]) -> dict:
    c_bar = sum(defects) / len(defects)
    sigma_c = math.sqrt(c_bar)
    return {
        "cl": c_bar,
        "sigma": sigma_c,
        "lcl": max(0.0, c_bar - 3.0 * sigma_c),
        "ucl": c_bar + 3.0 * sigma_c,
    }


def u_and_laney_u_ref(defects: list[int], unit_sizes: list[float]) -> dict:
    u_bar = sum(defects) / sum(unit_sizes)
    us = [c / n for c, n in zip(defects, unit_sizes)]
    sigmas = [math.sqrt(u_bar / n) for n in unit_sizes]
    std_points = [
        {
            "u": u,
            "sigma": s,
            "lcl": max(0.0, u_bar - 3.0 * s),
            "cl": u_bar,
            "ucl": u_bar + 3.0 * s,
        }
        for u, s in zip(us, sigmas)
    ]
    if u_bar == 0.0:
        zs = [0.0 for _ in us]
        mr_z = 0.0
        sigma_z = 1.0
    else:
        zs = [(u - u_bar) / s for u, s in zip(us, sigmas)]
        mrs = [abs(zs[i] - zs[i - 1]) for i in range(1, len(zs))]
        mr_z = sum(mrs) / len(mrs)
        sigma_z = mr_z / D2_SPAN_2
    laney_points = [
        {
            "u": u,
            "z": z,
            "sigma_adj": s * sigma_z,
            "lcl": max(0.0, u_bar - 3.0 * s * sigma_z),
            "cl": u_bar,
            "ucl": u_bar + 3.0 * s * sigma_z,
        }
        for u, s, z in zip(us, sigmas, zs)
    ]
    return {
        "u_bar": u_bar,
        "standard": std_points,
        "mean_mr_z": mr_z,
        "sigma_z": sigma_z,
        "laney": laney_points,
    }


def main() -> None:
    constants = [xbar_s_constants(n) for n in [2, 3, 4, 5, 6, 10, 15, 25, 50, 100, 500]]

    # Sanity check against ASTM / Montgomery known rounded values
    c5 = next(c for c in constants if c["n"] == 5)
    assert abs(c5["c4"] - 0.9400) < 1e-4
    assert abs(c5["a3"] - 1.427) < 1e-3
    assert c5["b3"] == 0.0
    assert abs(c5["b4"] - 2.089) < 1e-3

    # Fixed Xbar-S (n=5, 6 subgroups + 2 trailing dropped)
    xbar_s_data = [
        10.1, 10.0, 9.9, 10.2, 10.0,
        10.2, 10.3, 10.1, 9.8, 10.0,
        9.9, 9.7, 10.0, 10.1, 10.2,
        10.4, 10.2, 10.1, 10.0, 10.3,
        9.8, 9.9, 10.1, 10.0, 9.9,
        10.0, 10.1, 9.9, 10.2, 10.1,
        10.5, 9.6,  # trailing 2
    ]

    # Variable Xbar-S (unequal n_i >= 2)
    var_subgroups = [
        [10.1, 10.3, 9.9],
        [10.0, 10.2, 10.1, 9.8, 10.4],
        [9.7, 10.1, 10.0, 9.9],
        [10.2, 10.5, 10.3, 10.1, 10.0, 10.2],
        [9.8, 10.0],
        [10.1, 9.9, 10.2, 10.3, 10.0],
    ]

    ewma_data = [10.0, 10.2, 9.9, 10.1, 10.5, 10.8, 11.1, 11.4, 11.2, 11.6]
    cusum_data = [10.0, 10.1, 9.9, 10.0, 11.8, 12.1, 12.4, 12.0, 12.3, 12.5]

    laney_p_def = [10, 80, 12, 95, 15, 88, 11, 90]
    laney_p_n = [1000] * 8

    var_p_def = [4, 7, 3, 9, 5, 6, 2, 8]
    var_p_n = [200, 250, 180, 300, 220, 240, 150, 260]

    u_def = [12, 45, 10, 52, 14, 48, 9, 50]
    u_units = [2.0, 2.5, 1.5, 3.0, 2.0, 2.5, 1.5, 3.0]

    out = {
        "tolerance": 1e-12,
        "d2_span_2": D2_SPAN_2,
        "constants": constants,
        "xbar_s_fixed_n5": xbar_s_fixed_ref(xbar_s_data, 5),
        "xbar_s_variable": xbar_s_variable_ref(var_subgroups),
        "ewma_exact_imr": ewma_ref(ewma_data, lam=0.2, l_mult=3.0, target=10.0, sigma=None, asymptotic=False),
        "ewma_asym_explicit": ewma_ref(ewma_data, lam=0.2, l_mult=3.0, target=10.0, sigma=0.4, asymptotic=True),
        "cusum_std": cusum_ref(cusum_data, k_sigma=0.5, h_sigma=5.0, target=10.0, sigma=0.5, fir_sigma=None),
        "cusum_fir": cusum_ref(cusum_data, k_sigma=0.5, h_sigma=5.0, target=10.0, sigma=0.5, fir_sigma=2.5),
        "p_and_laney_p_overdispersed": p_and_laney_p_ref(laney_p_def, laney_p_n),
        "p_and_laney_p_variable": p_and_laney_p_ref(var_p_def, var_p_n),
        "np_const": np_ref([5, 8, 4, 6, 7, 9, 3, 6], 100),
        "c_counts": c_ref([4, 6, 5, 3, 7, 5, 8, 4]),
        "u_and_laney_u_overdispersed": u_and_laney_u_ref(u_def, u_units),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
