#!/usr/bin/env python3
"""rstat non-normal capability cross-validation fixture generator.

Generates deterministic datasets and SciPy/NumPy reference values for:
- Box-Cox (scipy.stats.boxcox_llf and high-precision MLE lambda)
- 2P Weibull MLE (scipy.stats.weibull_min.fit(..., floc=0))
- 2P Lognormal MLE (scipy.stats.lognorm.fit(..., floc=0))
- 2P Gamma MLE (scipy.stats.gamma.fit(..., floc=0))
- Johnson S_U / S_B CDF & PPF verification (scipy.stats.johnsonsu / johnsonsb)
- ISO 22514-2 quantiles (0.00135, 0.5, 0.99865), Pp/Ppl/Ppu/Ppk, and tail PPMs

Usage:
    uv run --with scipy --with numpy python3 scripts/crossvalidate_non_normal.py
"""

import json
import math
import numpy as np
from scipy import optimize, stats


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def uniforms(seed: int, n: int) -> list[float]:
    state = seed
    scale = 1.0 / (1 << 53)
    out = []
    for _ in range(n):
        state, z = splitmix64(state)
        # Keep strictly inside (0, 1)
        u = ((z >> 11) + 0.5) * scale
        out.append(u)
    return out


def gen_weibull(seed: int, n: int, shape: float, scale: float) -> list[float]:
    return [scale * (-math.log(1.0 - u)) ** (1.0 / shape) for u in uniforms(seed, n)]


def gen_lognormal(seed: int, n: int, mu: float, sigma: float) -> list[float]:
    return [math.exp(mu + sigma * float(stats.norm.ppf(u))) for u in uniforms(seed, n)]


def gen_gamma_like(seed: int, n: int, k_int: int, scale: float) -> list[float]:
    # Sum of k_int exponentials gives exact Erlang / Gamma(shape=k_int, scale=scale)
    state = seed
    inv_scale = 1.0 / (1 << 53)
    out = []
    for _ in range(n):
        total = 0.0
        for _ in range(k_int):
            state, z = splitmix64(state)
            u = ((z >> 11) + 0.5) * inv_scale
            total += -math.log(1.0 - u)
        out.append(scale * total)
    return out


def iso_capability(q_lo: float, q_med: float, q_hi: float, lsl: float, usl: float) -> dict:
    pp = (usl - lsl) / (q_hi - q_lo)
    ppl = (q_med - lsl) / (q_med - q_lo)
    ppu = (usl - q_med) / (q_hi - q_med)
    return {
        "q_00135": q_lo,
        "q_50": q_med,
        "q_99865": q_hi,
        "pp": pp,
        "ppl": ppl,
        "ppu": ppu,
        "ppk": min(ppl, ppu),
    }


def eval_boxcox(data: list[float]) -> dict:
    arr = np.asarray(data, dtype=float)
    min_x = float(np.min(arr))
    std_x = float(np.std(arr, ddof=1))
    shift = -min_x + max(1e-6, 0.01 * std_x) if min_x <= 0.0 else 0.0
    y = arr + shift
    ln_y = np.log(y)
    a = float(np.median(ln_y))
    d = ln_y - a
    sum_d = float(np.sum(d))
    n = float(y.size)

    def dllf(lam: float) -> float:
        if abs(lam) < 1e-6:
            p = lam * d
            z = d * (1.0 + 0.5 * p + (p * p) / 6.0 + (p * p * p) / 24.0)
            dz = (d * d) * (0.5 + p / 3.0 + (p * p) / 8.0 + (p * p * p) / 30.0)
        else:
            el = np.exp(lam * d)
            z = np.expm1(lam * d) / lam
            dz = (d * el - z) / lam
        zc = z - np.mean(z)
        dzc = dz - np.mean(dz)
        return sum_d - n * float(np.sum(zc * dzc) / np.sum(zc * zc))

    res = optimize.minimize_scalar(
        lambda lam: -float(stats.boxcox_llf(lam, y)),
        bounds=(-5.0, 5.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    lam_mle = float(res.x)
    lo, hi = max(-5.0, lam_mle - 1e-3), min(5.0, lam_mle + 1e-3)
    if lo < hi and dllf(lo) > 0.0 and dllf(hi) < 0.0:
        lam_mle = float(optimize.brentq(dllf, lo, hi, xtol=1e-14))
    llf_mle = float(stats.boxcox_llf(lam_mle, y)) if abs(lam_mle) >= 1e-8 else float(stats.boxcox_llf(0.0, y))
    _, lam_scipy = stats.boxcox(y)
    return {
        "shift": shift,
        "lambda_mle": lam_mle,
        "lambda_scipy_default": float(lam_scipy),
        "llf_mle": llf_mle,
        "llf_zero": float(stats.boxcox_llf(0.0, y)),
    }


def eval_weibull(data: list[float], lsl: float, usl: float) -> dict:
    arr = np.asarray(data, dtype=float)
    x_med = float(np.median(arr))
    u = np.log(arr / x_med)
    n = float(arr.size)
    sum_u = float(np.sum(u))

    def h(beta: float) -> float:
        m = float(np.max(beta * u))
        w = np.exp(beta * u - m)
        return n / beta + sum_u - n * float(np.sum(w * u) / np.sum(w))

    s_u = float(np.std(u, ddof=1))
    b0 = math.pi / (math.sqrt(6.0) * s_u)
    lo, hi = b0, b0
    while h(lo) <= 0.0:
        lo *= 0.5
    while h(hi) >= 0.0:
        hi *= 2.0
    shape = float(optimize.brentq(h, lo, hi, xtol=1e-14))
    m = float(np.max(shape * u))
    scale = x_med * math.exp((m - math.log(n) + math.log(float(np.sum(np.exp(shape * u - m))))) / shape)

    sp_shape, _loc, sp_scale = stats.weibull_min.fit(arr, floc=0)
    dist = stats.weibull_min(c=shape, loc=0, scale=scale)
    q_lo, q_med, q_hi = [float(dist.ppf(q)) for q in (0.00135, 0.5, 0.99865)]
    ppm_lsl = float(dist.cdf(lsl) * 1e6)
    ppm_usl = float(dist.sf(usl) * 1e6)
    return {
        "shape": float(shape),
        "scale": float(scale),
        "scipy_fit_shape_default": float(sp_shape),
        "scipy_fit_scale_default": float(sp_scale),
        **iso_capability(q_lo, q_med, q_hi, lsl, usl),
        "ppm_lsl": ppm_lsl,
        "ppm_usl": ppm_usl,
        "ppm_total": ppm_lsl + ppm_usl,
        "llf": float(np.sum(dist.logpdf(arr))),
    }


def eval_lognormal(data: list[float], lsl: float, usl: float) -> dict:
    arr = np.asarray(data, dtype=float)
    s, _loc, scale = stats.lognorm.fit(arr, floc=0)
    dist = stats.lognorm(s=s, loc=0, scale=scale)
    q_lo, q_med, q_hi = [float(dist.ppf(q)) for q in (0.00135, 0.5, 0.99865)]
    ppm_lsl = float(dist.cdf(lsl) * 1e6)
    ppm_usl = float(dist.sf(usl) * 1e6)
    return {
        "location": float(math.log(scale)),
        "scale": float(s),
        **iso_capability(q_lo, q_med, q_hi, lsl, usl),
        "ppm_lsl": ppm_lsl,
        "ppm_usl": ppm_usl,
        "ppm_total": ppm_lsl + ppm_usl,
        "llf": float(np.sum(dist.logpdf(arr))),
    }


def eval_gamma(data: list[float], lsl: float, usl: float) -> dict:
    arr = np.asarray(data, dtype=float)
    a, _loc, scale = stats.gamma.fit(arr, floc=0)
    dist = stats.gamma(a=a, loc=0, scale=scale)
    q_lo, q_med, q_hi = [float(dist.ppf(q)) for q in (0.00135, 0.5, 0.99865)]
    ppm_lsl = float(dist.cdf(lsl) * 1e6)
    ppm_usl = float(dist.sf(usl) * 1e6)
    return {
        "shape": float(a),
        "scale": float(scale),
        "rate": float(1.0 / scale),
        **iso_capability(q_lo, q_med, q_hi, lsl, usl),
        "ppm_lsl": ppm_lsl,
        "ppm_usl": ppm_usl,
        "ppm_total": ppm_lsl + ppm_usl,
        "llf": float(np.sum(dist.logpdf(arr))),
    }


def eval_johnson_refs() -> dict:
    su = stats.johnsonsu(a=-1.2, b=1.8, loc=50.0, scale=4.0)
    sb = stats.johnsonsb(a=0.8, b=1.5, loc=10.0, scale=20.0)
    return {
        "su_params": {"gamma": -1.2, "eta": 1.8, "epsilon": 50.0, "lambda": 4.0},
        "su_q_00135": float(su.ppf(0.00135)),
        "su_q_50": float(su.ppf(0.5)),
        "su_q_99865": float(su.ppf(0.99865)),
        "su_cdf_48": float(su.cdf(48.0)),
        "su_sf_65": float(su.sf(65.0)),
        "sb_params": {"gamma": 0.8, "eta": 1.5, "epsilon": 10.0, "lambda": 20.0},
        "sb_q_00135": float(sb.ppf(0.00135)),
        "sb_q_50": float(sb.ppf(0.5)),
        "sb_q_99865": float(sb.ppf(0.99865)),
        "sb_cdf_12": float(sb.cdf(12.0)),
        "sb_sf_26": float(sb.sf(26.0)),
    }


def main() -> None:
    exp_arith = [math.exp(i * 0.05) for i in range(1, 61)]
    shifted_neg = [math.exp(i * 0.05) - 5.0 for i in range(1, 61)]
    weib_25 = gen_weibull(10101, 120, shape=2.5, scale=10.0)
    weib_08 = gen_weibull(10202, 120, shape=0.8, scale=10.0)
    logn_12 = gen_lognormal(20303, 120, mu=1.2, sigma=0.45)
    gamma_3 = gen_gamma_like(30404, 120, k_int=3, scale=4.0)
    gamma_50 = gen_gamma_like(30505, 100, k_int=50, scale=2.0)

    out = {
        "tolerances": {
            "boxcox_lambda": 1e-8,
            "boxcox_llf": 1e-8,
            "weibull_mle": 1e-8,
            "lognormal_mle": 1e-10,
            "gamma_mle": 1e-8,
            "iso_capability_and_ppm": 1e-8,
        },
        "box_cox": {
            "exp_arith": eval_boxcox(exp_arith),
            "shifted_neg": eval_boxcox(shifted_neg),
            "weib_25": eval_boxcox(weib_25),
            "gamma_3": eval_boxcox(gamma_3),
        },
        "weibull_2p": {
            "shape_2_5": eval_weibull(weib_25, lsl=1.0, usl=21.0),
            "shape_0_8": eval_weibull(weib_08, lsl=0.1, usl=60.0),
        },
        "lognormal_2p": {
            "mu_1_2_sig_0_45": eval_lognormal(logn_12, lsl=0.8, usl=14.0),
        },
        "gamma_2p": {
            "k_3_scale_4": eval_gamma(gamma_3, lsl=1.2, usl=40.0),
            "k_50_scale_2": eval_gamma(gamma_50, lsl=60.0, usl=150.0),
        },
        "johnson_analytical": eval_johnson_refs(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
