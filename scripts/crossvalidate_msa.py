#!/usr/bin/env python3
"""rstat MSA (Crossed/Nested ANOVA Gage R&R + Attribute Agreement Kappa) cross-validation.

Generates deterministic fixtures and reference values verified against:
- scipy.stats.f.sf (ANOVA F-test p-values)
- statsmodels.stats.inter_rater.fleiss_kappa (Fleiss multi-rater kappa)
- sklearn.metrics.cohen_kappa_score (Cohen two-rater kappa)
- Wilson 95% score proportion confidence intervals & Fleiss-Nee-Landis (1979) SEs

Usage:
    uv run --with statsmodels --with scikit-learn --with scipy --with numpy python3 scripts/crossvalidate_msa.py
"""

import json
import math
import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.inter_rater import fleiss_kappa
from statsmodels.stats.proportion import proportion_confint


def wilson_ci_pct(matched: int, n: int, level: float = 0.95) -> list[float]:
    lo, hi = proportion_confint(matched, n, alpha=1.0 - level, method="wilson")
    return [100.0 * float(lo), 100.0 * float(hi)]


def crossed_gage_rr_ref(
    data: list[list[list[float]]],
    tolerance: float | None = None,
    sigma_mult: float = 6.0,
    alpha_pool: float = 0.25,
) -> dict:
    y = np.asarray(data, dtype=float)
    p, o, r = y.shape
    grand = float(np.mean(y))
    u = y - grand
    cell_means = np.mean(u, axis=2)
    part_means = np.mean(cell_means, axis=1)
    op_means = np.mean(cell_means, axis=0)
    u_grand = float(np.mean(cell_means))

    ss_part = float(o * r * np.sum((part_means - u_grand) ** 2))
    ss_op = float(p * r * np.sum((op_means - u_grand) ** 2))
    ss_int = float(
        r
        * np.sum(
            (cell_means - part_means[:, None] - op_means[None, :] + u_grand) ** 2
        )
    )
    ss_err = float(np.sum((u - cell_means[:, :, None]) ** 2))

    df_part = p - 1
    df_op = o - 1
    df_int = (p - 1) * (o - 1)
    df_err = p * o * (r - 1)

    ms_part = ss_part / df_part
    ms_op = ss_op / df_op
    ms_int = ss_int / df_int
    ms_err = ss_err / df_err

    # Cross-check balanced 2-way ANOVA SS against statsmodels OLS sequential projections
    y_flat = y.reshape(-1)
    n_tot = p * o * r
    ones = np.ones((n_tot, 1))
    part_idx = np.repeat(np.arange(p), o * r)
    op_idx = np.tile(np.repeat(np.arange(o), r), p)
    x_p = np.eye(p)[part_idx, 1:]
    x_o = np.eye(o)[op_idx, 1:]
    x_po = np.einsum("ni,nj->nij", x_p, x_o).reshape(n_tot, -1)
    ssr_0 = float(OLS(y_flat, ones).fit().ssr)
    ssr_p = float(OLS(y_flat, np.hstack([ones, x_p])).fit().ssr)
    ssr_po_add = float(OLS(y_flat, np.hstack([ones, x_p, x_o])).fit().ssr)
    ssr_full = float(OLS(y_flat, np.hstack([ones, x_p, x_o, x_po])).fit().ssr)
    assert abs((ssr_0 - ssr_p) - ss_part) <= 1e-11
    assert abs((ssr_p - ssr_po_add) - ss_op) <= 1e-11
    assert abs((ssr_po_add - ssr_full) - ss_int) <= 1e-11
    assert abs(ssr_full - ss_err) <= 1e-11

    f_int = ms_int / ms_err
    p_int = float(stats.f.sf(f_int, df_int, df_err))
    pooled = p_int > alpha_pool

    if pooled:
        df_pool = df_int + df_err
        ss_pool = ss_int + ss_err
        ms_pool = ss_pool / df_pool
        f_part = ms_part / ms_pool
        p_part = float(stats.f.sf(f_part, df_part, df_pool))
        f_op = ms_op / ms_pool
        p_op = float(stats.f.sf(f_op, df_op, df_pool))
        var_repeat = ms_pool
        var_int = 0.0
        var_op = max(0.0, (ms_op - ms_pool) / (p * r))
        var_part = max(0.0, (ms_part - ms_pool) / (o * r))
    else:
        f_part = ms_part / ms_int
        p_part = float(stats.f.sf(f_part, df_part, df_int))
        f_op = ms_op / ms_int
        p_op = float(stats.f.sf(f_op, df_op, df_int))
        var_repeat = ms_err
        var_int = max(0.0, (ms_int - ms_err) / r)
        var_op = max(0.0, (ms_op - ms_int) / (p * r))
        var_part = max(0.0, (ms_part - ms_int) / (o * r))

    var_reprod = var_op + var_int
    var_grr = var_repeat + var_reprod
    var_total = var_grr + var_part
    sigma_grr = math.sqrt(var_grr)
    sigma_part = math.sqrt(var_part)
    sigma_total = math.sqrt(var_total)

    return {
        "df": [df_part, df_op, df_int, df_err],
        "ss": [ss_part, ss_op, ss_int, ss_err],
        "ms": [ms_part, ms_op, ms_int, ms_err],
        "f_int": f_int,
        "p_int": p_int,
        "interaction_pooled": pooled,
        "f_part": f_part,
        "p_part": p_part,
        "f_op": f_op,
        "p_op": p_op,
        "var_repeat": var_repeat,
        "var_op": var_op,
        "var_int": var_int,
        "var_reprod": var_reprod,
        "var_grr": var_grr,
        "var_part": var_part,
        "var_total": var_total,
        "pct_contrib_grr": 100.0 * var_grr / var_total,
        "pct_sv_grr": 100.0 * sigma_grr / sigma_total,
        "pct_tol_grr": None if tolerance is None else 100.0 * sigma_mult * sigma_grr / tolerance,
        "ndc": int(math.floor(1.41 * sigma_part / sigma_grr)),
    }


def nested_gage_rr_ref(
    data_by_op_part_rep: list[list[list[float]]],
    tolerance: float | None = None,
    sigma_mult: float = 6.0,
) -> dict:
    y = np.asarray(data_by_op_part_rep, dtype=float)
    o, p_o, r = y.shape
    grand = float(np.mean(y))
    u = y - grand
    cell_means = np.mean(u, axis=2)
    op_means = np.mean(cell_means, axis=1)
    u_grand = float(np.mean(cell_means))

    ss_op = float(p_o * r * np.sum((op_means - u_grand) ** 2))
    ss_part_in_op = float(r * np.sum((cell_means - op_means[:, None]) ** 2))
    ss_err = float(np.sum((u - cell_means[:, :, None]) ** 2))

    df_op = o - 1
    df_part_in_op = o * (p_o - 1)
    df_err = o * p_o * (r - 1)

    ms_op = ss_op / df_op
    ms_part_in_op = ss_part_in_op / df_part_in_op
    ms_err = ss_err / df_err

    # Cross-check balanced nested ANOVA SS against statsmodels OLS sequential projections
    y_flat = y.reshape(-1)
    n_tot = o * p_o * r
    ones = np.ones((n_tot, 1))
    op_idx = np.repeat(np.arange(o), p_o * r)
    cell_idx = np.repeat(np.arange(o * p_o), r)
    x_o = np.eye(o)[op_idx, 1:]
    # Full cell indicator model (o * p_o levels): residual SS is pure replicate SS_E
    x_cells = np.eye(o * p_o)[cell_idx, 1:]
    ssr_0 = float(OLS(y_flat, ones).fit().ssr)
    ssr_o = float(OLS(y_flat, np.hstack([ones, x_o])).fit().ssr)
    ssr_cells = float(OLS(y_flat, np.hstack([ones, x_cells])).fit().ssr)
    assert abs((ssr_0 - ssr_o) - ss_op) <= 1e-11
    assert abs((ssr_o - ssr_cells) - ss_part_in_op) <= 1e-11
    assert abs(ssr_cells - ss_err) <= 1e-11

    f_op = ms_op / ms_part_in_op
    p_op = float(stats.f.sf(f_op, df_op, df_part_in_op))
    f_part = ms_part_in_op / ms_err
    p_part = float(stats.f.sf(f_part, df_part_in_op, df_err))

    var_repeat = ms_err
    var_part = max(0.0, (ms_part_in_op - ms_err) / r)
    var_op = max(0.0, (ms_op - ms_part_in_op) / (p_o * r))
    var_grr = var_repeat + var_op
    var_total = var_grr + var_part
    sigma_grr = math.sqrt(var_grr)
    sigma_part = math.sqrt(var_part)
    sigma_total = math.sqrt(var_total)

    return {
        "df": [df_op, df_part_in_op, df_err],
        "ss": [ss_op, ss_part_in_op, ss_err],
        "ms": [ms_op, ms_part_in_op, ms_err],
        "f_op": f_op,
        "p_op": p_op,
        "f_part_in_op": f_part,
        "p_part_in_op": p_part,
        "var_repeat": var_repeat,
        "var_op": var_op,
        "var_grr": var_grr,
        "var_part": var_part,
        "var_total": var_total,
        "pct_contrib_grr": 100.0 * var_grr / var_total,
        "pct_sv_grr": 100.0 * sigma_grr / sigma_total,
        "pct_tol_grr": None if tolerance is None else 100.0 * sigma_mult * sigma_grr / tolerance,
        "ndc": int(math.floor(1.41 * sigma_part / sigma_grr)),
    }


def fleiss_per_category_fnl(table: np.ndarray, cats: list[str]) -> dict:
    n_sub, _ = table.shape
    m_raters = int(table.sum(axis=1)[0])
    p_k = table.sum(axis=0) / (n_sub * m_raters)
    p_e = float(np.sum(p_k ** 2))
    p_3 = float(np.sum(p_k ** 3))
    fk = float(fleiss_kappa(table))
    se_overall = math.sqrt(2.0 * (p_e + p_e ** 2 - 2.0 * p_3) / (n_sub * m_raters * (m_raters - 1))) / (1.0 - p_e)
    se_cat = math.sqrt(2.0 / (n_sub * m_raters * (m_raters - 1)))

    per_cat = {}
    for idx, cat in enumerate(cats):
        col = table[:, idx]
        y_k = float(np.sum(col * (col - 1)) / (n_sub * m_raters * (m_raters - 1)))
        k_val = (y_k - float(p_k[idx]) ** 2) / (float(p_k[idx]) * (1.0 - float(p_k[idx])))
        # Also verify equality with binary collapse in statsmodels
        collapsed = np.column_stack([col, m_raters - col])
        assert abs(k_val - float(fleiss_kappa(collapsed))) <= 1e-12
        per_cat[cat] = {
            "proportion": float(p_k[idx]),
            "kappa": float(k_val),
            "se": se_cat,
        }
    return {
        "fleiss_kappa": fk,
        "se_overall": se_overall,
        "per_category": per_cat,
    }


def main() -> None:
    pooled_10x3x3 = [
        [[10.01, 10.03, 9.99], [10.05, 10.02, 10.04], [9.98, 10.00, 10.01]],
        [[11.10, 11.12, 11.08], [11.14, 11.11, 11.13], [11.07, 11.09, 11.10]],
        [[9.45, 9.47, 9.44], [9.49, 9.48, 9.46], [9.42, 9.44, 9.43]],
        [[12.20, 12.18, 12.22], [12.24, 12.21, 12.23], [12.17, 12.19, 12.16]],
        [[10.60, 10.62, 10.59], [10.64, 10.61, 10.63], [10.57, 10.58, 10.60]],
        [[11.75, 11.73, 11.77], [11.79, 11.76, 11.78], [11.72, 11.74, 11.71]],
        [[8.95, 8.93, 8.97], [8.99, 8.96, 8.98], [8.92, 8.94, 8.91]],
        [[13.05, 13.07, 13.03], [13.09, 13.06, 13.08], [13.02, 13.04, 13.01]],
        [[10.30, 10.32, 10.28], [10.34, 10.31, 10.33], [10.27, 10.29, 10.26]],
        [[11.40, 11.42, 11.38], [11.44, 11.41, 11.43], [11.37, 11.39, 11.36]],
    ]
    unpooled_10x3x3 = [row[:] for row in pooled_10x3x3]
    unpooled_10x3x3[0] = [pooled_10x3x3[0][0], [10.65, 10.67, 10.64], pooled_10x3x3[0][2]]
    unpooled_10x3x3[4] = [pooled_10x3x3[4][0], pooled_10x3x3[4][1], [10.05, 10.06, 10.04]]
    unpooled_10x3x3[7] = [[12.40, 12.42, 12.39], pooled_10x3x3[7][1], pooled_10x3x3[7][2]]

    base_nested = [
        [10.0, 11.2, 9.5, 12.1],
        [10.3, 11.0, 9.7, 12.3],
        [9.8, 11.4, 9.4, 11.9],
    ]
    nested_3x4x3 = [
        [[mu + d for d in (-0.02, 0.0, 0.02)] for mu in op_mus]
        for op_mus in base_nested
    ]
    base_nested_op_var = [
        [10.0, 10.2, 9.8, 10.1],
        [12.0, 12.2, 11.8, 12.1],
        [14.0, 14.2, 13.8, 14.1],
    ]
    nested_op_var = [
        [[mu + d for d in (-0.02, 0.0, 0.02)] for mu in op_mus]
        for op_mus in base_nested_op_var
    ]

    # Classic Fleiss (1971) 30-subject x 6-rater x 5-category table (from Fleiss 1971 Table 1)
    fleiss_1971_table = np.array([
        [0, 0, 0, 0, 6],
        [0, 3, 0, 0, 3],
        [0, 1, 4, 0, 1],
        [0, 0, 0, 0, 6],
        [0, 3, 0, 3, 0],
        [2, 0, 4, 0, 0],
        [0, 0, 4, 2, 0],
        [2, 0, 3, 1, 0],
        [2, 0, 0, 4, 0],
        [0, 0, 0, 0, 6],
        [1, 0, 0, 5, 0],
        [1, 1, 0, 4, 0],
        [0, 3, 3, 0, 0],
        [1, 0, 0, 5, 0],
        [0, 2, 0, 3, 1],
        [0, 0, 5, 0, 1],
        [3, 0, 0, 1, 2],
        [5, 1, 0, 0, 0],
        [0, 2, 0, 4, 0],
        [1, 0, 2, 0, 3],
        [0, 0, 0, 0, 6],
        [0, 1, 0, 5, 0],
        [0, 2, 0, 3, 1],
        [2, 0, 0, 4, 0],
        [1, 0, 0, 4, 1],
        [0, 5, 0, 1, 0],
        [4, 0, 0, 2, 0],
        [0, 2, 0, 4, 0],
        [1, 0, 5, 0, 0],
        [0, 0, 0, 0, 6],
    ], dtype=int)
    fleiss_cats = ["Cat1", "Cat2", "Cat3", "Cat4", "Cat5"]

    # Attribute study: 8 samples x 3 appraisers x 2 trials with reference standard
    attr_samples = [
        ("S1", "Pass", [["Pass", "Pass"], ["Pass", "Pass"], ["Pass", "Pass"]]),
        ("S2", "Pass", [["Pass", "Pass"], ["Pass", "Fail"], ["Pass", "Pass"]]),
        ("S3", "Fail", [["Fail", "Fail"], ["Fail", "Fail"], ["Fail", "Fail"]]),
        ("S4", "Fail", [["Fail", "Fail"], ["Fail", "Fail"], ["Pass", "Fail"]]),
        ("S5", "Pass", [["Pass", "Pass"], ["Pass", "Pass"], ["Pass", "Pass"]]),
        ("S6", "Fail", [["Fail", "Fail"], ["Fail", "Fail"], ["Fail", "Fail"]]),
        ("S7", "Pass", [["Pass", "Pass"], ["Pass", "Pass"], ["Pass", "Pass"]]),
        ("S8", "Fail", [["Fail", "Fail"], ["Fail", "Fail"], ["Fail", "Fail"]]),
    ]
    # Between-appraisers table (N=8, M=6, K=2: [Fail, Pass])
    between_counts = []
    app_within = []
    app_vs_std = []
    all_ratings = []
    all_refs = []
    between_matched = 0
    all_vs_std_matched = 0

    for j in range(3):
        w_matched = 0
        s_matched = 0
        w_counts = []
        r_list = []
        ref_list = []
        for _, ref, apps in attr_samples:
            pair = apps[j]
            if pair[0] == pair[1]:
                w_matched += 1
            if pair[0] == ref and pair[1] == ref:
                s_matched += 1
            w_counts.append([pair.count("Fail"), pair.count("Pass")])
            r_list.extend(pair)
            ref_list.extend([ref, ref])
        w_table = np.array(w_counts, dtype=float)
        app_within.append({
            "matched": w_matched,
            "pct": 100.0 * w_matched / 8,
            "ci95": wilson_ci_pct(w_matched, 8),
            "kappa_within_fleiss": float(fleiss_kappa(w_table)),
        })
        app_vs_std.append({
            "matched": s_matched,
            "pct": 100.0 * s_matched / 8,
            "ci95": wilson_ci_pct(s_matched, 8),
            "kappa_vs_std_cohen": float(cohen_kappa_score(r_list, ref_list)),
        })

    for _, ref, apps in attr_samples:
        flat = [r for pair in apps for r in pair]
        between_counts.append([flat.count("Fail"), flat.count("Pass")])
        if len(set(flat)) == 1:
            between_matched += 1
        if all(r == ref for r in flat):
            all_vs_std_matched += 1
        all_ratings.extend(flat)
        all_refs.extend([ref] * len(flat))

    between_table = np.array(between_counts, dtype=int)
    between_res = fleiss_per_category_fnl(between_table, ["Fail", "Pass"])

    # Direct 2-rater Cohen kappa test
    rater_a = ["A", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B", "A"]
    rater_b = ["A", "B", "B", "C", "B", "A", "A", "B", "A", "C", "C", "A"]

    out = {
        "tolerances": {"anova_and_kappa": 1e-12},
        "crossed_10x3x3_pooled": crossed_gage_rr_ref(pooled_10x3x3, tolerance=6.0),
        "crossed_10x3x3_unpooled": crossed_gage_rr_ref(unpooled_10x3x3, tolerance=6.0),
        "nested_3x4x3": nested_gage_rr_ref(nested_3x4x3, tolerance=5.0),
        "nested_3x4x3_pos_op_var": nested_gage_rr_ref(nested_op_var, tolerance=6.0),
        "fleiss_1971_30x6": fleiss_per_category_fnl(fleiss_1971_table, fleiss_cats),
        "cohen_kappa_direct": float(cohen_kappa_score(rater_a, rater_b)),
        "attribute_8x3x2": {
            "per_appraiser_within": app_within,
            "per_appraiser_vs_std": app_vs_std,
            "between_matched": between_matched,
            "between_pct": 100.0 * between_matched / 8,
            "between_ci95": wilson_ci_pct(between_matched, 8),
            "between_kappa": between_res,
            "all_vs_std_matched": all_vs_std_matched,
            "all_vs_std_pct": 100.0 * all_vs_std_matched / 8,
            "all_vs_std_ci95": wilson_ci_pct(all_vs_std_matched, 8),
            "overall_kappa_vs_std": float(cohen_kappa_score(all_ratings, all_refs)),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
