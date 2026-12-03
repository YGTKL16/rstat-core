use crate::data::audit::run_audit;
use crate::data::summary::{centered_stats_with_shift, neumaier_sum, sterbenz_pair_safe};
use crate::dist::pvalue::p_value_f;
use crate::error::StatError;
use crate::result::{AnovaResult, GroupStats};

/// One-way ANOVA supporting unbalanced group sizes.
pub fn one_way(groups: &[&[f64]], alpha: f64) -> Result<AnovaResult, StatError> {
    let k = groups.len();
    if k < 2 {
        return Err(StatError::InvalidParameter(
            "ANOVA requires at least 2 groups".into(),
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(StatError::InvalidParameter(
            "alpha must be in (0, 1)".into(),
        ));
    }

    for &group in groups {
        if group.len() < 2 {
            return Err(StatError::InsufficientData {
                required: 2,
                got: group.len(),
            });
        }
        if let Some(&x) = group.iter().find(|x| !x.is_finite()) {
            return Err(StatError::InvalidParameter(format!(
                "data must be finite: {x}"
            )));
        }
    }

    let (group_stats, total_n, ss_between, ss_within) = compute_anova_sums(groups)?;

    let ss_total = ss_between + ss_within;
    let df_between = (k - 1) as f64;
    let df_within = (total_n - k) as f64;

    let ms_between = ss_between / df_between;
    let ms_within = ss_within / df_within;

    if ms_within == 0.0 {
        return Err(StatError::Numerical(
            "within-group variance is zero, F statistic is undefined".into(),
        ));
    }

    let f_statistic = ms_between / ms_within;
    let p_value = p_value_f(f_statistic, df_between, df_within)?;
    let eta_squared = ss_between / ss_total;
    let omega_squared = {
        let num = ss_between - df_between * ms_within;
        let den = ss_total + ms_within;
        if den == 0.0 {
            0.0
        } else {
            (num / den).max(0.0)
        }
    };
    let reject_null = p_value < alpha;
    let audit = run_audit(groups).ok();

    Ok(AnovaResult {
        test: "one-way-anova",
        groups: group_stats,
        ss_between,
        ss_within,
        ss_total,
        df_between,
        df_within,
        ms_between,
        ms_within,
        f_statistic,
        p_value,
        eta_squared,
        omega_squared,
        alpha,
        reject_null,
        audit,
    })
}

fn compute_anova_sums(groups: &[&[f64]]) -> Result<(Vec<GroupStats>, usize, f64, f64), StatError> {
    let k = groups.len();
    let mut group_stats = Vec::with_capacity(k);
    let mut ss_within_terms = Vec::with_capacity(k);
    let mut shift_terms = Vec::with_capacity(k);
    let mut total_n = 0usize;

    for (i, &group) in groups.iter().enumerate() {
        let stats = centered_stats_with_shift(group)?;
        let n = group.len();
        group_stats.push(GroupStats {
            name: format!("{}", i + 1),
            n,
            mean: stats.mean,
            std: (stats.ss / (n - 1) as f64).sqrt(),
        });
        ss_within_terms.push(stats.ss);
        shift_terms.push(stats.sterbenz_shift);
        total_n += n;
    }

    let ss_within = neumaier_sum(ss_within_terms);
    let total_nf = total_n as f64;

    if let Some(ss_between) = try_shifted_ss_between(&group_stats, &shift_terms, total_nf) {
        return Ok((group_stats, total_n, ss_between, ss_within));
    }

    let weighted_sum = neumaier_sum(group_stats.iter().map(|g| g.n as f64 * g.mean));
    let grand_mean = if weighted_sum.is_finite() {
        weighted_sum / total_nf
    } else {
        neumaier_sum(group_stats.iter().map(|g| (g.n as f64 / total_nf) * g.mean))
    };
    let ss_between = neumaier_sum(group_stats.iter().map(|g| {
        let diff = g.mean - grand_mean;
        g.n as f64 * diff * diff
    }));

    Ok((group_stats, total_n, ss_between, ss_within))
}

fn try_shifted_ss_between(
    group_stats: &[GroupStats],
    shift_terms: &[Option<(f64, f64)>],
    total_nf: f64,
) -> Option<f64> {
    let first_anchor = shift_terms.first()?.as_ref()?.0;
    let mut rel_means = Vec::with_capacity(group_stats.len());
    for &shift in shift_terms {
        let (anchor, mean_shifted) = shift?;
        if !sterbenz_pair_safe(anchor, first_anchor) {
            return None;
        }
        let rel = (anchor - first_anchor) + mean_shifted;
        if !rel.is_finite() {
            return None;
        }
        rel_means.push(rel);
    }

    let grand_mean_rel = neumaier_sum(
        group_stats
            .iter()
            .zip(rel_means.iter())
            .map(|(g, &rel)| g.n as f64 * rel),
    ) / total_nf;
    if !grand_mean_rel.is_finite() {
        return None;
    }

    let ss_between = neumaier_sum(group_stats.iter().zip(rel_means.iter()).map(|(g, &rel)| {
        let diff = rel - grand_mean_rel;
        g.n as f64 * diff * diff
    }));
    ss_between.is_finite().then_some(ss_between)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anova_balanced() {
        let g1 = [1.0, 2.0, 3.0, 4.0, 5.0];
        let g2 = [2.0, 3.0, 4.0, 5.0, 6.0];
        let g3 = [3.0, 4.0, 5.0, 6.0, 7.0];

        let res = one_way(&[&g1[..], &g2[..], &g3[..]], 0.05).unwrap();

        assert_eq!(res.ss_between, 10.0);
        assert_eq!(res.ss_within, 30.0);
        assert_eq!(res.ss_total, 40.0);
        assert_eq!(res.df_between, 2.0);
        assert_eq!(res.df_within, 12.0);
        assert_eq!(res.f_statistic, 2.0);
        assert!(
            (res.p_value - 0.17797851562500003).abs() < 1e-10,
            "p={}",
            res.p_value
        );
        assert_eq!(res.eta_squared, 0.25);
        assert!(!res.reject_null);
    }

    #[test]
    fn test_anova_unbalanced() {
        let g1 = [1.0, 2.0, 3.0];
        let g2 = [2.0, 3.0, 4.0, 5.0];
        let g3 = [5.0, 6.0, 7.0, 8.0, 9.0];

        let res = one_way(&[&g1[..], &g2[..], &g3[..]], 0.05).unwrap();

        assert!((res.f_statistic - 14.272058823529413).abs() < 1e-10);
        assert!((res.p_value - 0.0016167867190023655).abs() < 1e-10);
        assert!(res.reject_null);
    }

    #[test]
    fn test_anova_invalid_inputs() {
        let g1 = [1.0, 2.0];
        // En az 2 grup olmalı
        assert!(one_way(&[&g1[..]], 0.05).is_err());

        // Grupta en az 2 eleman olmalı
        let g2 = [3.0];
        assert!(one_way(&[&g1[..], &g2[..]], 0.05).is_err());

        // Geçersiz alpha
        assert!(one_way(&[&g1[..], &g1[..]], 0.0).is_err());
        assert!(one_way(&[&g1[..], &g1[..]], 1.0).is_err());
    }

    #[test]
    fn anova_includes_omega_squared_and_audit_report() {
        let g1 = [1.0, 2.0, 3.0, 4.0, 5.0];
        let g2 = [2.0, 3.0, 4.0, 5.0, 6.0];
        let g3 = [3.0, 4.0, 5.0, 6.0, 7.0];

        let res = one_way(&[&g1[..], &g2[..], &g3[..]], 0.05).unwrap();
        // (10.0 - 2.0 * 2.5) / (40.0 + 2.5) = 5.0 / 42.5
        let expected_omega = 5.0 / 42.5;
        assert!((res.omega_squared - expected_omega).abs() < 1e-12);
        assert!(res.audit.is_some());

        let json = serde_json::to_value(&res).unwrap();
        assert!(json.get("omega_squared").is_some());
        assert!(json.get("audit").is_some());
    }

    #[test]
    fn test_anova_preserves_precision_with_large_constant_offset() {
        let base = 100_000_000.0;
        let g1 = [base + 1.0, base + 2.0, base + 3.0, base + 4.0, base + 5.0];
        let g2 = [base + 2.0, base + 3.0, base + 4.0, base + 5.0, base + 6.0];
        let g3 = [base + 3.0, base + 4.0, base + 5.0, base + 6.0, base + 7.0];

        let res = one_way(&[&g1[..], &g2[..], &g3[..]], 0.05).unwrap();
        assert!(
            (res.ss_between - 10.0).abs() < 1e-12,
            "ss_b={}",
            res.ss_between
        );
        assert!(
            (res.ss_within - 30.0).abs() < 1e-12,
            "ss_w={}",
            res.ss_within
        );
        assert!(
            (res.f_statistic - 2.0).abs() < 1e-12,
            "f={}",
            res.f_statistic
        );
    }

    #[test]
    fn test_anova_per_group_offset_isolation() {
        let g1 = [1e16, 1e16, 1e16];
        let g2 = [0.0, 1.0, 2.0];

        let res = one_way(&[&g1[..], &g2[..]], 0.05).unwrap();
        assert!(
            (res.ss_within - 2.0).abs() < 1e-12,
            "ss_w={}",
            res.ss_within
        );
        assert_eq!(res.groups[0].std, 0.0);
        assert!(
            (res.groups[1].mean - 1.0).abs() < 1e-12,
            "g2_mean={}",
            res.groups[1].mean
        );
        assert!(
            (res.groups[1].std - 1.0).abs() < 1e-12,
            "g2_std={}",
            res.groups[1].std
        );
    }

    #[test]
    fn test_anova_handles_group_with_extreme_cancellation() {
        let g1 = [1e20, -1e20, 1.0];
        let g2 = [0.0, 1.0, 2.0];

        let res = one_way(&[&g1[..], &g2[..]], 0.05).unwrap();
        assert!(
            (res.groups[0].mean - 1.0 / 3.0).abs() < 1e-12,
            "g1_mean={}",
            res.groups[0].mean
        );
        assert!(
            (res.groups[1].mean - 1.0).abs() < 1e-12,
            "g2_mean={}",
            res.groups[1].mean
        );
        assert!(
            (res.groups[1].std - 1.0).abs() < 1e-12,
            "g2_std={}",
            res.groups[1].std
        );
        assert!(
            (res.ss_between - 2.0 / 3.0).abs() < 1e-12,
            "ss_b={}",
            res.ss_between
        );
    }
}

#[cfg(test)]
mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    fn valid_group(min_len: usize) -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(
            -100.0..100.0, // overflow ve sayısal dengesizlikleri önlemek için aralığı sınırlayalım
            min_len..30,
        )
    }

    proptest! {
        #[test]
        fn prop_anova_valid(
            g1 in valid_group(2),
            g2 in valid_group(2),
            g3 in valid_group(2),
        ) {
            let groups = [&g1[..], &g2[..], &g3[..]];
            // ANOVA içi varyans sıfır olmadığı sürece sonuç dönmeli
            if let Ok(res) = one_way(&groups, 0.05) {
                prop_assert!((0.0..=1.0).contains(&res.p_value));
                prop_assert!((res.ss_total - (res.ss_between + res.ss_within)).abs() < 1e-8);
                prop_assert!(res.eta_squared >= 0.0 && res.eta_squared <= 1.0);
            }
        }
    }
}
