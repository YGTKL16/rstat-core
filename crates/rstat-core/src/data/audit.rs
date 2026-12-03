use crate::data::summary::variance;
use crate::dist::pvalue::p_value_chi2;
use crate::error::StatError;
use crate::normality::jarque_bera;
use serde::Serialize;

pub fn serialize_f64_nan_inf<S>(value: &f64, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if value.is_finite() {
        serializer.serialize_f64(*value)
    } else {
        serializer.serialize_none()
    }
}

pub fn serialize_option_f64_nan_inf<S>(
    value: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(v) if v.is_finite() => serializer.serialize_some(v),
        _ => serializer.serialize_none(),
    }
}

#[derive(Debug, Serialize, Clone, PartialEq)]
pub struct AuditReport {
    pub is_normal: bool,
    #[serde(serialize_with = "serialize_f64_nan_inf")]
    pub jb_p_value: f64,
    pub equal_variances: Option<bool>,
    #[serde(serialize_with = "serialize_option_f64_nan_inf")]
    pub bartlett_p_value: Option<f64>,
}

pub fn run_audit(groups: &[&[f64]]) -> Result<AuditReport, StatError> {
    if groups.is_empty() {
        return Err(StatError::InsufficientData {
            required: 1,
            got: 0,
        });
    }

    // Every group in a multi-group audit needs at least two points — both for the
    // within-group residuals below and for the per-group variance in Bartlett's
    // test. Validate up front so an under-sized group fails cleanly instead of
    // surfacing later as a downstream numerical error.
    if groups.len() > 1 {
        for g in groups {
            if g.len() < 2 {
                return Err(StatError::InsufficientData {
                    required: 2,
                    got: g.len(),
                });
            }
        }
    }

    // Assess normality on within-group residuals, not raw pooled values. For a
    // multi-group (ANOVA) audit, pooling raw data folds between-group mean
    // differences into skewness/kurtosis, so several normal groups with
    // different means would look non-normal purely because of pooling. Centering
    // each group by its own mean (skewness/kurtosis are shift-invariant, so this
    // is a no-op for a single group) makes the Jarque-Bera verdict reflect the
    // shape of the residuals — consistent with the per-group Bartlett test below.
    let merged: Vec<f64> = groups
        .iter()
        .flat_map(|&g| {
            let m = g.iter().sum::<f64>() / g.len() as f64;
            g.iter().map(move |x| x - m)
        })
        .collect();
    let jb = jarque_bera(&merged, 0.05)?;
    let jb_p_value = jb.p_value;
    let is_normal = jb.is_normal;

    let (equal_variances, bartlett_p_value) = if groups.len() > 1 {
        let k_groups = groups.len();
        let mut total_n = 0;
        let mut pooled_var_numerator = 0.0;
        let mut sum_n_minus_one_ln_var = 0.0;
        let mut sum_inv_n_minus_one = 0.0;

        for g in groups {
            let group_n = g.len();
            let var = variance(g)?;
            if var <= 0.0 {
                return Err(StatError::Numerical(
                    "cannot compute Bartlett's test because group variance is zero or negative"
                        .into(),
                ));
            }
            let df = (group_n - 1) as f64;
            total_n += group_n;
            pooled_var_numerator += df * var;
            sum_n_minus_one_ln_var += df * var.ln();
            sum_inv_n_minus_one += 1.0 / df;
        }

        let total_df = (total_n - k_groups) as f64;
        let pooled_var = pooled_var_numerator / total_df;
        if pooled_var <= 0.0 {
            return Err(StatError::Numerical(
                "cannot compute Bartlett's test because pooled variance is zero or negative".into(),
            ));
        }

        let numerator = total_df * pooled_var.ln() - sum_n_minus_one_ln_var;
        let c =
            1.0 + (1.0 / (3.0 * (k_groups - 1) as f64)) * (sum_inv_n_minus_one - (1.0 / total_df));
        let b_stat = numerator / c;

        let p_val = p_value_chi2(b_stat, (k_groups - 1) as f64)?;
        (Some(p_val >= 0.05), Some(p_val))
    } else {
        (None, None)
    };

    Ok(AuditReport {
        is_normal,
        jb_p_value,
        equal_variances,
        bartlett_p_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jarque_bera_normality() {
        let mut skewed_data = vec![1.0; 20];
        skewed_data[19] = 100.0;
        let report = run_audit(&[&skewed_data]).unwrap();
        assert!(!report.is_normal);
        // Large jb_stat (~245.66) yields an extremely small but nonzero p-value via
        // the stable exp(-x/2) survival function (1 - cdf(x) would underflow to 0.0).
        assert!(report.jb_p_value > 0.0, "jb_p_value={}", report.jb_p_value);
        assert!(
            report.jb_p_value < 1e-40,
            "jb_p_value={}",
            report.jb_p_value
        );
    }

    #[test]
    fn test_bartlett_variance_homogeneity() {
        let group1 = vec![1.0, 2.0, 3.0, 2.0, 1.0];
        let group2 = vec![10.0, 50.0, 100.0, 20.0, 10.0];
        let report = run_audit(&[&group1, &group2]).unwrap();
        assert!(!report.equal_variances.unwrap());
        // SciPy expected: 2.3647852822410177e-06
        assert!((report.bartlett_p_value.unwrap() - 2.3647852822410177e-06).abs() < 1e-12);
    }

    #[test]
    fn test_audit_empty_groups() {
        let res = run_audit(&[]);
        assert!(matches!(
            res,
            Err(StatError::InsufficientData {
                required: 1,
                got: 0
            })
        ));
    }

    #[test]
    fn test_audit_too_few_elements() {
        let res = run_audit(&[&[1.0, 2.0]]);
        assert!(matches!(
            res,
            Err(StatError::InsufficientData {
                required: 3,
                got: 2
            })
        ));
    }

    #[test]
    fn test_audit_group_too_small() {
        let res = run_audit(&[&[1.0], &[2.0, 3.0]]);
        assert!(matches!(
            res,
            Err(StatError::InsufficientData {
                required: 2,
                got: 1
            })
        ));
    }

    #[test]
    fn test_audit_zero_variance() {
        let group1 = vec![1.0, 1.0, 1.0];
        let group2 = vec![2.0, 2.0, 2.0];
        let res = run_audit(&[&group1, &group2]);
        assert!(res.is_err());
        match res.unwrap_err() {
            StatError::Numerical(msg) => {
                assert!(msg.contains("zero"));
            }
            _ => panic!("Expected Numerical error for zero variance"),
        }
    }

    #[test]
    fn test_bartlett_extreme_tail_does_not_underflow() {
        let g1: Vec<f64> = (0..15).map(|i| 10.0 + (i % 3) as f64 * 0.01).collect();
        let g2: Vec<f64> = (0..15).map(|i| 10.0 + (i % 3) as f64 * 10.0).collect();
        let report = run_audit(&[&g1, &g2]).unwrap();
        assert_eq!(report.equal_variances, Some(false));
        let p = report.bartlett_p_value.unwrap();
        // scipy.stats.bartlett(g1, g2).pvalue == 2.0141492792078114e-38
        let expected = 2.0141492792078114e-38;
        assert!(p > 0.0, "expected nonzero p, got {p}");
        assert!(((p - expected) / expected).abs() < 1e-9, "p={p}");
    }
}
