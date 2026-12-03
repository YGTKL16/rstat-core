use statrs::distribution::{ChiSquared, ContinuousCDF, StudentsT};
use statrs::function::beta::beta_reg;

use crate::error::StatError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Alternative {
    TwoSided,
    Less,
    Greater,
}

impl Alternative {
    pub fn parse(s: &str) -> Result<Self, StatError> {
        match s {
            "two-sided" | "two_sided" | "two" => Ok(Self::TwoSided),
            "less" => Ok(Self::Less),
            "greater" => Ok(Self::Greater),
            other => Err(StatError::InvalidParameter(format!(
                "unknown alternative: '{other}' (expected: two-sided|less|greater)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TwoSided => "two-sided",
            Self::Less => "less",
            Self::Greater => "greater",
        }
    }
}

/// t-istatistiği ve df'den p-değeri.
/// İki taraflı için 2*sf(|t|) + clamp — scipy ile birebir.
pub fn p_value(t: f64, df: f64, alt: Alternative) -> Result<f64, StatError> {
    if !df.is_finite() || df <= 0.0 {
        return Err(StatError::Numerical(format!("invalid df: {df}")));
    }
    if t.is_nan() {
        return Err(StatError::Numerical("t statistic is NaN".into()));
    }
    let dist = StudentsT::new(0.0, 1.0, df)
        .map_err(|e| StatError::Numerical(format!("failed to construct t distribution: {e}")))?;

    let p = match alt {
        Alternative::TwoSided => 2.0 * dist.sf(t.abs()),
        Alternative::Greater => dist.sf(t),
        Alternative::Less => dist.cdf(t),
    };
    Ok(p.clamp(0.0, 1.0))
}

/// İki taraflı CI için kritik t değeri: t_{1 - alpha/2, df}.
pub fn critical_t(ci_level: f64, df: f64) -> Result<f64, StatError> {
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(StatError::InvalidParameter(format!(
            "ci_level must be in (0, 1): {ci_level}"
        )));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(StatError::Numerical(format!("invalid df: {df}")));
    }
    let dist = StudentsT::new(0.0, 1.0, df)
        .map_err(|e| StatError::Numerical(format!("failed to construct t distribution: {e}")))?;
    Ok(dist.inverse_cdf(1.0 - (1.0 - ci_level) / 2.0))
}

/// Alternative'a göre doğru CI hesaplar.
/// - TwoSided: [est - tc*se, est + tc*se] (tc = t_{1-α/2})
/// - Greater:  [est - tc*se, +∞]         (tc = t_{ci_level})
/// - Less:     [-∞, est + tc*se]          (tc = t_{ci_level})
pub fn ci_bounds(
    est: f64,
    se: f64,
    df: f64,
    ci_level: f64,
    alt: Alternative,
) -> Result<[f64; 2], StatError> {
    if !df.is_finite() || df <= 0.0 {
        return Err(StatError::Numerical(format!("invalid df: {df}")));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(StatError::InvalidParameter(format!(
            "ci_level must be in (0, 1): {ci_level}"
        )));
    }
    let dist = StudentsT::new(0.0, 1.0, df)
        .map_err(|e| StatError::Numerical(format!("failed to construct t distribution: {e}")))?;
    Ok(match alt {
        Alternative::TwoSided => {
            let tc = dist.inverse_cdf(1.0 - (1.0 - ci_level) / 2.0);
            [est - tc * se, est + tc * se]
        }
        Alternative::Greater => {
            let tc = dist.inverse_cdf(ci_level);
            [est - tc * se, f64::INFINITY]
        }
        Alternative::Less => {
            let tc = dist.inverse_cdf(ci_level);
            [f64::NEG_INFINITY, est + tc * se]
        }
    })
}

/// Right-tail p-value from an F statistic.
/// Evaluates the upper incomplete beta directly to avoid 1 - cdf(f) underflow in extreme tails.
pub fn p_value_f(f: f64, df1: f64, df2: f64) -> Result<f64, StatError> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(StatError::InvalidParameter(format!(
            "invalid df: df1={df1}, df2={df2}"
        )));
    }
    if f.is_nan() {
        return Err(StatError::Numerical("F statistic is NaN".into()));
    }
    if f <= 0.0 {
        return Ok(1.0);
    }
    if f.is_infinite() {
        return Ok(0.0);
    }
    let denom = df1 * f + df2;
    if denom.is_infinite() {
        return Ok(0.0);
    }
    Ok(beta_reg(df2 / 2.0, df1 / 2.0, df2 / denom).clamp(0.0, 1.0))
}

/// Right-tail p-value from a chi-square statistic.
pub fn p_value_chi2(chi_sq: f64, df: f64) -> Result<f64, StatError> {
    if !df.is_finite() || df <= 0.0 {
        return Err(StatError::InvalidParameter(format!("invalid df: df={df}")));
    }
    if chi_sq.is_nan() {
        return Err(StatError::Numerical("chi_sq statistic is NaN".into()));
    }
    if chi_sq <= 0.0 {
        return Ok(1.0);
    }
    if chi_sq.is_infinite() {
        return Ok(0.0);
    }
    let dist = ChiSquared::new(df).map_err(|e| {
        StatError::Numerical(format!("failed to construct chi-square distribution: {e}"))
    })?;
    Ok(dist.sf(chi_sq).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Referans: scipy.stats.t — python3 -c "from scipy import stats; ..."
    // stats.t.sf(2.5, 10) * 2
    #[test]
    fn test_two_sided() {
        let p = p_value(2.5, 10.0, Alternative::TwoSided).unwrap();
        assert!((p - 0.03144684423660882).abs() < 1e-10, "p={p}");
    }

    // stats.t.sf(2.5, 10)
    #[test]
    fn test_greater() {
        let p = p_value(2.5, 10.0, Alternative::Greater).unwrap();
        assert!((p - 0.01572342211830441).abs() < 1e-10, "p={p}");
    }

    // stats.t.cdf(2.5, 10)
    #[test]
    fn test_less() {
        let p = p_value(2.5, 10.0, Alternative::Less).unwrap();
        assert!((p - 0.9842765778816955).abs() < 1e-10, "p={p}");
    }

    // stats.t.ppf(0.975, 10)
    #[test]
    fn test_critical_t() {
        let t = critical_t(0.95, 10.0).unwrap();
        assert!((t - 2.228138851986274).abs() < 1e-10, "t={t}");
    }

    #[test]
    fn test_invalid_df() {
        assert!(p_value(1.0, 0.0, Alternative::TwoSided).is_err());
        assert!(p_value(1.0, f64::INFINITY, Alternative::TwoSided).is_err());
    }

    #[test]
    fn test_invalid_ci_level() {
        assert!(critical_t(0.0, 10.0).is_err());
        assert!(critical_t(1.0, 10.0).is_err());
    }

    #[test]
    fn test_p_value_f() {
        // scipy: stats.f.sf(3.5, 2, 10) -> 0.07042962777237427
        let p = p_value_f(3.5, 2.0, 10.0).unwrap();
        assert!((p - 0.07042962777237427).abs() < 1e-10, "p={p}");

        // scipy: stats.f.sf(1.0, 1, 1) -> 0.5
        let p = p_value_f(1.0, 1.0, 1.0).unwrap();
        assert!((p - 0.5).abs() < 1e-10, "p={p}");

        // scipy: stats.f.sf(0.5, 4, 20) -> 0.7360371889109243
        let p = p_value_f(0.5, 4.0, 20.0).unwrap();
        assert!((p - 0.7360371889109243).abs() < 1e-10, "p={p}");

        // scipy: stats.f.sf(10.2, 5, 12) -> 0.0005361417572438391
        let p = p_value_f(10.2, 5.0, 12.0).unwrap();
        assert!((p - 0.0005361417572438391).abs() < 1e-10, "p={p}");
    }

    #[test]
    fn test_p_value_chi2() {
        // scipy: stats.chi2.sf(5.5, 3) -> 0.1386386173824151
        let p = p_value_chi2(5.5, 3.0).unwrap();
        assert!((p - 0.1386386173824151).abs() < 1e-10, "p={p}");

        // scipy: stats.chi2.sf(1.2, 1) -> 0.273321678292295
        let p = p_value_chi2(1.2, 1.0).unwrap();
        assert!((p - 0.273321678292295).abs() < 1e-10, "p={p}");

        // scipy: stats.chi2.sf(15.0, 5) -> 0.010362337915786429
        let p = p_value_chi2(15.0, 5.0).unwrap();
        assert!((p - 0.010362337915786429).abs() < 1e-10, "p={p}");

        // scipy: stats.chi2.sf(0.5, 2) -> 0.7788007830714049
        let p = p_value_chi2(0.5, 2.0).unwrap();
        assert!((p - 0.7788007830714049).abs() < 1e-10, "p={p}");
    }

    #[test]
    fn extreme_f_pvalue_does_not_underflow_to_zero_prematurely() {
        let p = p_value_f(45.0, 2.0, 40.0).unwrap();
        assert!(p > 1e-12 && p < 1e-10, "p={p}");

        // For F(2, 40), survival function is exact: (1 + 2*f/40)^(-20).
        // At f = 500, p = 26^(-20) ~ 5.018e-29, which 1 - cdf(f) underflows to 0.0.
        let p_extreme = p_value_f(500.0, 2.0, 40.0).unwrap();
        let exact = (1.0_f64 + 2.0 * 500.0 / 40.0).powi(-20);
        assert!(p_extreme > 0.0, "expected non-zero p_extreme");
        assert!(
            ((p_extreme - exact) / exact).abs() < 1e-10,
            "p_extreme={p_extreme}, exact={exact}"
        );

        // scipy: stats.f.sf(250.0, 5.0, 30.0) -> 1.685432854827683e-23
        let p_f250 = p_value_f(250.0, 5.0, 30.0).unwrap();
        let ref_f250 = 1.685432854827683e-23;
        assert!(
            ((p_f250 - ref_f250) / ref_f250).abs() < 1e-9,
            "p_f250={p_f250}"
        );
    }

    #[test]
    fn extreme_chi2_pvalue_does_not_underflow_to_zero_prematurely() {
        // For chi2(2), survival function is exp(-x/2). At x = 100, exp(-50) ~ 1.9287e-22.
        let p = p_value_chi2(100.0, 2.0).unwrap();
        let exact = (-50.0_f64).exp();
        assert!(p > 0.0, "expected non-zero p");
        assert!(((p - exact) / exact).abs() < 1e-10, "p={p}, exact={exact}");

        // scipy: stats.chi2.sf(150.0, 5.0) -> 1.3351378873003031e-30
        let p_150 = p_value_chi2(150.0, 5.0).unwrap();
        let ref_150 = 1.3351378873003031e-30;
        assert!(((p_150 - ref_150) / ref_150).abs() < 1e-9, "p_150={p_150}");
    }
}
