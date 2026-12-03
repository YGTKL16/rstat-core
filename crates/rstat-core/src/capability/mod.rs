use crate::data::summary::{mean, skewness, std_dev};
use crate::error::StatError;
use crate::spc::xbar_r::d2_for_subgroup_size;
use crate::spc::{calculate_imr, calculate_xbar_r};
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

/// Selects how within-subgroup short-term sigma is estimated for capability indices.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WithinSigmaEstimator {
    XbarR { subgroup_size: usize },
    XbarS { subgroup_size: usize },
    MovingRange { span: usize },
    Explicit(f64),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct CapabilityResult {
    pub cp: Option<f64>,
    pub cpk: f64,
    pub cpm: Option<f64>,
    pub pp: Option<f64>,
    pub ppk: f64,
    pub ppm: Option<f64>,
    pub ppm_lcl: f64,
    pub ppm_usl: f64,
    pub ppm_total: f64,
    pub target: Option<f64>,
    pub estimator: WithinSigmaEstimator,
    pub within_sigma: f64,
    pub overall_sigma: f64,
    pub mean: f64,
    pub skewness: f64,
    pub normality_warning: bool,
}

/// Computes `ln(c4(n))` for normal sample standard deviation bias correction (`n >= 2`).
///
/// Uses `ln_gamma` for small `n < 25` and the exact odd-power Stirling expansion in `1 / (n - 1)`
/// for `n >= 25`, eliminating `ln_gamma` subtraction cancellation and preserving full IEEE-754
/// precision for both `c4(n)` and `1 - c4(n)^2 = -expm1(2 * ln_c4)`.
pub fn ln_c4_constant(n: usize) -> Result<f64, StatError> {
    if n < 2 {
        return Err(StatError::InvalidParameter(format!(
            "subgroup size must be at least 2, got {n}"
        )));
    }
    let nf = n as f64;
    if n < 25 {
        return Ok(0.5 * (2.0 / (nf - 1.0)).ln() + ln_gamma(nf / 2.0) - ln_gamma((nf - 1.0) / 2.0));
    }
    let t = 1.0 / (nf - 1.0);
    let t2 = t * t;
    let poly = -0.25
        + t2 * (1.0 / 24.0
            + t2 * (-0.05
                + t2 * (17.0 / 112.0
                    + t2 * (-31.0 / 36.0 + t2 * (691.0 / 88.0 - t2 * (5461.0 / 52.0))))));
    Ok(t * poly)
}

/// Computes the unbiasedness correction constant `c4(n)` for sample standard deviation
/// of normal observations for any subgroup size `n >= 2`.
pub fn c4_constant(n: usize) -> Result<f64, StatError> {
    Ok(ln_c4_constant(n)?.exp())
}

fn estimate_within_sigma(data: &[f64], estimator: WithinSigmaEstimator) -> Result<f64, StatError> {
    match estimator {
        WithinSigmaEstimator::XbarR { subgroup_size } => {
            Ok(calculate_xbar_r(data, subgroup_size)?.estimated_sigma)
        }
        WithinSigmaEstimator::XbarS { subgroup_size } => {
            if subgroup_size < 2 {
                return Err(StatError::InvalidParameter(format!(
                    "subgroup size for Xbar-S must be at least 2, got {subgroup_size}"
                )));
            }
            let chunks: Vec<&[f64]> = data.chunks_exact(subgroup_size).collect();
            if chunks.is_empty() {
                return Err(StatError::InsufficientData {
                    required: subgroup_size,
                    got: data.len(),
                });
            }
            let mut sum_s = 0.0;
            for chunk in &chunks {
                sum_s += std_dev(chunk)?;
            }
            let s_bar = sum_s / chunks.len() as f64;
            let c4 = c4_constant(subgroup_size)?;
            Ok(s_bar / c4)
        }
        WithinSigmaEstimator::MovingRange { span } => {
            if span == 2 {
                Ok(calculate_imr(data)?.estimated_sigma)
            } else if (3..=10).contains(&span) {
                if data.len() < span {
                    return Err(StatError::InsufficientData {
                        required: span,
                        got: data.len(),
                    });
                }
                let sum_mr: f64 = data
                    .windows(span)
                    .map(|w| {
                        let mut min = f64::INFINITY;
                        let mut max = f64::NEG_INFINITY;
                        for &v in w {
                            min = min.min(v);
                            max = max.max(v);
                        }
                        max - min
                    })
                    .sum();
                let mean_mr = sum_mr / (data.len() - span + 1) as f64;
                let d2 = d2_for_subgroup_size(span).ok_or_else(|| {
                    StatError::InvalidParameter(format!("unsupported moving range span: {span}"))
                })?;
                Ok(mean_mr / d2)
            } else {
                Err(StatError::InvalidParameter(format!(
                    "moving range span must be between 2 and 10, got {span}"
                )))
            }
        }
        WithinSigmaEstimator::Explicit(sigma) => {
            if !sigma.is_finite() || sigma < 0.0 {
                return Err(StatError::InvalidParameter(format!(
                    "explicit within_sigma must be finite and positive, got {sigma}"
                )));
            }
            if sigma == 0.0 {
                return Err(StatError::Numerical(
                    "within-subgroup standard deviation is zero, cannot compute capability indices"
                        .into(),
                ));
            }
            Ok(sigma)
        }
    }
}

pub fn calculate_capability(
    data: &[f64],
    subgroup_size: usize,
    lsl: Option<f64>,
    usl: Option<f64>,
    target: Option<f64>,
) -> Result<CapabilityResult, StatError> {
    calculate_capability_with_estimator(
        data,
        WithinSigmaEstimator::XbarR { subgroup_size },
        lsl,
        usl,
        target,
    )
}

/// Computes process capability indices (`Cp`, `Cpk`, `Cpm`, `Pp`, `Ppk`, `Ppm`) and
/// expected normal-model PPM defect rates using the specified `within_sigma` estimator.
pub fn calculate_capability_with_estimator(
    data: &[f64],
    estimator: WithinSigmaEstimator,
    lsl: Option<f64>,
    usl: Option<f64>,
    target: Option<f64>,
) -> Result<CapabilityResult, StatError> {
    if lsl.is_none() && usl.is_none() {
        return Err(StatError::InvalidParameter(
            "at least one specification limit (LSL or USL) must be provided".into(),
        ));
    }

    if let Some(&x) = data.iter().find(|x| !x.is_finite()) {
        return Err(StatError::InvalidParameter(format!(
            "data must be finite: {x}"
        )));
    }
    if let Some(l) = lsl
        && !l.is_finite()
    {
        return Err(StatError::InvalidParameter(format!(
            "LSL must be finite: {l}"
        )));
    }
    if let Some(u) = usl
        && !u.is_finite()
    {
        return Err(StatError::InvalidParameter(format!(
            "USL must be finite: {u}"
        )));
    }
    if let Some(t) = target
        && !t.is_finite()
    {
        return Err(StatError::InvalidParameter(format!(
            "target must be finite: {t}"
        )));
    }

    if let (Some(l), Some(u)) = (lsl, usl) {
        if u <= l {
            return Err(StatError::InvalidParameter(
                "USL must be greater than LSL".into(),
            ));
        }
        if let Some(t) = target
            && !(l < t && t < u)
        {
            return Err(StatError::InvalidParameter(
                "target must lie strictly between LSL and USL".into(),
            ));
        }
    }

    let m = mean(data)?;
    let s_overall = std_dev(data)?;
    if s_overall == 0.0 {
        return Err(StatError::Numerical(
            "overall standard deviation is zero, cannot compute capability indices".into(),
        ));
    }

    let s_within = estimate_within_sigma(data, estimator)?;
    if s_within == 0.0 {
        return Err(StatError::Numerical(
            "within-subgroup standard deviation is zero, cannot compute capability indices".into(),
        ));
    }

    // Cp and Pp (defined only when both specification limits are present)
    let (cp, pp) = if let (Some(l), Some(u)) = (lsl, usl) {
        (
            Some((u - l) / (6.0 * s_within)),
            Some((u - l) / (6.0 * s_overall)),
        )
    } else {
        (None, None)
    };

    // Cpk and Ppk
    let (cpk, ppk) = match (lsl, usl) {
        (Some(l), Some(u)) => {
            let cpu = (u - m) / (3.0 * s_within);
            let cpl = (m - l) / (3.0 * s_within);
            let ppu = (u - m) / (3.0 * s_overall);
            let ppl = (m - l) / (3.0 * s_overall);
            (cpu.min(cpl), ppu.min(ppl))
        }
        (Some(l), None) => ((m - l) / (3.0 * s_within), (m - l) / (3.0 * s_overall)),
        (None, Some(u)) => ((u - m) / (3.0 * s_within), (u - m) / (3.0 * s_overall)),
        (None, None) => unreachable!("checked above"),
    };

    // Boyles (1991) asymmetric-compatible Taguchi Cpm and Ppm
    let (cpm, ppm, resolved_target) = if let (Some(l), Some(u)) = (lsl, usl) {
        let t = target.unwrap_or(0.5 * (l + u));
        let half_width = (u - t).min(t - l);
        let cpm_val = half_width / (3.0 * (s_within.powi(2) + (m - t).powi(2)).sqrt());
        let ppm_val = half_width / (3.0 * (s_overall.powi(2) + (m - t).powi(2)).sqrt());
        (Some(cpm_val), Some(ppm_val), Some(t))
    } else {
        (None, None, target)
    };

    // PPM out-of-spec estimates using overall normal distribution
    let norm = Normal::new(m, s_overall).map_err(|e| {
        StatError::Numerical(format!("failed to construct normal distribution: {e}"))
    })?;

    let ppm_lcl = if let Some(l) = lsl {
        norm.cdf(l) * 1_000_000.0
    } else {
        0.0
    };

    let ppm_usl = if let Some(u) = usl {
        norm.sf(u) * 1_000_000.0
    } else {
        0.0
    };

    let ppm_total = ppm_lcl + ppm_usl;

    // Skewness and normality warning
    let skew = skewness(data)?;
    let normality_warning = skew.abs() > 1.0;

    Ok(CapabilityResult {
        cp,
        cpk,
        cpm,
        pp,
        ppk,
        ppm,
        ppm_lcl,
        ppm_usl,
        ppm_total,
        target: resolved_target,
        estimator,
        within_sigma: s_within,
        overall_sigma: s_overall,
        mean: m,
        skewness: skew,
        normality_warning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capability_calculation_success() {
        // Let's create a dataset of 10 values, subgroup size = 2
        // Subgroups: [2.0, 3.0] (r=1.0), [4.0, 5.0] (r=1.0), [6.0, 7.0] (r=1.0), [8.0, 9.0] (r=1.0), [10.0, 11.0] (r=1.0)
        // Mean range R-bar = 1.0
        // d2 for n=2 is 1.128 -> s_within = 1.0 / 1.128 = 0.8865257
        let data = vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        // overall mean = 6.5
        // overall std_dev = sqrt( variance(data) ) = 3.02765
        let res = calculate_capability(&data, 2, Some(0.0), Some(13.0), None).unwrap();

        assert!(res.cp.is_some());
        let cp = res.cp.unwrap();
        // Cp = (13 - 0) / (6 * 0.8865257) = 13 / 5.319154 = 2.4439977
        assert!((cp - 2.4439977).abs() < 1e-5);

        // Cpk = min( (13-6.5)/(3*s_within), (6.5-0)/(3*s_within) ) = 6.5 / (3 * 0.8865257) = 6.5 / 2.659577 = 2.4439977
        assert!((res.cpk - 2.4439977).abs() < 1e-5);

        assert!(res.pp.is_some());
        let pp = res.pp.unwrap();
        // Pp = 13 / (6 * 3.02765) = 13 / 18.1659 = 0.7156
        assert!((pp - 0.7156).abs() < 1e-3);

        // Ppk = 6.5 / (3 * 3.02765) = 0.7156
        assert!((res.ppk - 0.7156).abs() < 1e-3);

        // Skewness of symmetric uniform-like data is 0.0
        assert!(res.skewness.abs() < 1e-9);
        assert!(!res.normality_warning);
    }

    #[test]
    fn capability_supports_imr_estimator_and_taguchi_cpm() {
        let data = vec![9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 10.1]; // prime length 7!
        let res = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::MovingRange { span: 2 },
            Some(9.5),
            Some(10.5),
            Some(10.0),
        )
        .unwrap();
        assert!(res.cpm.is_some());
        assert!(res.ppm.is_some());
        assert_eq!(res.target, Some(10.0));
        assert!(res.cpk > 0.5);
    }

    #[test]
    fn capability_boyles_asymmetric_cpm_and_default_target() {
        let data = vec![9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 10.1, 9.95];
        // Default target when target=None with both LSL and USL -> midpoint 10.0
        let sym = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::MovingRange { span: 2 },
            Some(9.5),
            Some(10.5),
            None,
        )
        .unwrap();
        assert_eq!(sym.target, Some(10.0));
        let expected_cpm =
            0.5 / (3.0 * (sym.within_sigma.powi(2) + (sym.mean - 10.0).powi(2)).sqrt());
        let expected_ppm =
            0.5 / (3.0 * (sym.overall_sigma.powi(2) + (sym.mean - 10.0).powi(2)).sqrt());
        assert!((sym.cpm.unwrap() - expected_cpm).abs() < 1e-12);
        assert!((sym.ppm.unwrap() - expected_ppm).abs() < 1e-12);

        // Asymmetric target T = 9.8 -> min(10.5 - 9.8, 9.8 - 9.5) = 0.3
        let asym = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::MovingRange { span: 2 },
            Some(9.5),
            Some(10.5),
            Some(9.8),
        )
        .unwrap();
        let expected_asym_cpm =
            0.3 / (3.0 * (asym.within_sigma.powi(2) + (asym.mean - 9.8).powi(2)).sqrt());
        assert!((asym.cpm.unwrap() - expected_asym_cpm).abs() < 1e-12);

        // One-sided spec -> cpm and ppm are None
        let one_sided = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::MovingRange { span: 2 },
            Some(9.5),
            None,
            None,
        )
        .unwrap();
        assert!(one_sided.cpm.is_none());
        assert!(one_sided.ppm.is_none());
        assert!(one_sided.target.is_none());

        // Target outside (LSL, USL) must fail
        assert!(matches!(
            calculate_capability_with_estimator(
                &data,
                WithinSigmaEstimator::MovingRange { span: 2 },
                Some(9.5),
                Some(10.5),
                Some(10.5),
            ),
            Err(StatError::InvalidParameter(_))
        ));
    }

    #[test]
    fn capability_xbars_explicit_and_extreme_tail_sf() {
        let data = vec![
            10.0, 10.2, 9.8, 10.1, // sg 0
            10.1, 9.9, 10.0, 10.2, // sg 1
            9.9, 10.1, 10.0, 10.0, // sg 2
        ];
        // c4(4) from scipy.special.gammaln = 0.9213177319235613
        let c4_4 = c4_constant(4).unwrap();
        assert!((c4_4 - 0.9213177319235613).abs() < 1e-12, "c4_4={c4_4}");

        let xbars = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::XbarS { subgroup_size: 4 },
            Some(9.0),
            Some(11.0),
            Some(10.0),
        )
        .unwrap();
        let s0 = std_dev(&data[0..4]).unwrap();
        let s1 = std_dev(&data[4..8]).unwrap();
        let s2 = std_dev(&data[8..12]).unwrap();
        let expected_within = ((s0 + s1 + s2) / 3.0) / c4_4;
        assert!((xbars.within_sigma - expected_within).abs() < 1e-12);

        let explicit = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::Explicit(0.25),
            Some(9.0),
            Some(11.0),
            Some(10.0),
        )
        .unwrap();
        assert_eq!(explicit.within_sigma, 0.25);

        // Extreme USL = mean + 8.5 * overall_sigma: 1 - cdf would be 0.0, sf gives ~9.479534822e-12
        let usl_extreme = explicit.mean + 8.5 * explicit.overall_sigma;
        let tail_res = calculate_capability_with_estimator(
            &data,
            WithinSigmaEstimator::Explicit(0.25),
            None,
            Some(usl_extreme),
            None,
        )
        .unwrap();
        let expected_ppm = 9.47953482220325e-12;
        assert!(tail_res.ppm_usl > 0.0);
        assert!(
            ((tail_res.ppm_usl - expected_ppm) / expected_ppm).abs() < 1e-6,
            "ppm_usl={}",
            tail_res.ppm_usl
        );
    }
}
