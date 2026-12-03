use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::data::summary::{kurtosis, skewness};
use crate::error::StatError;

const AD_TAIL_CROSSOVER: f64 = 2.0;
const AD_STEPHENS_OVERFLOW_CAP: f64 = 150.0;
const SHAPIRO_MAX_N: usize = 5000;

/// Statistical test variant used to evaluate univariate normality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NormalityTestKind {
    /// Anderson-Darling test (`A^2`, Stephens finite-sample `A*^2`, D'Agostino-Stephens `p`-value).
    AndersonDarling,
    /// Shapiro-Wilk test (Royston Algorithm AS R94, `3 <= n <= 5000`).
    ShapiroWilk,
    /// Jarque-Bera skewness-kurtosis test (`chi^2` with 2 degrees of freedom).
    JarqueBera,
}

impl NormalityTestKind {
    /// Returns the canonical snake_case identifier for this normality test.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AndersonDarling => "anderson_darling",
            Self::ShapiroWilk => "shapiro_wilk",
            Self::JarqueBera => "jarque_bera",
        }
    }
}

/// Output of a univariate normality hypothesis test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalityResult {
    /// Normality test variant that produced this result.
    pub test: NormalityTestKind,
    /// Sample size `n`.
    pub n: usize,
    /// Primary test statistic (`A^2` for Anderson-Darling, `W` for Shapiro-Wilk, `JB` for Jarque-Bera).
    pub statistic: f64,
    /// Finite-sample modified statistic (`A*^2` for Anderson-Darling; `None` for other tests).
    pub modified_statistic: Option<f64>,
    /// Normality p-value in `[0.0, 1.0]`.
    pub p_value: f64,
    /// Significance level `alpha` in `(0.0, 1.0)`.
    pub alpha: f64,
    /// `true` when `p_value >= alpha` (fail to reject normality at `alpha`).
    pub is_normal: bool,
}

fn validate_normality_inputs(
    data: &[f64],
    alpha: f64,
    max_n: Option<usize>,
    test_name: &str,
) -> Result<(), StatError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(StatError::InvalidParameter(format!(
            "alpha must be finite and in (0, 1): {alpha}"
        )));
    }
    if data.len() < 3 {
        return Err(StatError::InsufficientData {
            required: 3,
            got: data.len(),
        });
    }
    if let Some(limit) = max_n
        && data.len() > limit
    {
        return Err(StatError::InvalidParameter(format!(
            "{test_name} supports n <= {limit}, got {}; use Anderson-Darling or Jarque-Bera for larger samples",
            data.len()
        )));
    }
    if let Some(&x) = data.iter().find(|x| !x.is_finite()) {
        return Err(StatError::InvalidParameter(format!(
            "data must be finite: {x}"
        )));
    }
    Ok(())
}

fn welford_mean_and_m2(data: &[f64]) -> (f64, f64) {
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (i, &x) in data.iter().enumerate() {
        let delta = x - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (x - mean);
    }
    (mean, m2)
}

fn standard_normal() -> Result<Normal, StatError> {
    Normal::new(0.0, 1.0)
        .map_err(|e| StatError::Numerical(format!("failed to construct standard normal: {e}")))
}

/// Evaluates `ln(Phi(-x))` for `x >= 2.0` using Laplace's continued fraction for Mills' ratio
/// so extreme-tail z-scores achieve full `f64` precision and never underflow to `ln(0)` or `NaN`.
fn lower_tail_log_norm_cdf_cf(x: f64) -> f64 {
    let terms = if x < 5.0 { 120 } else { 45 };
    let mut cf = 0.0_f64;
    for k in (1..=terms).rev() {
        cf = (k as f64) / (x + cf);
    }
    let mills = 1.0 / (x + cf);
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    -0.5 * x * x - half_ln_2pi + mills.ln()
}

/// Evaluates `erf(y)` for `0 <= y <= sqrt(2)` via positive-term Maclaurin series to full `f64` precision.
fn erf_maclaurin_nonneg(y: f64) -> f64 {
    let two_y2 = 2.0 * y * y;
    let mut term = y;
    let mut total = term;
    for k in 1..100 {
        term *= two_y2 / ((2 * k + 1) as f64);
        total += term;
        if term <= 1e-18 * total {
            break;
        }
    }
    (std::f64::consts::FRAC_2_SQRT_PI * (-y * y).exp() * total).clamp(0.0, 1.0)
}

/// Evaluates `ln(Phi(z))` to ~15-16 digits across `(-inf, +inf)` without `statrs` ~1e-11 erf truncation
/// or extreme-tail `ln(0)` / `1 - Phi(z)` cancellation.
fn log_norm_cdf(z: f64) -> f64 {
    if z < -AD_TAIL_CROSSOVER {
        lower_tail_log_norm_cdf_cf(-z)
    } else if z > AD_TAIL_CROSSOVER {
        (-lower_tail_log_norm_cdf_cf(z).exp()).ln_1p()
    } else {
        let erf_abs = erf_maclaurin_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2);
        let ln_half = -std::f64::consts::LN_2;
        if z >= 0.0 {
            ln_half + erf_abs.ln_1p()
        } else {
            ln_half + (-erf_abs).ln_1p()
        }
    }
}

/// Sorts `data` ascending and returns `(shifted_sorted, shifted_mean, m2)` centered around `sorted[n / 2]`
/// to prevent catastrophic cancellation when large offsets accompany small variance.
fn sort_and_center(data: &[f64], test_name: &str) -> Result<(Vec<f64>, f64, f64), StatError> {
    let n = data.len();
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);

    if sorted[n - 1] <= sorted[0] {
        return Err(StatError::Numerical(format!(
            "cannot compute {test_name} because data variance is zero (constant values)"
        )));
    }

    let anchor = sorted[n / 2];
    let shifted: Vec<f64> = sorted.iter().map(|&x| x - anchor).collect();
    if shifted.iter().any(|x| !x.is_finite()) {
        return Err(StatError::Numerical(format!(
            "cannot compute {test_name} because data spread overflows f64"
        )));
    }

    let (shifted_mean, m2) = welford_mean_and_m2(&shifted);
    let max_abs_dev = (shifted[n - 1] - shifted_mean)
        .abs()
        .max((shifted[0] - shifted_mean).abs());
    if !m2.is_finite()
        || m2 <= 0.0
        || max_abs_dev == 0.0
        || m2 <= f64::EPSILON * max_abs_dev * max_abs_dev
    {
        return Err(StatError::Numerical(format!(
            "cannot compute {test_name} because data variance is zero or non-finite"
        )));
    }

    Ok((shifted, shifted_mean, m2))
}

fn horner_u5(u: f64, coeffs: [f64; 5]) -> f64 {
    u * (coeffs[0] + u * (coeffs[1] + u * (coeffs[2] + u * (coeffs[3] + u * coeffs[4]))))
}

/// D'Agostino-Stephens (1986) piecewise p-value for Stephens modified `A*^2`.
/// Clamps `A*^2 > 150.0` to `0.0` because the quadratic `+0.0186*(A*^2)^2` turns upward above ~153.47.
fn dagostino_stephens_pvalue(a_star_sq: f64) -> f64 {
    if a_star_sq > AD_STEPHENS_OVERFLOW_CAP {
        return 0.0;
    }
    let p = if a_star_sq <= 0.20 {
        1.0 - (-13.436 + 101.14 * a_star_sq - 223.73 * a_star_sq * a_star_sq).exp()
    } else if a_star_sq <= 0.34 {
        1.0 - (-8.318 + 42.796 * a_star_sq - 59.938 * a_star_sq * a_star_sq).exp()
    } else if a_star_sq < 0.60 {
        (0.9177 - 4.279 * a_star_sq - 1.38 * a_star_sq * a_star_sq).exp()
    } else {
        (1.2937 - 5.709 * a_star_sq + 0.0186 * a_star_sq * a_star_sq).exp()
    };
    p.clamp(0.0, 1.0)
}

/// Anderson-Darling normality test (`A^2`, Stephens `A*^2`, D'Agostino-Stephens `p`-value).
///
/// Supports `n >= 3` without an upper sample-size limit (`n >= 8` recommended for reliable tail checks).
pub fn anderson_darling(data: &[f64], alpha: f64) -> Result<NormalityResult, StatError> {
    validate_normality_inputs(data, alpha, None, "Anderson-Darling")?;

    let n = data.len();
    let nf = n as f64;
    let (shifted, shifted_mean, m2) = sort_and_center(data, "Anderson-Darling")?;
    let s = (m2 / (nf - 1.0)).sqrt();
    if !s.is_finite() || s <= 0.0 {
        return Err(StatError::Numerical(
            "cannot compute Anderson-Darling because standard deviation is zero or non-finite"
                .into(),
        ));
    }

    let z: Vec<f64> = shifted.iter().map(|&x| (x - shifted_mean) / s).collect();

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for i in 0..n {
        let coeff = (2 * i + 1) as f64;
        // ln(1 - Phi(z_{n-1-i})) = ln(Phi(-z_{n-1-i}))
        let y = coeff * (log_norm_cdf(z[i]) + log_norm_cdf(-z[n - 1 - i])) - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }

    let a2 = -nf - sum / nf;
    if !a2.is_finite() {
        return Err(StatError::Numerical(
            "Anderson-Darling statistic overflowed f64".into(),
        ));
    }

    // Stephens (1986) finite-sample modification for Case 3 (unknown mean and variance).
    let a_star_sq = a2 * (1.0 + 0.75 / nf + 2.25 / (nf * nf));
    let p_value = dagostino_stephens_pvalue(a_star_sq);

    Ok(NormalityResult {
        test: NormalityTestKind::AndersonDarling,
        n,
        statistic: a2,
        modified_statistic: Some(a_star_sq),
        p_value,
        alpha,
        is_normal: p_value >= alpha,
    })
}

/// Shapiro-Wilk normality test using Royston Algorithm AS R94 (`3 <= n <= 5000`).
pub fn shapiro_wilk(data: &[f64], alpha: f64) -> Result<NormalityResult, StatError> {
    validate_normality_inputs(data, alpha, Some(SHAPIRO_MAX_N), "Shapiro-Wilk")?;

    let n = data.len();
    let nf = n as f64;
    let (shifted, shifted_mean, m2) = sort_and_center(data, "Shapiro-Wilk")?;
    let centered: Vec<f64> = shifted.iter().map(|&x| x - shifted_mean).collect();

    let norm = standard_normal()?;

    let (w, p_value) = if n == 3 {
        let a1 = -std::f64::consts::FRAC_1_SQRT_2;
        let a3 = std::f64::consts::FRAC_1_SQRT_2;
        let num = (a1 * centered[0] + a3 * centered[2]).powi(2);
        let w = (num / m2).clamp(0.75, 1.0);
        let p = (6.0 / std::f64::consts::PI
            * (w.sqrt().min(1.0).asin() - (0.75_f64).sqrt().asin()))
        .clamp(0.0, 1.0);
        (w, p)
    } else {
        // Blom normal order statistic approximations (antisymmetric around 0).
        let mut m = vec![0.0_f64; n];
        for i in 0..(n / 2) {
            let p = ((i + 1) as f64 - 0.375) / (nf + 0.25);
            let val = norm.inverse_cdf(p);
            m[i] = val;
            m[n - 1 - i] = -val;
        }

        let sum_m_sq: f64 = m.iter().map(|&v| v * v).sum();
        let inv_sqrt_sm = 1.0 / sum_m_sq.sqrt();
        let u = 1.0 / nf.sqrt();

        let c_n = m[n - 1] * inv_sqrt_sm;
        let a_n = c_n + horner_u5(u, [0.221157, -0.147981, -2.071190, 4.434685, -2.706056]);

        let mut a = vec![0.0_f64; n];
        if n <= 5 {
            let phi = (sum_m_sq - 2.0 * m[n - 1].powi(2)) / (1.0 - 2.0 * a_n * a_n);
            let scale = 1.0 / phi.sqrt();
            for i in 1..(n - 1) {
                a[i] = m[i] * scale;
            }
        } else {
            let c_nm1 = m[n - 2] * inv_sqrt_sm;
            let a_nm1 = c_nm1 + horner_u5(u, [0.042981, -0.293762, -1.752461, 5.682633, -3.582633]);
            let phi = (sum_m_sq - 2.0 * m[n - 1].powi(2) - 2.0 * m[n - 2].powi(2))
                / (1.0 - 2.0 * a_n * a_n - 2.0 * a_nm1 * a_nm1);
            let scale = 1.0 / phi.sqrt();
            for i in 2..(n - 2) {
                a[i] = m[i] * scale;
            }
            a[1] = -a_nm1;
            a[n - 2] = a_nm1;
        }
        a[0] = -a_n;
        a[n - 1] = a_n;

        let num = a
            .iter()
            .zip(centered.iter())
            .map(|(&ai, &xi)| ai * xi)
            .sum::<f64>()
            .powi(2);
        let w = (num / m2).clamp(0.0, 1.0);

        let p = if w >= 1.0 - 1e-15 {
            1.0
        } else if n <= 11 {
            let gamma = 0.459 * nf - 2.273;
            let log_1mw = (1.0 - w).max(1e-16).ln();
            if log_1mw >= gamma {
                0.0
            } else {
                let w_norm = -(gamma - log_1mw).ln();
                let mu = 0.5440 + nf * (-0.39978 + nf * (0.025054 - 0.0006714 * nf));
                let sigma = (1.3822 + nf * (-0.77857 + nf * (0.062767 - 0.0020322 * nf))).exp();
                log_norm_cdf(-(w_norm - mu) / sigma).exp().clamp(0.0, 1.0)
            }
        } else {
            let nu = nf.ln();
            let w_norm = (1.0 - w).max(1e-16).ln();
            let mu = -1.5861 + nu * (-0.31082 + nu * (-0.083751 + 0.0038915 * nu));
            let sigma = (-0.4803 + nu * (-0.082676 + 0.0030302 * nu)).exp();
            log_norm_cdf(-(w_norm - mu) / sigma).exp().clamp(0.0, 1.0)
        };

        (w, p)
    };

    Ok(NormalityResult {
        test: NormalityTestKind::ShapiroWilk,
        n,
        statistic: w,
        modified_statistic: None,
        p_value,
        alpha,
        is_normal: p_value >= alpha,
    })
}

/// Jarque-Bera normality test using sample skewness and kurtosis (`chi^2` with `df = 2`).
///
/// Recommended for large sample streams (`n > 5000`) or within-group centered residuals.
pub fn jarque_bera(data: &[f64], alpha: f64) -> Result<NormalityResult, StatError> {
    validate_normality_inputs(data, alpha, None, "Jarque-Bera")?;

    let first = data[0];
    if data.iter().all(|&x| x == first) {
        return Err(StatError::Numerical(
            "cannot compute Jarque-Bera test because variance is zero (constant values)".into(),
        ));
    }

    // Shift by first value so large-offset samples keep full precision in skewness/kurtosis.
    let shifted: Vec<f64> = data.iter().map(|&x| x - first).collect();
    if shifted.iter().any(|x| !x.is_finite()) {
        return Err(StatError::Numerical(
            "cannot compute Jarque-Bera test because data spread overflows f64".into(),
        ));
    }

    let n = data.len();
    let s = skewness(&shifted)?;
    let k = kurtosis(&shifted)?;
    if !s.is_finite() || !k.is_finite() {
        return Err(StatError::Numerical(
            "cannot compute Jarque-Bera test because higher moments overflowed f64".into(),
        ));
    }

    let jb_stat = (n as f64 / 6.0) * (s.powi(2) + (k - 3.0).powi(2) / 4.0);
    if !jb_stat.is_finite() {
        return Err(StatError::Numerical(
            "Jarque-Bera statistic overflowed f64".into(),
        ));
    }

    // The chi-squared distribution with 2 degrees of freedom has survival
    // function exactly exp(-x/2); using it directly avoids the underflow of
    // 1 - cdf(x), which rounds tiny p-values to 0.0 for large JB statistics.
    let p_value = (-jb_stat / 2.0).exp().clamp(0.0, 1.0);

    Ok(NormalityResult {
        test: NormalityTestKind::JarqueBera,
        n,
        statistic: jb_stat,
        modified_statistic: None,
        p_value,
        alpha,
        is_normal: p_value >= alpha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn irwin_hall_normal(seed: u64, n: usize) -> Vec<f64> {
        let mut state = seed;
        let scale = 1.0 / ((1u64 << 53) as f64);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut total = 0.0;
            for _ in 0..12 {
                let z = splitmix64(&mut state);
                total += ((z >> 11) as f64) * scale;
            }
            out.push(total - 6.0);
        }
        out
    }

    fn gen_skewed(seed: u64, n: usize) -> Vec<f64> {
        let mut state = seed;
        let scale = 1.0 / ((1u64 << 53) as f64);
        (0..n)
            .map(|_| {
                let z = splitmix64(&mut state);
                (((z >> 11) as f64) * scale).powi(4)
            })
            .collect()
    }

    fn gen_bimodal(seed: u64, n_half: usize) -> Vec<f64> {
        let mut out: Vec<f64> = irwin_hall_normal(seed, n_half)
            .into_iter()
            .map(|v| -3.0 + 0.4 * v)
            .collect();
        out.extend(
            irwin_hall_normal(seed + 1, n_half)
                .into_iter()
                .map(|v| 3.0 + 0.4 * v),
        );
        out
    }

    fn gen_heavy_tailed(seed: u64, n: usize) -> Vec<f64> {
        let z1 = irwin_hall_normal(seed, n);
        let z2 = irwin_hall_normal(seed + 1000, n);
        z1.into_iter()
            .zip(z2)
            .map(|(a, b)| a / (0.1 + b.abs()))
            .collect()
    }

    #[test]
    fn anderson_darling_handles_extreme_outlier_without_overflow() {
        let mut data = vec![10.0, 10.1, 9.9, 10.05, 9.95, 10.02, 9.98, 10.01, 9.99, 10.0];
        data.push(10_000.0);
        let res = anderson_darling(&data, 0.05).unwrap();
        assert_eq!(res.test, NormalityTestKind::AndersonDarling);
        assert_eq!(res.n, 11);
        assert!(res.p_value.is_finite() && res.p_value >= 0.0 && res.p_value <= 1.0);
        assert!(!res.is_normal);
        assert!((res.statistic - 3.609230607620118).abs() <= 1e-12);
        assert!((res.modified_statistic.unwrap() - 3.922428304975583).abs() <= 1e-12);
        assert!((res.p_value - 9.139237812371885e-10).abs() <= 1e-12);
    }

    #[test]
    fn anderson_darling_extreme_outlier_1000_hits_stephens_overflow_guard() {
        let mut data = irwin_hall_normal(99004, 999);
        data.push(1_000_000.0);
        let res = anderson_darling(&data, 0.05).unwrap();
        let expected_a2 = 385.9686355988795;
        assert!(
            (res.statistic - expected_a2).abs() <= 1e-12,
            "got={}, expected={expected_a2}, diff={}",
            res.statistic,
            (res.statistic - expected_a2).abs()
        );
        assert!((res.modified_statistic.unwrap() - 386.25898050500876).abs() <= 1e-12);
        assert_eq!(res.p_value, 0.0);
        assert!(!res.is_normal);
    }

    #[test]
    fn anderson_darling_matches_scipy_across_sample_sizes_and_shapes() {
        struct AdCase {
            name: &'static str,
            data: Vec<f64>,
            a2: f64,
            a_star_sq: f64,
            p_value: f64,
            is_normal: bool,
        }
        let ad = |name, data, a2, a_star_sq, p_value, is_normal| AdCase {
            name,
            data,
            a2,
            a_star_sq,
            p_value,
            is_normal,
        };
        let cases = vec![
            ad(
                "n3_sym",
                vec![0.0, 1.0, 2.0],
                0.18948805453756634,
                0.2842320818063495,
                0.6307449046068341,
                true,
            ),
            ad(
                "n3_skew",
                vec![0.0, 0.0, 1.0],
                0.48776673589398456,
                0.7316501038409768,
                0.05651022736149325,
                true,
            ),
            ad(
                "n3_general",
                vec![1.0, 2.0, 5.0],
                0.27689750227410714,
                0.4153462534111607,
                0.3336596283366477,
                true,
            ),
            ad(
                "n4",
                vec![-1.5, -0.3, 0.4, 1.6],
                0.15777938733433938,
                0.2095507488034195,
                0.8622113954838759,
                true,
            ),
            ad(
                "n5",
                vec![2.1, 2.5, 2.3, 2.8, 2.0],
                0.19393871074461533,
                0.240484001323323,
                0.7752157789561744,
                true,
            ),
            ad(
                "n6",
                vec![10.1, 10.3, 9.8, 10.0, 10.2, 9.9],
                0.1360624016198777,
                0.16157410192360477,
                0.9468763632061161,
                true,
            ),
            ad(
                "n11",
                irwin_hall_normal(12345 + 11, 11),
                0.3951919732034881,
                0.42948549153932797,
                0.30893630223530416,
                true,
            ),
            ad(
                "n12",
                irwin_hall_normal(12345 + 12, 12),
                0.29997274902825133,
                0.32340812004608344,
                0.5259820395979753,
                true,
            ),
            ad(
                "n30",
                irwin_hall_normal(12345 + 30, 30),
                0.19859312955804853,
                0.20405444062089484,
                0.8751943403232164,
                true,
            ),
            ad(
                "n100",
                irwin_hall_normal(12345 + 100, 100),
                0.3313382233315849,
                0.3338978111068214,
                0.5087793834350559,
                true,
            ),
            ad(
                "n1000",
                irwin_hall_normal(12345 + 1000, 1000),
                0.23282636545911828,
                0.23300150909253492,
                0.7982011055736733,
                true,
            ),
            ad(
                "n5000",
                irwin_hall_normal(12345 + 5000, 5000),
                0.9183922898646415,
                0.9185301313634273,
                0.01955555783823144,
                false,
            ),
            ad(
                "skewed",
                gen_skewed(99001, 120),
                14.492876972142483,
                14.585721965245273,
                1.3083039030309926e-34,
                false,
            ),
            ad(
                "bimodal",
                gen_bimodal(99002, 50),
                11.532468933498208,
                11.621557256009481,
                6.894605264602684e-28,
                false,
            ),
            ad(
                "heavy_tailed",
                gen_heavy_tailed(99003, 120),
                9.321442437315682,
                9.381157927929737,
                1.0309238510513618e-22,
                false,
            ),
        ];

        for case in cases {
            let res = anderson_darling(&case.data, 0.05).unwrap();
            assert_eq!(
                res.test,
                NormalityTestKind::AndersonDarling,
                "{}",
                case.name
            );
            assert_eq!(res.n, case.data.len(), "{}", case.name);
            assert!(
                (res.statistic - case.a2).abs() <= 1e-12,
                "{}: got A2={}, expected={}",
                case.name,
                res.statistic,
                case.a2
            );
            assert!(
                (res.modified_statistic.unwrap() - case.a_star_sq).abs() <= 1e-12,
                "{}: got A*2={:?}, expected={}",
                case.name,
                res.modified_statistic,
                case.a_star_sq
            );
            assert!(
                (res.p_value - case.p_value).abs() <= 1e-12,
                "{}: got p={}, expected={}",
                case.name,
                res.p_value,
                case.p_value
            );
            assert_eq!(res.is_normal, case.is_normal, "{}", case.name);
        }
    }

    #[test]
    fn shapiro_wilk_matches_scipy_as_r94() {
        let cases: Vec<(&str, Vec<f64>, f64, f64, bool)> = vec![
            ("n3_sym", vec![0.0, 1.0, 2.0], 1.0, 1.0, true),
            ("n3_skew", vec![0.0, 0.0, 1.0], 0.75, 0.0, false),
            (
                "n3_general",
                vec![1.0, 2.0, 5.0],
                0.9230769230769231,
                0.4632628749337997,
                true,
            ),
            (
                "n4",
                vec![-1.5, -0.3, 0.4, 1.6],
                0.9997635155537643,
                0.9993886871266903,
                true,
            ),
            (
                "n5",
                vec![2.1, 2.5, 2.3, 2.8, 2.0],
                0.9580215101434172,
                0.7941432291020218,
                true,
            ),
            (
                "n6",
                vec![10.1, 10.3, 9.8, 10.0, 10.2, 9.9],
                0.981889428863108,
                0.9605549608007057,
                true,
            ),
            (
                "n11",
                irwin_hall_normal(12345 + 11, 11),
                0.9183993248822286,
                0.3055330644841004,
                true,
            ),
            (
                "n12",
                irwin_hall_normal(12345 + 12, 12),
                0.9459001467029166,
                0.5780301520606977,
                true,
            ),
            (
                "n30",
                irwin_hall_normal(12345 + 30, 30),
                0.976521912611609,
                0.7274815790032922,
                true,
            ),
            (
                "n100",
                irwin_hall_normal(12345 + 100, 100),
                0.9871243713998643,
                0.4460428982322497,
                true,
            ),
            (
                "n1000",
                irwin_hall_normal(12345 + 1000, 1000),
                0.9980994136668672,
                0.32679564674655714,
                true,
            ),
            (
                "n5000",
                irwin_hall_normal(12345 + 5000, 5000),
                0.9993435830187112,
                0.06541208616305398,
                true,
            ),
            (
                "skewed",
                gen_skewed(99001, 120),
                0.7036399423381932,
                3.034928802652767e-14,
                false,
            ),
            (
                "bimodal",
                gen_bimodal(99002, 50),
                0.7516280354575813,
                1.0339914546721184e-11,
                false,
            ),
            (
                "heavy_tailed",
                gen_heavy_tailed(99003, 120),
                0.7372619150150643,
                2.297285534143137e-13,
                false,
            ),
            (
                "extreme_outlier_11",
                vec![
                    10.0, 10.1, 9.9, 10.05, 9.95, 10.02, 9.98, 10.01, 9.99, 10.0, 10000.0,
                ],
                0.34500681178533193,
                2.2443351139800486e-08,
                false,
            ),
            (
                "extreme_outlier_1000",
                {
                    let mut d = irwin_hall_normal(99004, 999);
                    d.push(1_000_000.0);
                    d
                },
                0.011912013183963129,
                1.8014371093693006e-57,
                false,
            ),
        ];

        for (name, data, exp_w, exp_p, exp_normal) in cases {
            let res = shapiro_wilk(&data, 0.05).unwrap();
            assert_eq!(res.test, NormalityTestKind::ShapiroWilk, "{name}");
            assert_eq!(res.n, data.len(), "{name}");
            assert!(res.modified_statistic.is_none(), "{name}");
            assert!(
                (res.statistic - exp_w).abs() <= 1e-10,
                "{name}: got W={}, expected={exp_w}",
                res.statistic
            );
            assert!(
                (res.p_value - exp_p).abs() <= 1e-7,
                "{name}: got p={}, expected={exp_p}",
                res.p_value
            );
            assert_eq!(res.is_normal, exp_normal, "{name}");
        }
    }

    #[test]
    fn jarque_bera_matches_scipy_across_distributions() {
        let cases: Vec<(&str, Vec<f64>, f64, f64, bool)> = vec![
            (
                "n30",
                irwin_hall_normal(12345 + 30, 30),
                0.5518274374088872,
                0.7588784049485506,
                true,
            ),
            (
                "n100",
                irwin_hall_normal(12345 + 100, 100),
                0.45455723943665527,
                0.7966987753754368,
                true,
            ),
            (
                "n1000",
                irwin_hall_normal(12345 + 1000, 1000),
                2.628180844225338,
                0.2687186326393414,
                true,
            ),
            (
                "skewed",
                gen_skewed(99001, 120),
                62.13086664846787,
                3.224435762842225e-14,
                false,
            ),
            (
                "bimodal",
                gen_bimodal(99002, 50),
                15.512844812536414,
                0.00042798500147971216,
                false,
            ),
            (
                "heavy_tailed",
                gen_heavy_tailed(99003, 120),
                1003.1323091388862,
                1.4879445981012057e-218,
                false,
            ),
            (
                "extreme_outlier_11",
                vec![
                    10.0, 10.1, 9.9, 10.05, 9.95, 10.02, 9.98, 10.01, 9.99, 10.0, 10000.0,
                ],
                31.904583289526858,
                1.1803417393823925e-07,
                false,
            ),
            (
                "extreme_outlier_1000",
                {
                    let mut d = irwin_hall_normal(99004, 999);
                    d.push(1_000_000.0);
                    d
                },
                41417291.3360149,
                0.0,
                false,
            ),
        ];

        for (name, data, exp_jb, exp_p, exp_normal) in cases {
            let res = jarque_bera(&data, 0.05).unwrap();
            assert_eq!(res.test, NormalityTestKind::JarqueBera, "{name}");
            assert_eq!(res.n, data.len(), "{name}");
            assert!(res.modified_statistic.is_none(), "{name}");
            assert!(
                (res.statistic - exp_jb).abs() <= 1e-10 * exp_jb.max(1.0),
                "{name}: got JB={}, expected={exp_jb}",
                res.statistic
            );
            assert!(
                (res.p_value - exp_p).abs() <= 1e-12,
                "{name}: got p={}, expected={exp_p}",
                res.p_value
            );
            assert_eq!(res.is_normal, exp_normal, "{name}");
        }
    }

    #[test]
    fn normality_tests_preserve_large_offset_precision() {
        let base = vec![1.0, 2.0, 5.0, 9.0, 11.0, 15.0];
        let offset: Vec<f64> = base.iter().map(|v| 1e8 + v).collect();

        let ad_base = anderson_darling(&base, 0.05).unwrap();
        let ad_off = anderson_darling(&offset, 0.05).unwrap();
        assert!((ad_base.statistic - ad_off.statistic).abs() < 1e-12);

        let sw_base = shapiro_wilk(&base, 0.05).unwrap();
        let sw_off = shapiro_wilk(&offset, 0.05).unwrap();
        assert!((sw_base.statistic - sw_off.statistic).abs() < 1e-12);
        assert!((sw_base.p_value - sw_off.p_value).abs() < 1e-12);

        let jb_base = jarque_bera(&base, 0.05).unwrap();
        let jb_off = jarque_bera(&offset, 0.05).unwrap();
        assert!((jb_base.statistic - jb_off.statistic).abs() < 1e-12);
        assert!((jb_base.p_value - jb_off.p_value).abs() < 1e-12);
    }

    #[test]
    fn normality_tests_reject_invalid_inputs() {
        let valid = [1.0, 2.0, 3.0, 4.0];
        for bad_alpha in [0.0, -0.05, 1.0, 1.5, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                anderson_darling(&valid, bad_alpha),
                Err(StatError::InvalidParameter(_))
            ));
            assert!(matches!(
                shapiro_wilk(&valid, bad_alpha),
                Err(StatError::InvalidParameter(_))
            ));
            assert!(matches!(
                jarque_bera(&valid, bad_alpha),
                Err(StatError::InvalidParameter(_))
            ));
        }

        for short in [&[][..], &[1.0][..], &[1.0, 2.0][..]] {
            assert!(matches!(
                anderson_darling(short, 0.05),
                Err(StatError::InsufficientData { required: 3, got }) if got == short.len()
            ));
            assert!(matches!(
                shapiro_wilk(short, 0.05),
                Err(StatError::InsufficientData { required: 3, got }) if got == short.len()
            ));
            assert!(matches!(
                jarque_bera(short, 0.05),
                Err(StatError::InsufficientData { required: 3, got }) if got == short.len()
            ));
        }

        let too_large = irwin_hall_normal(1, 5001);
        assert!(matches!(
            shapiro_wilk(&too_large, 0.05),
            Err(StatError::InvalidParameter(_))
        ));
        assert!(anderson_darling(&too_large, 0.05).is_ok());
        assert!(jarque_bera(&too_large, 0.05).is_ok());

        for non_finite in [
            [1.0, f64::NAN, 3.0],
            [1.0, f64::INFINITY, 3.0],
            [1.0, f64::NEG_INFINITY, 3.0],
        ] {
            assert!(matches!(
                anderson_darling(&non_finite, 0.05),
                Err(StatError::InvalidParameter(_))
            ));
            assert!(matches!(
                shapiro_wilk(&non_finite, 0.05),
                Err(StatError::InvalidParameter(_))
            ));
            assert!(matches!(
                jarque_bera(&non_finite, 0.05),
                Err(StatError::InvalidParameter(_))
            ));
        }

        for constant in [vec![5.0, 5.0, 5.0, 5.0], vec![1e12 + 0.3; 5]] {
            assert!(matches!(
                anderson_darling(&constant, 0.05),
                Err(StatError::Numerical(_))
            ));
            assert!(matches!(
                shapiro_wilk(&constant, 0.05),
                Err(StatError::Numerical(_))
            ));
            assert!(matches!(
                jarque_bera(&constant, 0.05),
                Err(StatError::Numerical(_))
            ));
        }
    }

    #[test]
    fn normality_is_normal_respects_alpha_threshold() {
        let data = irwin_hall_normal(12345 + 5000, 5000);
        // AD p ~ 0.0195555...
        let res_05 = anderson_darling(&data, 0.05).unwrap();
        let res_01 = anderson_darling(&data, 0.01).unwrap();
        assert!(!res_05.is_normal);
        assert!(res_01.is_normal);
    }

    #[test]
    fn dagostino_stephens_piecewise_boundaries_and_overflow_clamp() {
        assert_eq!(dagostino_stephens_pvalue(0.0), 1.0 - (-13.436_f64).exp());
        let p_020 = dagostino_stephens_pvalue(0.20);
        assert!((p_020 - (1.0 - (-2.1572_f64).exp())).abs() < 1e-12);
        let p_034 = dagostino_stephens_pvalue(0.34);
        assert!((p_034 - (1.0 - (-0.6961928_f64).exp())).abs() < 1e-12);
        let p_059 = dagostino_stephens_pvalue(0.5999);
        assert!(p_059 > 0.11 && p_059 < 0.12);
        let p_060 = dagostino_stephens_pvalue(0.60);
        assert!(p_060 > 0.11 && p_060 < 0.125);
        assert!(dagostino_stephens_pvalue(150.0) >= 0.0);
        assert!(dagostino_stephens_pvalue(150.0) < 1e-100);
        assert_eq!(dagostino_stephens_pvalue(150.0001), 0.0);
        assert_eq!(dagostino_stephens_pvalue(500.0), 0.0);
    }

    #[test]
    fn normality_rejects_overflowing_spread_and_roundtrips_serde() {
        let huge = [1e308, -1e308, 0.0];
        assert!(matches!(
            anderson_darling(&huge, 0.05),
            Err(StatError::Numerical(_))
        ));
        assert!(matches!(
            shapiro_wilk(&huge, 0.05),
            Err(StatError::Numerical(_))
        ));
        assert!(matches!(
            jarque_bera(&huge, 0.05),
            Err(StatError::Numerical(_))
        ));

        let res = anderson_darling(&[0.0, 1.0, 2.0], 0.05).unwrap();
        assert_eq!(res.test.as_str(), "anderson_darling");
        assert_eq!(NormalityTestKind::ShapiroWilk.as_str(), "shapiro_wilk");
        assert_eq!(NormalityTestKind::JarqueBera.as_str(), "jarque_bera");
        let json = serde_json::to_string(&res).unwrap();
        let parsed: NormalityResult = serde_json::from_str(&json).unwrap();
        assert_eq!(res, parsed);
    }
}
