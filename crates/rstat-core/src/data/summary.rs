use crate::error::StatError;
use crate::result::SummaryStats;

fn validate_finite(data: &[f64]) -> Result<(), StatError> {
    if let Some(&x) = data.iter().find(|x| !x.is_finite()) {
        return Err(StatError::InvalidParameter(format!(
            "data must be finite: {x}"
        )));
    }
    Ok(())
}

fn effectively_zero_second_moment(m2: f64, max_abs_deviation: f64) -> bool {
    if max_abs_deviation == 0.0 {
        return true;
    }
    let spread2 = max_abs_deviation * max_abs_deviation;
    m2 <= f64::EPSILON * spread2
}

pub(crate) fn neumaier_sum(iter: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in iter {
        let t = sum + x;
        if t.is_finite() {
            if sum.abs() >= x.abs() {
                comp += (sum - t) + x;
            } else {
                comp += (x - t) + sum;
            }
        } else {
            // Avoid `inf - inf` producing NaN in the compensation term on overflow.
            comp = 0.0;
        }
        sum = t;
    }
    sum + comp
}

pub(crate) fn sterbenz_pair_safe(x: f64, anchor: f64) -> bool {
    anchor != 0.0
        && anchor.is_finite()
        && x != 0.0
        && (x >= 0.0) == (anchor >= 0.0)
        && x.abs() >= 0.5 * anchor.abs()
        && x.abs() <= 2.0 * anchor.abs()
}

fn sterbenz_anchor_safe(data: &[f64], anchor: f64) -> bool {
    anchor != 0.0 && anchor.is_finite() && data.iter().all(|&x| sterbenz_pair_safe(x, anchor))
}

/// Computes `(mean_relative_to_anchor, centered_deviations)` using an anchor shift and Neumaier
/// compensated summation so large constant leading digits do not cause cancellation.
pub(crate) fn shifted_mean_and_deviations(data: &[f64], anchor: f64) -> Option<(f64, Vec<f64>)> {
    if data.is_empty() || !anchor.is_finite() {
        return None;
    }
    let mut shifted = Vec::with_capacity(data.len());
    for &x in data {
        let d = x - anchor;
        if !d.is_finite() {
            return None;
        }
        shifted.push(d);
    }
    let sum_shifted = neumaier_sum(shifted.iter().copied());
    if !sum_shifted.is_finite() {
        return None;
    }
    let mean_shifted = sum_shifted / data.len() as f64;
    for d in &mut shifted {
        *d -= mean_shifted;
    }
    Some((mean_shifted, shifted))
}

/// Computes `(sum_sq - corr).max(0.0)` from already-centered deviations using Neumaier summation.
pub(crate) fn corrected_sum_of_squares(centered: &[f64]) -> Option<f64> {
    if centered.is_empty() {
        return Some(0.0);
    }
    let n_f = centered.len() as f64;
    let sum_d = neumaier_sum(centered.iter().copied());
    let sum_sq = neumaier_sum(centered.iter().map(|&d| d * d));
    let corr = (sum_d * sum_d) / n_f;
    if sum_sq.is_finite() && corr.is_finite() {
        Some((sum_sq - corr).max(0.0))
    } else {
        None
    }
}

fn unshifted_mean(data: &[f64]) -> f64 {
    let n_f = data.len() as f64;
    let s = neumaier_sum(data.iter().copied());
    if s.is_finite() {
        s / n_f
    } else {
        neumaier_sum(data.iter().map(|&x| x / n_f))
    }
}

pub(crate) struct CenteredStats {
    pub(crate) mean: f64,
    pub(crate) centered: Vec<f64>,
    pub(crate) ss: f64,
    pub(crate) sterbenz_shift: Option<(f64, f64)>,
}

/// Computes centered summary statistics using Sterbenz-guarded anchor shifting, falling back
/// to unshifted compensated two-pass and `max(|x_i|)`-scaled two-pass when intermediate terms
/// overflow `f64`.
pub(crate) fn centered_stats_with_shift(data: &[f64]) -> Result<CenteredStats, StatError> {
    if data.is_empty() {
        return Err(StatError::EmptyData);
    }
    validate_finite(data)?;
    let n_f = data.len() as f64;
    let anchor = data[0];
    if sterbenz_anchor_safe(data, anchor)
        && let Some((mean_shifted, centered)) = shifted_mean_and_deviations(data, anchor)
    {
        let m = anchor + mean_shifted;
        if m.is_finite()
            && let Some(ss) = corrected_sum_of_squares(&centered)
        {
            return Ok(CenteredStats {
                mean: m,
                centered,
                ss,
                sterbenz_shift: Some((anchor, mean_shifted)),
            });
        }
    }

    // Unshifted compensated two-pass: handles mixed signs and extreme cancellation.
    let m = unshifted_mean(data);
    let mut centered = Vec::with_capacity(data.len());
    let mut all_centered_finite = true;
    for &x in data {
        let d = x - m;
        if !d.is_finite() {
            all_centered_finite = false;
        }
        centered.push(d);
    }
    if all_centered_finite && let Some(ss) = corrected_sum_of_squares(&centered) {
        return Ok(CenteredStats {
            mean: m,
            centered,
            ss,
            sterbenz_shift: None,
        });
    }

    // Scaled two-pass fallback when `(x - m)` or `sum_sq` overflows `f64`.
    let max_abs = data.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        return Ok(CenteredStats {
            mean: 0.0,
            centered: vec![0.0; data.len()],
            ss: 0.0,
            sterbenz_shift: None,
        });
    }
    let mut scaled: Vec<f64> = data.iter().map(|&x| x / max_abs).collect();
    let mean_scaled = neumaier_sum(scaled.iter().copied()) / n_f;
    for s in &mut scaled {
        *s -= mean_scaled;
    }
    if !all_centered_finite {
        for (c, &s) in centered.iter_mut().zip(scaled.iter()) {
            *c = s * max_abs;
        }
    }
    let ss_scaled = corrected_sum_of_squares(&scaled).unwrap_or(f64::INFINITY);
    let ss = if ss_scaled == 0.0 {
        0.0
    } else {
        (ss_scaled * max_abs) * max_abs
    };
    Ok(CenteredStats {
        mean: m,
        centered,
        ss,
        sterbenz_shift: None,
    })
}

/// Computes the exact sample mean, centered deviations, and sum of squared deviations `(ss)`
/// using Chan-Golub-LeVeque corrected two-pass summation.
pub(crate) fn centered_stats(data: &[f64]) -> Result<(f64, Vec<f64>, f64), StatError> {
    let stats = centered_stats_with_shift(data)?;
    Ok((stats.mean, stats.centered, stats.ss))
}

pub fn mean(data: &[f64]) -> Result<f64, StatError> {
    if data.is_empty() {
        return Err(StatError::EmptyData);
    }
    validate_finite(data)?;
    let anchor = data[0];
    if sterbenz_anchor_safe(data, anchor)
        && let Some((mean_shifted, _)) = shifted_mean_and_deviations(data, anchor)
    {
        let m = anchor + mean_shifted;
        if m.is_finite() {
            return Ok(m);
        }
    }
    Ok(unshifted_mean(data))
}

/// Anchor-shifted compensated two-pass algorithm (scaled two-pass fallback on overflow) —
/// large constant offsets do not lose precision to cancellation.
pub fn variance(data: &[f64]) -> Result<f64, StatError> {
    if data.len() < 2 {
        return Err(StatError::InsufficientData {
            required: 2,
            got: data.len(),
        });
    }
    let (_, _, ss) = centered_stats(data)?;
    Ok(ss / (data.len() - 1) as f64)
}

pub fn std_dev(data: &[f64]) -> Result<f64, StatError> {
    variance(data).map(f64::sqrt)
}

pub fn skewness(data: &[f64]) -> Result<f64, StatError> {
    if data.len() < 3 {
        return Err(StatError::InsufficientData {
            required: 3,
            got: data.len(),
        });
    }
    validate_finite(data)?;
    let m = mean(data)?;
    let mut sum2 = 0.0;
    let mut sum3 = 0.0;
    let mut max_abs_deviation = 0.0_f64;
    for &x in data {
        let diff = x - m;
        max_abs_deviation = max_abs_deviation.max(diff.abs());
        sum2 += diff.powi(2);
        sum3 += diff.powi(3);
    }
    let n = data.len() as f64;
    let m2 = sum2 / n;
    let m3 = sum3 / n;
    if effectively_zero_second_moment(m2, max_abs_deviation) {
        return Err(StatError::Numerical(
            "cannot compute skewness because variance is zero".into(),
        ));
    }
    Ok(m3 / m2.powf(1.5))
}

pub fn kurtosis(data: &[f64]) -> Result<f64, StatError> {
    if data.len() < 3 {
        return Err(StatError::InsufficientData {
            required: 3,
            got: data.len(),
        });
    }
    validate_finite(data)?;
    let m = mean(data)?;
    let mut sum2 = 0.0;
    let mut sum4 = 0.0;
    let mut max_abs_deviation = 0.0_f64;
    for &x in data {
        let diff = x - m;
        max_abs_deviation = max_abs_deviation.max(diff.abs());
        sum2 += diff.powi(2);
        sum4 += diff.powi(4);
    }
    let n = data.len() as f64;
    let m2 = sum2 / n;
    let m4 = sum4 / n;
    if effectively_zero_second_moment(m2, max_abs_deviation) {
        return Err(StatError::Numerical(
            "cannot compute kurtosis because variance is zero".into(),
        ));
    }
    Ok(m4 / m2.powi(2))
}

pub fn quantile(data: &[f64], p: f64) -> Result<f64, StatError> {
    if data.is_empty() {
        return Err(StatError::EmptyData);
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(StatError::InvalidParameter(
            "p must be finite and in [0, 1]".into(),
        ));
    }
    validate_finite(data)?;
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(quantile_sorted(&sorted, p))
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let h = p * (n - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
    }
}

pub fn summary(data: &[f64]) -> Result<SummaryStats, StatError> {
    if data.is_empty() {
        return Err(StatError::EmptyData);
    }
    validate_finite(data)?;
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);

    Ok(SummaryStats {
        n: data.len(),
        mean: mean(data)?,
        std: std_dev(data)?,
        min: sorted[0],
        q1: quantile_sorted(&sorted, 0.25),
        median: quantile_sorted(&sorted, 0.50),
        q3: quantile_sorted(&sorted, 0.75),
        max: *sorted.last().unwrap(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Referans: scipy.stats - elle hesaplanmış değerler
    const DATA: &[f64] = &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];

    #[test]
    fn test_mean() {
        let m = mean(DATA).unwrap();
        assert!((m - 5.0).abs() < 1e-10, "mean={m}");
    }

    #[test]
    fn test_variance() {
        // scipy: np.var([2,4,4,4,5,5,7,9], ddof=1) = 4.571428...
        let v = variance(DATA).unwrap();
        assert!((v - 4.571428571428571).abs() < 1e-10, "var={v}");
    }

    #[test]
    fn test_std() {
        let s = std_dev(DATA).unwrap();
        assert!((s - 2.138089935299395).abs() < 1e-10, "std={s}");
    }

    #[test]
    fn test_median() {
        let m = quantile(DATA, 0.5).unwrap();
        assert!((m - 4.5).abs() < 1e-10, "median={m}");
    }

    #[test]
    fn test_empty_mean() {
        assert!(matches!(mean(&[]), Err(StatError::EmptyData)));
    }

    #[test]
    fn test_single_variance() {
        assert!(matches!(
            variance(&[1.0]),
            Err(StatError::InsufficientData { .. })
        ));
    }

    #[test]
    fn test_skewness() {
        let s = skewness(DATA).unwrap();
        assert!((s - 0.65625).abs() < 1e-10, "skewness={s}");
    }

    #[test]
    fn test_kurtosis() {
        let k = kurtosis(DATA).unwrap();
        assert!((k - 2.78125).abs() < 1e-10, "kurtosis={k}");
    }

    #[test]
    fn test_moment_shape_rejects_constant_data() {
        let data = [1.0, 1.0, 1.0];
        assert!(matches!(skewness(&data), Err(StatError::Numerical(_))));
        assert!(matches!(kurtosis(&data), Err(StatError::Numerical(_))));
    }

    #[test]
    fn test_moment_shape_preserves_large_mean_small_spread() {
        let data = [1e8, 1e8 + 1.0, 1e8 + 2.0];
        let s = skewness(&data).unwrap();
        let k = kurtosis(&data).unwrap();
        assert!(s.abs() < 1e-12, "skewness={s}");
        assert!((k - 1.5).abs() < 1e-12, "kurtosis={k}");
    }

    #[test]
    fn test_quantile_rejects_invalid_p() {
        assert!(matches!(
            quantile(DATA, f64::NAN),
            Err(StatError::InvalidParameter(_))
        ));
        assert!(matches!(
            quantile(DATA, 1.5),
            Err(StatError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_rejects_non_finite_data() {
        let data = [1.0, f64::INFINITY, 3.0];
        assert!(matches!(mean(&data), Err(StatError::InvalidParameter(_))));
        assert!(matches!(
            quantile(&data, 0.5),
            Err(StatError::InvalidParameter(_))
        ));
        assert!(matches!(
            summary(&data),
            Err(StatError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_mean_handles_extreme_spread_without_overflow() {
        let data = [1e308, -1e308, 0.0];
        let m = mean(&data).unwrap();
        assert!(m.abs() < 1e293, "mean={m}");
    }

    #[test]
    fn test_mean_handles_extreme_cancellation() {
        let data = [1e20, -1e20, 1.0];
        let m = mean(&data).unwrap();
        assert!((m - 1.0 / 3.0).abs() < 1e-12, "mean={m}");

        let reordered = [1.0, 1e20, -1e20];
        let m2 = mean(&reordered).unwrap();
        assert!((m2 - 1.0 / 3.0).abs() < 1e-12, "mean2={m2}");

        let (cm, _, ss) = centered_stats(&data).unwrap();
        assert!((cm - 1.0 / 3.0).abs() < 1e-12, "centered_mean={cm}");
        assert!(
            ss.is_finite() && (ss - 2e40).abs() / 2e40 < 1e-12,
            "ss={ss}"
        );

        let same_large = [1e308, 1e308];
        let m_same = mean(&same_large).unwrap();
        assert_eq!(m_same, 1e308);
        assert_eq!(variance(&same_large).unwrap(), 0.0);

        let cancel_overflow = [1e308, 1e308, -1e308];
        let m_co = mean(&cancel_overflow).unwrap();
        assert!(
            (m_co - 1e308 / 3.0).abs() / (1e308 / 3.0) < 1e-12,
            "m_co={m_co}"
        );
    }

    #[test]
    fn test_variance_extreme_spread_never_returns_zero() {
        let d1 = [1e308, -1e308, 0.0];
        let v1 = variance(&d1).unwrap();
        assert!(v1.is_infinite() && v1.is_sign_positive(), "v1={v1}");
        let s1 = std_dev(&d1).unwrap();
        assert!(s1.is_infinite() && s1.is_sign_positive(), "s1={s1}");

        let d2 = [1e308, -1e308];
        let v2 = variance(&d2).unwrap();
        assert!(v2.is_infinite() && v2.is_sign_positive(), "v2={v2}");

        let d3 = [1.5e308, -1.5e308, -1.5e308, -1.5e308];
        let v3 = variance(&d3).unwrap();
        assert!(v3.is_infinite() && v3.is_sign_positive(), "v3={v3}");
    }
}
