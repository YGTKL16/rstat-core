use crate::error::StatError;
use crate::spc::rules::{ChartSide, SpcViolation, check_rules_for_side};
use crate::spc::xbar_r::ControlLimits;

/// Exact analytical d2(2) = 2 / sqrt(pi) for span-2 moving ranges of normal observations.
pub const D2_SPAN_2: f64 = std::f64::consts::FRAC_2_SQRT_PI;
/// Exact analytical D4(2) = 1 + 3 * sqrt(pi/2 - 1) for span-2 moving range upper control limit.
pub const D4_SPAN_2: f64 = 3.266_531_919_288_601_3;
const INDIVIDUAL_LIMIT_FACTOR: f64 = 3.0 / D2_SPAN_2;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct IndividualMovingRangeStat {
    pub index: usize,
    pub value: f64,
    pub moving_range: Option<f64>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ImrResult {
    pub points: Vec<IndividualMovingRangeStat>,
    pub individual_limits: ControlLimits,
    pub moving_range_limits: ControlLimits,
    pub mean: f64,
    pub mean_moving_range: f64,
    pub estimated_sigma: f64,
    pub violations: Vec<SpcViolation>,
}

pub fn calculate_imr(data: &[f64]) -> Result<ImrResult, StatError> {
    if data.len() < 2 {
        return Err(StatError::InsufficientData {
            required: 2,
            got: data.len(),
        });
    }

    if let Some(&x) = data.iter().find(|x| !x.is_finite()) {
        return Err(StatError::InvalidParameter(format!(
            "data must be finite: {x}"
        )));
    }

    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let moving_ranges: Vec<f64> = data
        .windows(2)
        .map(|window| (window[1] - window[0]).abs())
        .collect();
    let mean_moving_range = moving_ranges.iter().sum::<f64>() / moving_ranges.len() as f64;
    let estimated_sigma = mean_moving_range / D2_SPAN_2;

    let individual_lcl = mean - INDIVIDUAL_LIMIT_FACTOR * mean_moving_range;
    let individual_ucl = mean + INDIVIDUAL_LIMIT_FACTOR * mean_moving_range;
    let mr_ucl = D4_SPAN_2 * mean_moving_range;

    let mut points = Vec::with_capacity(data.len());
    for (index, &value) in data.iter().enumerate() {
        let moving_range = if index == 0 {
            None
        } else {
            Some((value - data[index - 1]).abs())
        };
        points.push(IndividualMovingRangeStat {
            index,
            value,
            moving_range,
        });
    }

    let mut violations = check_rules_for_side(
        data,
        individual_lcl,
        individual_ucl,
        mean,
        ChartSide::Center,
    );
    let mut mr_violations = check_rules_for_side(
        &moving_ranges,
        0.0,
        mr_ucl,
        mean_moving_range,
        ChartSide::Dispersion,
    );
    for v in &mut mr_violations {
        // moving_ranges[k] corresponds to points[k + 1] since points[0].moving_range is None.
        v.subgroup_index += 1;
    }
    violations.extend(mr_violations);

    Ok(ImrResult {
        points,
        individual_limits: ControlLimits {
            lcl: individual_lcl,
            cl: mean,
            ucl: individual_ucl,
        },
        moving_range_limits: ControlLimits {
            lcl: 0.0,
            cl: mean_moving_range,
            ucl: mr_ucl,
        },
        mean,
        mean_moving_range,
        estimated_sigma,
        violations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_imr_calculation_success() {
        let data = vec![10.0, 12.0, 11.0, 13.0, 12.5];
        let res = calculate_imr(&data).unwrap();

        assert_eq!(res.points.len(), 5);
        assert_eq!(res.points[0].moving_range, None);
        assert_eq!(res.points[1].moving_range, Some(2.0));
        assert!((res.mean - 11.7).abs() < 1e-12);
        assert!((res.mean_moving_range - 1.375).abs() < 1e-12);
        assert!((res.estimated_sigma - (1.375 / D2_SPAN_2)).abs() < 1e-12);
        assert!((res.individual_limits.lcl - (11.7 - (3.0 / D2_SPAN_2) * 1.375)).abs() < 1e-12);
        assert!((res.individual_limits.ucl - (11.7 + (3.0 / D2_SPAN_2) * 1.375)).abs() < 1e-12);
        assert_eq!(res.moving_range_limits.lcl, 0.0);
        assert!((res.moving_range_limits.ucl - D4_SPAN_2 * 1.375).abs() < 1e-12);
    }

    #[test]
    fn test_imr_rejects_non_finite_values() {
        let res = calculate_imr(&[10.0, f64::INFINITY, 11.0]);
        assert!(matches!(res, Err(StatError::InvalidParameter(_))));
    }

    #[test]
    fn test_imr_exact_constants_and_mr_violations() {
        let d2_exact = 2.0 / std::f64::consts::PI.sqrt();
        let d4_exact = 1.0 + 3.0 * (std::f64::consts::FRAC_PI_2 - 1.0).sqrt();
        let data = vec![10.0, 12.0, 11.0, 13.0, 12.5];
        let res = calculate_imr(&data).unwrap();
        assert!((res.estimated_sigma - (1.375 / d2_exact)).abs() < 1e-12);
        assert!((res.moving_range_limits.ucl - d4_exact * 1.375).abs() < 1e-12);

        // Spike in MR at point index 5..6
        let spike_data = vec![10.0, 10.1, 10.0, 10.1, 10.0, 20.0, 10.0, 10.1, 10.0];
        let spike_res = calculate_imr(&spike_data).unwrap();
        let mr_violations: Vec<_> = spike_res
            .violations
            .iter()
            .filter(|v| v.side == crate::spc::rules::ChartSide::Dispersion)
            .collect();
        assert!(
            !mr_violations.is_empty(),
            "expected MR violation: {:?}",
            spike_res.violations
        );
        for v in mr_violations {
            let mr = spike_res.points[v.subgroup_index].moving_range.unwrap();
            assert!(
                mr > spike_res.moving_range_limits.ucl,
                "expected MR at point index {} to exceed UCL",
                v.subgroup_index
            );
        }
    }

    #[test]
    fn test_imr_analytical_constants_match_pi_formulas() {
        assert!((D2_SPAN_2 - 2.0 / std::f64::consts::PI.sqrt()).abs() < 1e-15);
        assert!(
            (D4_SPAN_2 - (1.0 + 3.0 * (std::f64::consts::FRAC_PI_2 - 1.0).sqrt())).abs() < 1e-15
        );
    }
}
