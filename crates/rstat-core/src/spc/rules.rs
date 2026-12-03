/// Identifies whether an SPC violation occurred on the center chart (`Xbar`, `I`)
/// or the dispersion chart (`R`, `MR`, `S`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartSide {
    Center,
    Dispersion,
}

impl ChartSide {
    fn label(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Dispersion => "dispersion",
        }
    }
}

/// Machine-readable SPC Nelson rule violation code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViolationCode {
    Rule1BeyondUcl,
    Rule1BelowLcl,
    Rule2RunAboveCenter,
    Rule2RunBelowCenter,
    Rule3TrendIncreasing,
    Rule3TrendDecreasing,
    Rule4Alternating,
    Rule5TwoOfThreeZoneA,
    Rule6FourOfFiveZoneB,
    Rule7FifteenZoneC,
    Rule8EightOutsideZoneC,
    EwmaOutOfControl,
    CusumUpperSignal,
    CusumLowerSignal,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct SpcViolation {
    pub rule_id: u8,
    pub code: ViolationCode,
    pub side: ChartSide,
    pub subgroup_index: usize,
    pub description: String,
}

pub fn check_rules(means: &[f64], lcl: f64, ucl: f64, center: f64) -> Vec<SpcViolation> {
    check_rules_for_side(means, lcl, ucl, center, ChartSide::Center)
}

/// Evaluates Nelson-style rules 1–4 for either a center or dispersion control chart series.
pub fn check_rules_for_side(
    values: &[f64],
    lcl: f64,
    ucl: f64,
    center: f64,
    side: ChartSide,
) -> Vec<SpcViolation> {
    let mut violations = Vec::new();
    let side_label = side.label();
    // Dispersion charts (R, MR, S) have a physical lower bound of zero; when LCL <= 0,
    // Rule 1 must not trigger on the lower tail.
    let check_lower_limit = side == ChartSide::Center || lcl > 0.0;

    for i in 0..values.len() {
        // Rule 1: 1 point beyond 3-sigma control limits
        if values[i] > ucl {
            violations.push(SpcViolation {
                rule_id: 1,
                code: ViolationCode::Rule1BeyondUcl,
                side,
                subgroup_index: i,
                description: format!(
                    "Rule 1 violation ({side_label}): point ({:.6}) exceeds UCL ({:.6})",
                    values[i], ucl
                ),
            });
        } else if check_lower_limit && values[i] < lcl {
            violations.push(SpcViolation {
                rule_id: 1,
                code: ViolationCode::Rule1BelowLcl,
                side,
                subgroup_index: i,
                description: format!(
                    "Rule 1 violation ({side_label}): point ({:.6}) is below LCL ({:.6})",
                    values[i], lcl
                ),
            });
        }

        // Rule 2: 9 consecutive points on one side of center line
        if i >= 8 {
            let slice = &values[i - 8..=i];
            let all_above = slice.iter().all(|&x| x > center);
            let all_below = slice.iter().all(|&x| x < center);
            if all_above || all_below {
                let (code, dir) = if all_above {
                    (ViolationCode::Rule2RunAboveCenter, "above")
                } else {
                    (ViolationCode::Rule2RunBelowCenter, "below")
                };
                violations.push(SpcViolation {
                    rule_id: 2,
                    code,
                    side,
                    subgroup_index: i,
                    description: format!(
                        "Rule 2 violation ({side_label}): 9 consecutive points {dir} center line"
                    ),
                });
            }
        }

        // Rule 3: 6 consecutive points strictly increasing or decreasing
        if i >= 5 {
            let slice = &values[i - 5..=i];
            let mut increasing = true;
            let mut decreasing = true;
            for j in 0..5 {
                if slice[j + 1] <= slice[j] {
                    increasing = false;
                }
                if slice[j + 1] >= slice[j] {
                    decreasing = false;
                }
            }
            if increasing || decreasing {
                let (code, dir) = if increasing {
                    (ViolationCode::Rule3TrendIncreasing, "increasing")
                } else {
                    (ViolationCode::Rule3TrendDecreasing, "decreasing")
                };
                violations.push(SpcViolation {
                    rule_id: 3,
                    code,
                    side,
                    subgroup_index: i,
                    description: format!(
                        "Rule 3 violation ({side_label}): 6 consecutive points strictly {dir}"
                    ),
                });
            }
        }

        // Rule 4: 14 consecutive points alternating up and down
        if i >= 13 {
            let mut alternating = true;
            let mut diffs = Vec::with_capacity(13);
            for j in 0..13 {
                let idx = i - 12 + j;
                diffs.push(values[idx] - values[idx - 1]);
            }
            for j in 1..13 {
                if diffs[j] * diffs[j - 1] >= 0.0 {
                    alternating = false;
                    break;
                }
            }
            if alternating {
                violations.push(SpcViolation {
                    rule_id: 4,
                    code: ViolationCode::Rule4Alternating,
                    side,
                    subgroup_index: i,
                    description: format!(
                        "Rule 4 violation ({side_label}): 14 consecutive points alternating up and down"
                    ),
                });
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispersion_rule1_ignores_zero_lcl_but_center_checks_negative_lcl() {
        let disp = check_rules_for_side(&[-0.1, 5.0], 0.0, 4.0, 1.5, ChartSide::Dispersion);
        assert_eq!(disp.len(), 1);
        assert_eq!(disp[0].code, ViolationCode::Rule1BeyondUcl);
        assert_eq!(disp[0].subgroup_index, 1);

        let center = check_rules_for_side(&[-5.0, 0.0], -2.0, 2.0, 0.0, ChartSide::Center);
        assert_eq!(center.len(), 1);
        assert_eq!(center[0].code, ViolationCode::Rule1BelowLcl);
        assert_eq!(center[0].subgroup_index, 0);
    }

    #[test]
    fn rules_2_3_4_trigger_with_structured_codes_and_english_text() {
        // Rule 2: 9 consecutive above center
        let r2 = check_rules_for_side(&[2.0; 9], -10.0, 10.0, 1.0, ChartSide::Center);
        assert!(
            r2.iter()
                .any(|v| v.code == ViolationCode::Rule2RunAboveCenter)
        );

        // Rule 3: 6 strictly increasing
        let r3 = check_rules_for_side(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            -10.0,
            10.0,
            3.5,
            ChartSide::Dispersion,
        );
        assert!(
            r3.iter()
                .any(|v| v.code == ViolationCode::Rule3TrendIncreasing
                    && v.side == ChartSide::Dispersion)
        );

        // Rule 4: 14 alternating
        let alt: Vec<f64> = (0..14)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let r4 = check_rules_for_side(&alt, -10.0, 10.0, 0.0, ChartSide::Center);
        assert!(r4.iter().any(|v| v.code == ViolationCode::Rule4Alternating));
        assert!(r4.iter().all(|v| v.description.is_ascii()));
    }
}
