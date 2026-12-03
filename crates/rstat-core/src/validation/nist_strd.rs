use crate::data::summary;
use crate::preflight::centered_lag_autocorrelation;
use crate::tests_stat::anova;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const NUM_ACC_1_DAT: &str = include_str!("datasets/NumAcc1.dat");
const NUM_ACC_2_DAT: &str = include_str!("datasets/NumAcc2.dat");
const NUM_ACC_3_DAT: &str = include_str!("datasets/NumAcc3.dat");
const NUM_ACC_4_DAT: &str = include_str!("datasets/NumAcc4.dat");
const PI_DIGITS_DAT: &str = include_str!("datasets/PiDigits.dat");
const LOTTERY_DAT: &str = include_str!("datasets/Lottery.dat");
const LEW_DAT: &str = include_str!("datasets/Lew.dat");
const MICHELSO_DAT: &str = include_str!("datasets/Michelso.dat");
const SIRSTV_DAT: &str = include_str!("datasets/SiRstv.dat");
const ATM_WT_AG_DAT: &str = include_str!("datasets/AtmWtAg.dat");

const NIST_HEADER_LINES: usize = 60;

/// Canonical NIST StRD benchmark dataset identifiers covered by the OQ suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NistDatasetId {
    NumAcc1,
    NumAcc2,
    NumAcc3,
    NumAcc4,
    PiDigits,
    Lottery,
    Lew,
    Michelso,
    SiRstv,
    AtmWtAg,
}

impl NistDatasetId {
    /// Returns the canonical NIST StRD dataset name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NumAcc1 => "NumAcc1",
            Self::NumAcc2 => "NumAcc2",
            Self::NumAcc3 => "NumAcc3",
            Self::NumAcc4 => "NumAcc4",
            Self::PiDigits => "PiDigits",
            Self::Lottery => "Lottery",
            Self::Lew => "Lew",
            Self::Michelso => "Michelso",
            Self::SiRstv => "SiRstv",
            Self::AtmWtAg => "AtmWtAg",
        }
    }
}

/// Verification result for a single certified statistic within a NIST StRD dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NistMetricCheck {
    pub metric: String,
    pub computed: f64,
    pub certified: f64,
    pub lre: f64,
    pub required_floor: f64,
    pub passed: bool,
}

/// Verification result for one embedded NIST StRD reference dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NistCaseResult {
    pub dataset: NistDatasetId,
    pub suite: String,
    pub difficulty: String,
    pub observations: usize,
    pub checks: Vec<NistMetricCheck>,
    pub worst_lre: f64,
    pub passed: bool,
}

/// Aggregate operational qualification (OQ) report across all embedded NIST StRD datasets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NistValidationReport {
    pub report_type: String,
    pub standard: String,
    pub min_lre_threshold: f64,
    pub datasets_total: usize,
    pub datasets_passed: usize,
    pub checks_total: usize,
    pub checks_passed: usize,
    pub worst_lre: f64,
    pub overall_passed: bool,
    pub cases: Vec<NistCaseResult>,
}

struct UnivariateReference {
    id: NistDatasetId,
    difficulty: &'static str,
    raw: &'static str,
    expected_n: usize,
    certified_mean: f64,
    mean_floor: f64,
    certified_std: f64,
    std_floor: f64,
    certified_r1: Option<(f64, f64)>,
}

struct AnovaReference {
    id: NistDatasetId,
    difficulty: &'static str,
    raw: &'static str,
    expected_n: usize,
    floor: f64,
    ss_between: f64,
    ms_between: f64,
    ss_error: f64,
    ms_error: f64,
    f_statistic: f64,
    residual_std_dev: f64,
    r_squared: f64,
}

const UNIVARIATE_REFERENCES: &[UnivariateReference] = &[
    UnivariateReference {
        id: NistDatasetId::NumAcc1,
        difficulty: "Lower",
        raw: NUM_ACC_1_DAT,
        expected_n: 3,
        certified_mean: 10_000_002.0,
        mean_floor: 15.0,
        certified_std: 1.0,
        std_floor: 15.0,
        certified_r1: Some((-0.5, 15.0)),
    },
    UnivariateReference {
        id: NistDatasetId::NumAcc2,
        difficulty: "Average",
        raw: NUM_ACC_2_DAT,
        expected_n: 1001,
        certified_mean: 1.2,
        mean_floor: 14.0,
        certified_std: 0.1,
        std_floor: 14.0,
        certified_r1: Some((-0.999, 14.0)),
    },
    UnivariateReference {
        id: NistDatasetId::NumAcc3,
        difficulty: "Average",
        raw: NUM_ACC_3_DAT,
        expected_n: 1001,
        certified_mean: 1_000_000.2,
        mean_floor: 14.0,
        certified_std: 0.1,
        std_floor: 9.0,
        certified_r1: Some((-0.999, 11.5)),
    },
    UnivariateReference {
        id: NistDatasetId::NumAcc4,
        difficulty: "Higher",
        raw: NUM_ACC_4_DAT,
        expected_n: 1001,
        certified_mean: 10_000_000.2,
        mean_floor: 14.0,
        certified_std: 0.1,
        std_floor: 8.0,
        certified_r1: Some((-0.999, 10.0)),
    },
    UnivariateReference {
        id: NistDatasetId::PiDigits,
        difficulty: "Lower",
        raw: PI_DIGITS_DAT,
        expected_n: 5000,
        certified_mean: 4.53480000000000,
        mean_floor: 14.0,
        certified_std: 2.86733906028871,
        std_floor: 13.0,
        certified_r1: Some((-0.00355099287237972, 12.0)),
    },
    UnivariateReference {
        id: NistDatasetId::Lottery,
        difficulty: "Lower",
        raw: LOTTERY_DAT,
        expected_n: 218,
        certified_mean: 518.958715596330,
        mean_floor: 14.0,
        certified_std: 291.699727470969,
        std_floor: 13.0,
        certified_r1: Some((-0.120948622967393, 12.0)),
    },
    UnivariateReference {
        id: NistDatasetId::Lew,
        difficulty: "Lower",
        raw: LEW_DAT,
        expected_n: 200,
        certified_mean: -177.435000000000,
        mean_floor: 14.0,
        certified_std: 277.332168044316,
        std_floor: 13.0,
        certified_r1: Some((-0.307304800605679, 12.0)),
    },
    UnivariateReference {
        id: NistDatasetId::Michelso,
        difficulty: "Lower",
        raw: MICHELSO_DAT,
        expected_n: 100,
        certified_mean: 299.852400000000,
        mean_floor: 14.0,
        certified_std: 0.0790105478190518,
        std_floor: 12.0,
        // Canonical rule: Michelso asserts Mean & Std Dev only.
        certified_r1: None,
    },
];

const ANOVA_REFERENCES: &[AnovaReference] = &[
    AnovaReference {
        id: NistDatasetId::SiRstv,
        difficulty: "Lower",
        raw: SIRSTV_DAT,
        expected_n: 25,
        floor: 12.0,
        ss_between: 5.114_626_160_000_00e-2,
        ms_between: 1.278_656_540_000_00e-2,
        ss_error: 2.166_365_600_000_00e-1,
        ms_error: 1.083_182_800_000_00e-2,
        f_statistic: 1.180_462_374_402_55e0,
        residual_std_dev: 1.040_760_683_346_56e-1,
        r_squared: 1.909_990_390_511_29e-1,
    },
    AnovaReference {
        id: NistDatasetId::AtmWtAg,
        difficulty: "Average",
        raw: ATM_WT_AG_DAT,
        expected_n: 48,
        floor: 8.5,
        ss_between: 3.638_341_875_000_00e-9,
        ms_between: 3.638_341_875_000_00e-9,
        ss_error: 1.049_517_291_666_67e-8,
        ms_error: 2.281_559_329_710_14e-10,
        f_statistic: 1.594_673_356_779_30e1,
        residual_std_dev: 1.510_483_144_464_10e-5,
        r_squared: 2.574_265_445_383_21e-1,
    },
];

/// Computes NIST StRD Log Relative Error (LRE) clamped to `[0.0, 15.0]`.
pub fn log_relative_error(computed: f64, certified: f64) -> f64 {
    if !computed.is_finite() || !certified.is_finite() {
        return 0.0;
    }
    if computed == certified {
        return 15.0;
    }
    let rel_or_abs_err = if certified != 0.0 {
        (computed - certified).abs() / certified.abs()
    } else {
        computed.abs()
    };
    if !rel_or_abs_err.is_finite() || rel_or_abs_err >= 1.0 {
        return 0.0;
    }
    if rel_or_abs_err <= 1e-15 {
        return 15.0;
    }
    (-rel_or_abs_err.log10()).clamp(0.0, 15.0)
}

/// Runs the embedded 15-digit NIST StRD univariate and one-way ANOVA OQ verification suite.
pub fn run_nist_strd_suite(min_lre_threshold: f64) -> NistValidationReport {
    let threshold = if min_lre_threshold.is_nan() {
        f64::INFINITY
    } else {
        min_lre_threshold
    };

    let mut cases = Vec::with_capacity(UNIVARIATE_REFERENCES.len() + ANOVA_REFERENCES.len());
    for spec in UNIVARIATE_REFERENCES {
        cases.push(evaluate_univariate_case(spec, threshold));
    }
    for spec in ANOVA_REFERENCES {
        cases.push(evaluate_anova_case(spec, threshold));
    }

    let datasets_total = cases.len();
    let datasets_passed = cases.iter().filter(|c| c.passed).count();
    let checks_total: usize = cases.iter().map(|c| c.checks.len()).sum();
    let checks_passed: usize = cases
        .iter()
        .flat_map(|c| c.checks.iter())
        .filter(|chk| chk.passed)
        .count();
    let worst_lre = cases.iter().map(|c| c.worst_lre).fold(15.0_f64, f64::min);
    let overall_passed = datasets_passed == datasets_total && checks_passed == checks_total;

    NistValidationReport {
        report_type: "nist_strd_oq".to_string(),
        standard: "NIST StRD".to_string(),
        min_lre_threshold,
        datasets_total,
        datasets_passed,
        checks_total,
        checks_passed,
        worst_lre,
        overall_passed,
        cases,
    }
}

fn evaluate_univariate_case(spec: &UnivariateReference, min_lre_threshold: f64) -> NistCaseResult {
    let values = parse_univariate_dat(spec.raw);
    debug_assert_eq!(
        values.len(),
        spec.expected_n,
        "unexpected observation count for {}",
        spec.id.as_str()
    );

    let mean_val = summary::mean(&values).unwrap_or(f64::NAN);
    let std_val = summary::std_dev(&values).unwrap_or(f64::NAN);

    let mut checks = vec![
        build_check(
            "mean",
            mean_val,
            spec.certified_mean,
            spec.mean_floor,
            min_lre_threshold,
        ),
        build_check(
            "std_dev",
            std_val,
            spec.certified_std,
            spec.std_floor,
            min_lre_threshold,
        ),
    ];

    if let Some((certified_r1, r1_floor)) = spec.certified_r1 {
        let r1_val = centered_lag_autocorrelation(&values, 1).unwrap_or(f64::NAN);
        checks.push(build_check(
            "lag1_autocorrelation",
            r1_val,
            certified_r1,
            r1_floor,
            min_lre_threshold,
        ));
    }

    finalize_case(spec.id, "univariate", spec.difficulty, values.len(), checks)
}

fn evaluate_anova_case(spec: &AnovaReference, min_lre_threshold: f64) -> NistCaseResult {
    let groups = parse_anova_dat(spec.raw);
    let total_n: usize = groups.iter().map(Vec::len).sum();
    debug_assert_eq!(
        total_n,
        spec.expected_n,
        "unexpected observation count for {}",
        spec.id.as_str()
    );

    let group_slices: Vec<&[f64]> = groups.iter().map(Vec::as_slice).collect();
    let (ss_b, ms_b, ss_e, ms_e, f_stat, rsd, r2) = match anova::one_way(&group_slices, 0.05) {
        Ok(res) => (
            res.ss_between,
            res.ms_between,
            res.ss_within,
            res.ms_within,
            res.f_statistic,
            res.ms_within.sqrt(),
            res.eta_squared,
        ),
        Err(_) => (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ),
    };
    let checks = vec![
        build_check(
            "ss_between",
            ss_b,
            spec.ss_between,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "ms_between",
            ms_b,
            spec.ms_between,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "ss_error",
            ss_e,
            spec.ss_error,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "ms_error",
            ms_e,
            spec.ms_error,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "f_statistic",
            f_stat,
            spec.f_statistic,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "residual_std_dev",
            rsd,
            spec.residual_std_dev,
            spec.floor,
            min_lre_threshold,
        ),
        build_check(
            "r_squared",
            r2,
            spec.r_squared,
            spec.floor,
            min_lre_threshold,
        ),
    ];

    finalize_case(spec.id, "one_way_anova", spec.difficulty, total_n, checks)
}

fn build_check(
    metric: &str,
    computed: f64,
    certified: f64,
    dataset_floor: f64,
    min_lre_threshold: f64,
) -> NistMetricCheck {
    let required_floor = dataset_floor.max(min_lre_threshold);
    let lre = log_relative_error(computed, certified);
    NistMetricCheck {
        metric: metric.to_string(),
        computed,
        certified,
        lre,
        required_floor,
        passed: lre >= required_floor,
    }
}

fn finalize_case(
    dataset: NistDatasetId,
    suite: &str,
    difficulty: &str,
    observations: usize,
    checks: Vec<NistMetricCheck>,
) -> NistCaseResult {
    let worst_lre = checks.iter().map(|c| c.lre).fold(15.0_f64, f64::min);
    let passed = checks.iter().all(|c| c.passed);
    NistCaseResult {
        dataset,
        suite: suite.to_string(),
        difficulty: difficulty.to_string(),
        observations,
        checks,
        worst_lre,
        passed,
    }
}

fn parse_univariate_dat(raw: &str) -> Vec<f64> {
    raw.lines()
        .skip(NIST_HEADER_LINES)
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.trim()
                .parse::<f64>()
                .expect("embedded NIST univariate datum must parse as f64")
        })
        .collect()
}

fn parse_anova_dat(raw: &str) -> Vec<Vec<f64>> {
    let mut grouped: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for line in raw.lines().skip(NIST_HEADER_LINES) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let group_idx = parts
            .next()
            .expect("embedded NIST ANOVA line missing group id")
            .parse::<usize>()
            .expect("embedded NIST ANOVA group id must parse as usize");
        let value = parts
            .next()
            .expect("embedded NIST ANOVA line missing observation value")
            .parse::<f64>()
            .expect("embedded NIST ANOVA value must parse as f64");
        grouped.entry(group_idx).or_default().push(value);
    }
    grouped.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_strd_suite_meets_certified_lre_floors() {
        let report = run_nist_strd_suite(8.0);
        assert!(report.overall_passed, "NIST OQ failed: {:#?}", report.cases);
        assert_eq!(report.datasets_total, 10);
        assert_eq!(report.datasets_passed, 10);
        assert_eq!(report.checks_total, 37);
        assert_eq!(report.checks_passed, 37);
        assert!(report.worst_lre >= 8.0);

        let michelso = report
            .cases
            .iter()
            .find(|c| c.dataset == NistDatasetId::Michelso)
            .expect("Michelso case missing");
        assert_eq!(michelso.observations, 100);
        assert_eq!(michelso.checks.len(), 2);
        assert!(
            michelso
                .checks
                .iter()
                .all(|c| c.metric == "mean" || c.metric == "std_dev")
        );

        let sirstv = report
            .cases
            .iter()
            .find(|c| c.dataset == NistDatasetId::SiRstv)
            .expect("SiRstv case missing");
        assert_eq!(sirstv.observations, 25);
        assert_eq!(sirstv.checks.len(), 7);

        let atm_wt_ag = report
            .cases
            .iter()
            .find(|c| c.dataset == NistDatasetId::AtmWtAg)
            .expect("AtmWtAg case missing");
        assert_eq!(atm_wt_ag.observations, 48);
        assert_eq!(atm_wt_ag.checks.len(), 7);
    }

    #[test]
    fn nist_strd_suite_fails_when_threshold_exceeds_f64_ceiling() {
        let strict = run_nist_strd_suite(16.0);
        assert!(!strict.overall_passed);
        assert_eq!(strict.datasets_total, 10);
        assert_eq!(strict.datasets_passed, 0);
        assert_eq!(strict.checks_passed, 0);

        let high = run_nist_strd_suite(14.5);
        assert!(!high.overall_passed);
        assert!(high.datasets_passed < high.datasets_total);
    }

    #[test]
    fn log_relative_error_handles_exact_zero_and_non_finite() {
        assert_eq!(log_relative_error(1.2, 1.2), 15.0);
        assert_eq!(log_relative_error(1.0 + 1e-16, 1.0), 15.0);
        assert_eq!(log_relative_error(0.0, 0.0), 15.0);
        assert!((log_relative_error(1e-10, 0.0) - 10.0).abs() < 1e-12);
        assert_eq!(log_relative_error(f64::NAN, 1.0), 0.0);
        assert_eq!(log_relative_error(f64::INFINITY, 1.0), 0.0);
        assert_eq!(log_relative_error(2.0, 1.0), 0.0);
        assert_eq!(log_relative_error(1.0, 0.0), 0.0);
        let lre = log_relative_error(1.001, 1.0);
        assert!((lre - 3.0).abs() < 1e-12, "lre={lre}");
    }
}
