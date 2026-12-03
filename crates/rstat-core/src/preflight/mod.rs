use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::data::summary;
use crate::dist::pvalue::p_value_chi2;
use crate::error::StatError;

const AUTOCORRELATION_ALPHA: f64 = 0.05;
const SEVERE_LAG1_THRESHOLD: f64 = 0.35;

/// Control chart family targeted by the preflight suitability evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SpcChartKind {
    XbarR,
    XbarS,
    Imr,
    Ewma,
    Cusum,
    P,
    Np,
    C,
    U,
    LaneyP,
    LaneyU,
}

impl SpcChartKind {
    /// Parses a chart identifier token (case-insensitive, `-` and `_` equivalent).
    pub fn from_token(raw: &str) -> Result<Self, StatError> {
        let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "xbar_r" => Ok(Self::XbarR),
            "xbar_s" => Ok(Self::XbarS),
            "imr" | "i_mr" => Ok(Self::Imr),
            "ewma" => Ok(Self::Ewma),
            "cusum" => Ok(Self::Cusum),
            "p" => Ok(Self::P),
            "np" => Ok(Self::Np),
            "c" => Ok(Self::C),
            "u" => Ok(Self::U),
            "laney_p" | "laneyp" => Ok(Self::LaneyP),
            "laney_u" | "laneyu" => Ok(Self::LaneyU),
            _ => Err(StatError::InvalidParameter(format!(
                "unknown SPC chart kind '{raw}'"
            ))),
        }
    }

    /// Returns `true` for discrete/attribute control charts (`P`, `Np`, `C`, `U`, `LaneyP`, `LaneyU`).
    pub const fn is_attribute(self) -> bool {
        matches!(
            self,
            Self::P | Self::Np | Self::C | Self::U | Self::LaneyP | Self::LaneyU
        )
    }

    /// Returns the canonical snake_case identifier for this control chart family.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XbarR => "xbar_r",
            Self::XbarS => "xbar_s",
            Self::Imr => "imr",
            Self::Ewma => "ewma",
            Self::Cusum => "cusum",
            Self::P => "p",
            Self::Np => "np",
            Self::C => "c",
            Self::U => "u",
            Self::LaneyP => "laney_p",
            Self::LaneyU => "laney_u",
        }
    }
}

/// Categorical readiness rating derived from a 0–100 suitability score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuitabilityStatus {
    Good,
    Risky,
    Bad,
}

impl SuitabilityStatus {
    /// Returns the lowercase canonical label (`"good"`, `"risky"`, or `"bad"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Good => "good",
            Self::Risky => "risky",
            Self::Bad => "bad",
        }
    }
}

/// Summary score and primary explanation for a suitability dimension.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuitabilitySummary {
    pub status: SuitabilityStatus,
    pub score: u8,
    pub reason: String,
}

/// Severity classification for AIAG-VDA July 2026 autocorrelation preflight checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutocorrelationSeverity {
    None,
    Moderate,
    Severe,
}

/// Lag-1 Bartlett and Ljung-Box portmanteau autocorrelation diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutocorrelationReport {
    pub lag1_r: f64,
    pub bartlett_se: f64,
    pub bartlett_p: f64,
    pub ljung_box_q: Option<f64>,
    pub ljung_box_p: Option<f64>,
    pub lags_tested: usize,
    pub detected: bool,
    pub severity: AutocorrelationSeverity,
}

/// Machine-readable warning codes emitted by preflight analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PreflightWarningCode {
    NoDataRows,
    NoNumericValues,
    HighMissingRate,
    ModerateMissingRate,
    InvalidOrNonFiniteValues,
    ZeroVariance,
    MostlyZeroExtreme,
    MostlyZeroSparse,
    HighZeroRate,
    HighOutlierRate,
    ModerateOutlierRate,
    HighSkewness,
    InsufficientSpcObservations,
    InvalidSubgroupSize,
    UnevenSubgroupRemainder,
    MissingSpecLimits,
    InvalidSpecLimits,
    InsufficientCapabilityObservations,
    LjungBoxSkippedShortSeries,
    AutocorrelationModerate,
    AutocorrelationSevere,
}

/// Structured preflight warning pairing a machine-readable code with canonical English text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightWarning {
    pub code: PreflightWarningCode,
    pub message: String,
}

/// Configuration for running column preflight diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightConfig {
    pub column: String,
    pub subgroup_size: usize,
    pub lsl: Option<f64>,
    pub usl: Option<f64>,
    pub spc_chart: SpcChartKind,
    pub source_name: String,
}

impl PreflightConfig {
    /// Returns default preflight configuration for a column (subgroup size 5, Xbar-R).
    pub fn default_for(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            subgroup_size: 5,
            lsl: None,
            usl: None,
            spc_chart: SpcChartKind::XbarR,
            source_name: "input.csv".to_string(),
        }
    }
}

/// Pre-parsed numeric column input for wasm/file-agnostic preflight analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnPreflightInput {
    pub source_name: String,
    pub column_name: String,
    pub column_index: usize,
    pub total_rows: usize,
    pub total_columns: usize,
    pub values: Vec<f64>,
    pub missing_count: usize,
    pub invalid_count: usize,
    pub non_finite_count: usize,
}

/// Full data preflight report including summary metrics, suitability scores, and autocorrelation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataPreflightResult {
    pub report_type: String,
    pub source_name: String,
    pub column: String,
    pub column_index: usize,
    pub rows: usize,
    pub columns: usize,
    pub numeric_count: usize,
    pub missing_count: usize,
    pub invalid_count: usize,
    pub non_finite_count: usize,
    pub zero_count: usize,
    pub missing_rate: f64,
    pub invalid_rate: f64,
    pub zero_rate: f64,
    pub outlier_count: usize,
    pub outlier_rate: f64,
    pub min: Option<f64>,
    pub q1: Option<f64>,
    pub median: Option<f64>,
    pub q3: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub stddev: Option<f64>,
    pub skewness: Option<f64>,
    pub subgroup_size: usize,
    pub subgroup_remainder: Option<usize>,
    pub spc_chart: SpcChartKind,
    pub spec_limits_present: bool,
    pub autocorrelation: Option<AutocorrelationReport>,
    pub data_health: SuitabilitySummary,
    pub spc_suitability: SuitabilitySummary,
    pub capability_suitability: SuitabilitySummary,
    pub largest_risk: String,
    pub recommendation: String,
    pub warning_codes: Vec<PreflightWarningCode>,
    pub structured_warnings: Vec<PreflightWarning>,
    pub warnings: Vec<String>,
}

#[derive(Debug)]
struct NumericMetrics {
    zero_count: usize,
    outlier_count: usize,
    min: Option<f64>,
    q1: Option<f64>,
    median: Option<f64>,
    q3: Option<f64>,
    max: Option<f64>,
    mean: Option<f64>,
    stddev: Option<f64>,
    skewness: Option<f64>,
}

#[derive(Debug)]
struct AutocorrelationOutcome {
    report: Option<AutocorrelationReport>,
    skipped_short_series: bool,
}

#[derive(Debug)]
struct SuitabilityScore {
    score: i32,
    reason: String,
    warnings: Vec<PreflightWarning>,
}

impl SuitabilityScore {
    fn into_summary(self) -> SuitabilitySummary {
        let score = self.score.clamp(0, 100) as u8;
        SuitabilitySummary {
            status: status_for(score),
            score,
            reason: self.reason,
        }
    }
}

/// Analyzes a pre-parsed numeric column for data health, SPC/capability suitability, and autocorrelation.
pub fn analyze_preflight_input(
    input: &ColumnPreflightInput,
    config: &PreflightConfig,
) -> Result<DataPreflightResult, StatError> {
    if config.lsl.is_some_and(|v| !v.is_finite()) || config.usl.is_some_and(|v| !v.is_finite()) {
        return Err(StatError::InvalidParameter(
            "specification limits (lsl/usl) must be finite".into(),
        ));
    }

    let metrics = compute_metrics(&input.values)?;
    let ac = if metrics.mean.is_some() {
        compute_autocorrelation(&input.values, metrics.stddev)?
    } else {
        AutocorrelationOutcome {
            report: None,
            skipped_short_series: false,
        }
    };

    let data_health = score_data_health(input, &metrics);
    let spc = score_spc(input, &metrics, config, &ac);
    let capability = score_capability(input, &metrics, config, &ac);

    let mut structured_warnings = Vec::new();
    for warning in data_health
        .warnings
        .iter()
        .chain(spc.warnings.iter())
        .chain(capability.warnings.iter())
    {
        if !structured_warnings
            .iter()
            .any(|existing: &PreflightWarning| existing.code == warning.code)
        {
            structured_warnings.push(warning.clone());
        }
    }

    let warning_codes: Vec<PreflightWarningCode> =
        structured_warnings.iter().map(|w| w.code).collect();
    let warnings: Vec<String> = structured_warnings
        .iter()
        .map(|w| w.message.clone())
        .collect();

    let largest_risk = warnings
        .first()
        .cloned()
        .unwrap_or_else(|| "No significant data risks detected.".to_string());
    let recommendation = build_recommendation(input, &metrics, &spc, &capability, &ac);

    let source_name = if input.source_name.is_empty() {
        config.source_name.clone()
    } else {
        input.source_name.clone()
    };

    Ok(DataPreflightResult {
        report_type: "data_preflight".to_string(),
        source_name,
        column: input.column_name.clone(),
        column_index: input.column_index,
        rows: input.total_rows,
        columns: input.total_columns,
        numeric_count: input.values.len(),
        missing_count: input.missing_count,
        invalid_count: input.invalid_count,
        non_finite_count: input.non_finite_count,
        zero_count: metrics.zero_count,
        missing_rate: rate(input.missing_count, input.total_rows),
        invalid_rate: rate(
            input.invalid_count + input.non_finite_count,
            input.total_rows,
        ),
        zero_rate: rate(metrics.zero_count, input.values.len()),
        outlier_count: metrics.outlier_count,
        outlier_rate: rate(metrics.outlier_count, input.values.len()),
        min: metrics.min,
        q1: metrics.q1,
        median: metrics.median,
        q3: metrics.q3,
        max: metrics.max,
        mean: metrics.mean,
        stddev: metrics.stddev,
        skewness: metrics.skewness,
        subgroup_size: config.subgroup_size,
        subgroup_remainder: if config.subgroup_size == 0 {
            None
        } else {
            Some(input.values.len() % config.subgroup_size)
        },
        spc_chart: config.spc_chart,
        spec_limits_present: config.lsl.is_some() || config.usl.is_some(),
        autocorrelation: ac.report,
        data_health: data_health.into_summary(),
        spc_suitability: spc.into_summary(),
        capability_suitability: capability.into_summary(),
        largest_risk,
        recommendation,
        warning_codes,
        structured_warnings,
        warnings,
    })
}

/// Parses CSV bytes in-memory and runs preflight diagnostics on the configured column.
pub fn analyze_preflight_csv(
    csv_bytes: &[u8],
    config: &PreflightConfig,
) -> Result<DataPreflightResult, StatError> {
    if csv_bytes.is_empty() {
        return Err(StatError::EmptyData);
    }

    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(csv_bytes);

    let headers = reader
        .headers()
        .map_err(|e| StatError::InvalidParameter(format!("failed to parse CSV headers: {e}")))?
        .clone();

    if headers.is_empty() {
        return Err(StatError::EmptyData);
    }

    let col_idx = if let Some(idx) = headers.iter().position(|h| h == config.column) {
        idx
    } else if let Ok(idx) = config.column.parse::<usize>() {
        idx
    } else {
        return Err(StatError::InvalidParameter(format!(
            "column not found: '{}'",
            config.column
        )));
    };

    if col_idx >= headers.len() {
        return Err(StatError::InvalidParameter(format!(
            "column index {col_idx} out of range for {} columns",
            headers.len()
        )));
    }

    let column_name = headers
        .get(col_idx)
        .map(str::to_string)
        .unwrap_or_else(|| config.column.clone());

    let mut total_rows = 0usize;
    let mut missing_count = 0usize;
    let mut invalid_count = 0usize;
    let mut non_finite_count = 0usize;
    let mut values = Vec::new();

    for (row_idx, record_result) in reader.records().enumerate() {
        let record = record_result.map_err(|e| {
            StatError::InvalidParameter(format!("failed to parse CSV row {row_idx}: {e}"))
        })?;
        total_rows += 1;
        let Some(cell) = record.get(col_idx).map(str::trim) else {
            missing_count += 1;
            continue;
        };
        if is_missing_cell(cell) {
            missing_count += 1;
            continue;
        }
        match cell.parse::<f64>() {
            Ok(v) if v.is_finite() => values.push(v),
            Ok(_) => non_finite_count += 1,
            Err(_) => invalid_count += 1,
        }
    }

    let input = ColumnPreflightInput {
        source_name: config.source_name.clone(),
        column_name,
        column_index: col_idx,
        total_rows,
        total_columns: headers.len(),
        values,
        missing_count,
        invalid_count,
        non_finite_count,
    };

    analyze_preflight_input(&input, config)
}

fn compute_metrics(values: &[f64]) -> Result<NumericMetrics, StatError> {
    if values.is_empty() {
        return Ok(NumericMetrics {
            zero_count: 0,
            outlier_count: 0,
            min: None,
            q1: None,
            median: None,
            q3: None,
            max: None,
            mean: None,
            stddev: None,
            skewness: None,
        });
    }

    let mean = summary::mean(values)?;
    let stddev = if values.len() >= 2 {
        Some(summary::std_dev(values)?)
    } else {
        None
    };
    let skewness = if values.len() >= 3 {
        summary::skewness(values).ok()
    } else {
        None
    };

    let q1 = summary::quantile(values, 0.25)?;
    let median = summary::quantile(values, 0.50)?;
    let q3 = summary::quantile(values, 0.75)?;
    let min = values.iter().copied().reduce(f64::min);
    let max = values.iter().copied().reduce(f64::max);

    let iqr = q3 - q1;
    let outlier_count = if iqr > 0.0 {
        let lower_fence = q1 - 1.5 * iqr;
        let upper_fence = q3 + 1.5 * iqr;
        values
            .iter()
            .filter(|&&v| v < lower_fence || v > upper_fence)
            .count()
    } else {
        0
    };

    Ok(NumericMetrics {
        zero_count: values.iter().filter(|&&v| v == 0.0).count(),
        outlier_count,
        min,
        q1: Some(q1),
        median: Some(median),
        q3: Some(q3),
        max,
        mean: Some(mean),
        stddev,
        skewness,
    })
}

fn compute_autocorrelation(
    values: &[f64],
    stddev: Option<f64>,
) -> Result<AutocorrelationOutcome, StatError> {
    let n = values.len();
    if n < 2 || stddev == Some(0.0) {
        return Ok(AutocorrelationOutcome {
            report: None,
            skipped_short_series: false,
        });
    }

    let Some((centered, denom)) = centered_deviations(values) else {
        return Ok(AutocorrelationOutcome {
            report: None,
            skipped_short_series: false,
        });
    };

    let n_f = n as f64;
    let lag1_r = lag_autocorrelation(&centered, denom, 1);
    let bartlett_se = 1.0 / n_f.sqrt();
    let z1 = n_f.sqrt() * lag1_r;
    let normal = Normal::new(0.0, 1.0)
        .map_err(|e| StatError::Numerical(format!("failed to construct normal dist: {e}")))?;
    let bartlett_p = (2.0 * normal.sf(z1.abs())).clamp(0.0, 1.0);

    let (ljung_box_q, ljung_box_p, lags_tested, skipped_short_series) = if n >= 10 {
        let h = (n / 5).min(10);
        let sum_terms: f64 = (1..=h)
            .map(|k| {
                let rk = lag_autocorrelation(&centered, denom, k);
                (rk * rk) / ((n - k) as f64)
            })
            .sum();
        let q_stat = n_f * (n_f + 2.0) * sum_terms;
        let q_p = p_value_chi2(q_stat, h as f64)?;
        (Some(q_stat), Some(q_p), h, false)
    } else {
        (None, None, 0, true)
    };

    let detected = bartlett_p < AUTOCORRELATION_ALPHA
        || ljung_box_p.is_some_and(|p| p < AUTOCORRELATION_ALPHA);
    let severity = if !detected {
        AutocorrelationSeverity::None
    } else if lag1_r.abs() <= SEVERE_LAG1_THRESHOLD {
        AutocorrelationSeverity::Moderate
    } else {
        AutocorrelationSeverity::Severe
    };

    Ok(AutocorrelationOutcome {
        report: Some(AutocorrelationReport {
            lag1_r,
            bartlett_se,
            bartlett_p,
            ljung_box_q,
            ljung_box_p,
            lags_tested,
            detected,
            severity,
        }),
        skipped_short_series,
    })
}

fn centered_deviations(values: &[f64]) -> Option<(Vec<f64>, f64)> {
    let n = values.len();
    if n < 2 || values.iter().all(|&v| v == values[0]) {
        return None;
    }

    let (_, centered, denom) = summary::centered_stats(values).ok()?;
    let max_abs_dev = centered.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

    let n_f = n as f64;
    if denom <= 0.0
        || !denom.is_finite()
        || max_abs_dev == 0.0
        || (denom / n_f) <= f64::EPSILON * max_abs_dev * max_abs_dev
    {
        return None;
    }

    Some((centered, denom))
}

pub(crate) fn centered_lag_autocorrelation(values: &[f64], lag: usize) -> Option<f64> {
    let (centered, denom) = centered_deviations(values)?;
    if lag >= centered.len() {
        return None;
    }
    Some(lag_autocorrelation(&centered, denom, lag))
}

fn lag_autocorrelation(centered: &[f64], denom: f64, lag: usize) -> f64 {
    let numer =
        summary::neumaier_sum((lag..centered.len()).map(|t| centered[t] * centered[t - lag]));
    numer / denom
}

fn score_data_health(input: &ColumnPreflightInput, metrics: &NumericMetrics) -> SuitabilityScore {
    if let Some(empty) = check_empty_input(input) {
        return empty;
    }

    let mut score = 100;
    let mut warnings = Vec::new();
    apply_common_deductions(&mut score, &mut warnings, input, metrics);

    SuitabilityScore {
        score,
        reason: reason_from_warnings(&warnings, "Data passed basic health checks."),
        warnings,
    }
}

fn score_spc(
    input: &ColumnPreflightInput,
    metrics: &NumericMetrics,
    config: &PreflightConfig,
    ac: &AutocorrelationOutcome,
) -> SuitabilityScore {
    if let Some(empty) = check_empty_input(input) {
        return empty;
    }

    let mut score = 100;
    let mut warnings = Vec::new();

    if input.values.len() < 20 {
        score -= 40;
        push_warning(
            &mut warnings,
            PreflightWarningCode::InsufficientSpcObservations,
            "Observation count is low for SPC (<20); at least 20 observations are recommended."
                .to_string(),
        );
    }

    apply_subgroup_checks(&mut score, &mut warnings, input.values.len(), config, true);
    apply_common_deductions(&mut score, &mut warnings, input, metrics);

    if rate(metrics.zero_count, input.values.len()) > 0.80 {
        score -= 15;
        push_warning(
            &mut warnings,
            PreflightWarningCode::MostlyZeroSparse,
            "Column is predominantly zero (>80%); anomaly or sparse-event analysis may be more appropriate than SPC."
                .to_string(),
        );
    }

    apply_autocorrelation_checks(&mut score, &mut warnings, ac, true);

    SuitabilityScore {
        score,
        reason: reason_from_warnings(&warnings, "Data appears suitable for SPC analysis."),
        warnings,
    }
}

fn score_capability(
    input: &ColumnPreflightInput,
    metrics: &NumericMetrics,
    config: &PreflightConfig,
    ac: &AutocorrelationOutcome,
) -> SuitabilityScore {
    if let Some(empty) = check_empty_input(input) {
        return empty;
    }

    let mut score = 100;
    let mut warnings = Vec::new();

    if config.lsl.is_none() && config.usl.is_none() {
        score = 30;
        push_warning(
            &mut warnings,
            PreflightWarningCode::MissingSpecLimits,
            "Capability analysis requires at least one specification limit (LSL or USL)."
                .to_string(),
        );
    }
    if let (Some(lsl), Some(usl)) = (config.lsl, config.usl)
        && lsl >= usl
    {
        score = 0;
        push_warning(
            &mut warnings,
            PreflightWarningCode::InvalidSpecLimits,
            "Capability requires LSL to be strictly less than USL.".to_string(),
        );
    }
    if input.values.len() < 30 {
        score -= 25;
        push_warning(
            &mut warnings,
            PreflightWarningCode::InsufficientCapabilityObservations,
            "Observation count is low for capability (<30); at least 30 observations are recommended."
                .to_string(),
        );
    }

    apply_subgroup_checks(&mut score, &mut warnings, input.values.len(), config, false);
    apply_common_deductions(&mut score, &mut warnings, input, metrics);
    apply_autocorrelation_checks(&mut score, &mut warnings, ac, false);

    SuitabilityScore {
        score,
        reason: reason_from_warnings(&warnings, "Data appears suitable for capability analysis."),
        warnings,
    }
}

fn check_empty_input(input: &ColumnPreflightInput) -> Option<SuitabilityScore> {
    if input.total_rows == 0 {
        let msg = "CSV input contains no data rows.".to_string();
        return Some(SuitabilityScore {
            score: 0,
            reason: msg.clone(),
            warnings: vec![PreflightWarning {
                code: PreflightWarningCode::NoDataRows,
                message: msg,
            }],
        });
    }
    if input.values.is_empty() {
        let msg = "Selected column contains no numeric values.".to_string();
        return Some(SuitabilityScore {
            score: 0,
            reason: msg.clone(),
            warnings: vec![PreflightWarning {
                code: PreflightWarningCode::NoNumericValues,
                message: msg,
            }],
        });
    }
    None
}

fn apply_subgroup_checks(
    score: &mut i32,
    warnings: &mut Vec<PreflightWarning>,
    n: usize,
    config: &PreflightConfig,
    is_spc: bool,
) {
    let penalty_invalid = if is_spc { 35 } else { 25 };
    if config.subgroup_size == 0 {
        *score -= penalty_invalid;
        push_warning(
            warnings,
            PreflightWarningCode::InvalidSubgroupSize,
            "Subgroup size must be at least 1.".to_string(),
        );
        return;
    }

    match config.spc_chart {
        SpcChartKind::XbarR => {
            if !(2..=10).contains(&config.subgroup_size) {
                *score -= penalty_invalid;
                push_warning(
                    warnings,
                    PreflightWarningCode::InvalidSubgroupSize,
                    "Subgroup size for Xbar-R must be between 2 and 10.".to_string(),
                );
            } else if !n.is_multiple_of(config.subgroup_size) {
                *score -= 10;
                push_warning(
                    warnings,
                    PreflightWarningCode::UnevenSubgroupRemainder,
                    "Observation count is not evenly divisible by subgroup size; trailing remainder rows may be dropped or flagged."
                        .to_string(),
                );
            }
        }
        SpcChartKind::XbarS => {
            if config.subgroup_size < 2 {
                *score -= penalty_invalid;
                push_warning(
                    warnings,
                    PreflightWarningCode::InvalidSubgroupSize,
                    "Subgroup size for Xbar-S must be at least 2.".to_string(),
                );
            } else if !n.is_multiple_of(config.subgroup_size) {
                *score -= 10;
                push_warning(
                    warnings,
                    PreflightWarningCode::UnevenSubgroupRemainder,
                    "Observation count is not evenly divisible by subgroup size; trailing remainder rows may be dropped or flagged."
                        .to_string(),
                );
            }
        }
        _ => {}
    }
}

fn apply_common_deductions(
    score: &mut i32,
    warnings: &mut Vec<PreflightWarning>,
    input: &ColumnPreflightInput,
    metrics: &NumericMetrics,
) {
    let missing_rate = rate(input.missing_count, input.total_rows);
    if missing_rate > 0.20 {
        *score -= 25;
        push_warning(
            warnings,
            PreflightWarningCode::HighMissingRate,
            "Missing value rate is high (>20%); results may be misleading.".to_string(),
        );
    } else if missing_rate > 0.05 {
        *score -= 10;
        push_warning(
            warnings,
            PreflightWarningCode::ModerateMissingRate,
            "Missing values detected (>5%); inspect root cause before analysis.".to_string(),
        );
    }

    let invalid_rate = rate(
        input.invalid_count + input.non_finite_count,
        input.total_rows,
    );
    if invalid_rate > 0.0 {
        *score -= 20;
        push_warning(
            warnings,
            PreflightWarningCode::InvalidOrNonFiniteValues,
            "Column contains non-numeric or non-finite values.".to_string(),
        );
    }

    if metrics.stddev == Some(0.0) {
        *score -= 50;
        push_warning(
            warnings,
            PreflightWarningCode::ZeroVariance,
            "Column has zero variance; process variation analysis is not meaningful.".to_string(),
        );
    }

    let zero_rate = rate(metrics.zero_count, input.values.len());
    if zero_rate > 0.90 {
        *score -= 35;
        push_warning(
            warnings,
            PreflightWarningCode::MostlyZeroExtreme,
            "More than 90% of values are zero; standard control charts may produce false alarms."
                .to_string(),
        );
    } else if zero_rate > 0.50 {
        *score -= 15;
        push_warning(
            warnings,
            PreflightWarningCode::HighZeroRate,
            "Zero rate exceeds 50%; column may represent event or count data.".to_string(),
        );
    }

    let outlier_rate = rate(metrics.outlier_count, input.values.len());
    if outlier_rate > 0.05 {
        *score -= 20;
        push_warning(
            warnings,
            PreflightWarningCode::HighOutlierRate,
            "Outlier rate is high (>5%); investigate special causes before baseline estimation."
                .to_string(),
        );
    } else if outlier_rate > 0.01 {
        *score -= 10;
        push_warning(
            warnings,
            PreflightWarningCode::ModerateOutlierRate,
            "Outliers detected (>1%); verify whether points reflect process shifts or data errors."
                .to_string(),
        );
    }

    if metrics.skewness.is_some_and(|v| v.abs() > 2.0) {
        *score -= 10;
        push_warning(
            warnings,
            PreflightWarningCode::HighSkewness,
            "Distribution is strongly skewed (|skewness| > 2.0); normal-model assumptions may be weak."
                .to_string(),
        );
    }
}

fn apply_autocorrelation_checks(
    score: &mut i32,
    warnings: &mut Vec<PreflightWarning>,
    ac: &AutocorrelationOutcome,
    is_spc: bool,
) {
    if ac.skipped_short_series {
        push_warning(
            warnings,
            PreflightWarningCode::LjungBoxSkippedShortSeries,
            "Ljung-Box portmanteau test skipped because observation count is below 10; only lag-1 Bartlett test was evaluated."
                .to_string(),
        );
    }

    let Some(report) = &ac.report else {
        return;
    };

    let lb_part = match report.ljung_box_p {
        Some(p) => format!(", Ljung-Box p = {p:.4e}"),
        None => String::new(),
    };
    let sigma_note = if report.lag1_r > 0.0 {
        " Standard MR-bar/d2(2) underestimates short-term sigma when r1 > 0."
    } else {
        ""
    };

    match report.severity {
        AutocorrelationSeverity::None => {}
        AutocorrelationSeverity::Moderate => {
            *score -= if is_spc { 25 } else { 15 };
            push_warning(
                warnings,
                PreflightWarningCode::AutocorrelationModerate,
                format!(
                    "AIAG-VDA 2026 autocorrelation warning (moderate): significant serial correlation detected (lag-1 r = {:.4}, Bartlett p = {:.4e}{lb_part}).{sigma_note}",
                    report.lag1_r, report.bartlett_p
                ),
            );
        }
        AutocorrelationSeverity::Severe => {
            *score -= if is_spc { 55 } else { 30 };
            push_warning(
                warnings,
                PreflightWarningCode::AutocorrelationSevere,
                format!(
                    "AIAG-VDA 2026 autocorrelation alert (severe): strong serial correlation detected (|r1| > 0.35; lag-1 r = {:.4}, Bartlett p = {:.4e}{lb_part}).{sigma_note} Consider time-series residuals or EWMA/ARIMA pre-whitening.",
                    report.lag1_r, report.bartlett_p
                ),
            );
        }
    }
}

fn build_recommendation(
    input: &ColumnPreflightInput,
    metrics: &NumericMetrics,
    spc: &SuitabilityScore,
    capability: &SuitabilityScore,
    ac: &AutocorrelationOutcome,
) -> String {
    if input.values.is_empty() {
        return "Select a numeric measurement column before running analysis.".to_string();
    }
    if rate(metrics.zero_count, input.values.len()) > 0.80 {
        return "This column is better suited for anomaly or sparse-event analysis than a standard SPC baseline."
            .to_string();
    }
    if ac
        .report
        .as_ref()
        .is_some_and(|r| r.severity == AutocorrelationSeverity::Severe)
    {
        return "Severe autocorrelation detected: standard Shewhart limits are unreliable; evaluate time-series residuals, EWMA, or autocorrelation-adjusted sigma."
            .to_string();
    }
    let spc_score = spc.score.clamp(0, 100);
    let capability_score = capability.score.clamp(0, 100);
    if spc_score >= 80 && capability_score >= 80 {
        "SPC and capability gates can be evaluated together.".to_string()
    } else if spc_score >= 80 {
        "Run the SPC gate first; add valid LSL/USL specification limits for capability.".to_string()
    } else if capability_score >= 80 {
        "Capability can be evaluated; verify observation order and subgrouping for SPC.".to_string()
    } else if spc_score >= 50 && capability_score >= 50 {
        "Exploratory evaluation is possible, but more observations and a cleaner Phase I baseline are recommended."
            .to_string()
    } else {
        "Resolve column quality issues, establish a clean Phase I window, and verify specification limits before running gates."
            .to_string()
    }
}

fn push_warning(warnings: &mut Vec<PreflightWarning>, code: PreflightWarningCode, message: String) {
    if !warnings.iter().any(|w| w.code == code) {
        warnings.push(PreflightWarning { code, message });
    }
}

fn reason_from_warnings(warnings: &[PreflightWarning], default_reason: &str) -> String {
    warnings
        .first()
        .map(|w| w.message.clone())
        .unwrap_or_else(|| default_reason.to_string())
}

fn rate(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

fn status_for(score: u8) -> SuitabilityStatus {
    if score >= 80 {
        SuitabilityStatus::Good
    } else if score >= 50 {
        SuitabilityStatus::Risky
    } else {
        SuitabilityStatus::Bad
    }
}

fn is_missing_cell(cell: &str) -> bool {
    cell.is_empty() || cell.eq_ignore_ascii_case("na") || cell.eq_ignore_ascii_case("nan")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_detects_strong_ar1_autocorrelation_and_uses_sample_stddev() {
        let vals: Vec<f64> = (0..40).map(|i| 10.0 + (i as f64) * 0.2).collect();
        let input = ColumnPreflightInput {
            source_name: "trend.csv".into(),
            column_name: "val".into(),
            column_index: 0,
            total_rows: 40,
            total_columns: 1,
            values: vals.clone(),
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let res = analyze_preflight_input(&input, &PreflightConfig::default_for("val")).unwrap();
        let expected_sd = crate::data::summary::std_dev(&vals).unwrap();
        assert!((res.stddev.unwrap() - expected_sd).abs() < 1e-12);
        let ac = res.autocorrelation.as_ref().unwrap();
        assert!(ac.detected);
        assert_eq!(ac.severity, AutocorrelationSeverity::Severe);
        assert_eq!(ac.lags_tested, 8);
        assert!((ac.lag1_r - 0.925).abs() < 1e-12);
        assert!((ac.bartlett_se - (1.0 / 40.0_f64.sqrt())).abs() < 1e-12);
        assert!((ac.bartlett_p - 4.909_419_192_794_69e-9).abs() < 1e-12);
        assert!((ac.ljung_box_q.unwrap() - 174.484_764_281_616).abs() < 1e-11);
        assert!((ac.ljung_box_p.unwrap() - 1.4796664308217925e-33).abs() < 1e-12);
        assert!(
            res.warning_codes
                .contains(&PreflightWarningCode::AutocorrelationSevere)
        );
    }

    #[test]
    fn preflight_matches_statsmodels_moderate_and_iid_cases() {
        // Cross-validated against statsmodels.stats.diagnostic.acorr_ljungbox
        let moderate_vals = vec![
            10.0, 10.822, 10.593, 8.887, 10.549, 10.622, 9.662, 10.473, 10.516, 10.459, 10.175,
            10.603, 9.456, 9.663, 9.41, 10.41, 10.171, 9.762, 9.142, 9.468, 9.838, 9.673, 11.189,
            11.387, 7.733, 7.385, 8.989, 9.254, 9.975, 10.209, 12.185, 9.587, 9.49, 11.88, 11.248,
            11.062, 9.826, 8.296, 9.622, 9.988, 8.769, 8.923, 9.583, 8.922, 9.557, 9.954, 10.021,
            9.5, 10.434, 11.03,
        ];
        let mut cfg = PreflightConfig::default_for("x");
        cfg.lsl = Some(5.0);
        cfg.usl = Some(15.0);
        let mod_input = ColumnPreflightInput {
            source_name: "mod.csv".into(),
            column_name: "x".into(),
            column_index: 0,
            total_rows: moderate_vals.len(),
            total_columns: 1,
            values: moderate_vals,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let mod_res = analyze_preflight_input(&mod_input, &cfg).unwrap();
        let mod_ac = mod_res.autocorrelation.as_ref().unwrap();
        assert!(mod_ac.detected);
        assert_eq!(mod_ac.severity, AutocorrelationSeverity::Moderate);
        assert_eq!(mod_ac.lags_tested, 10);
        assert!((mod_ac.lag1_r - 0.31933949382798255).abs() < 1e-12);
        assert!(
            (mod_ac.bartlett_p - 0.023941219845510713).abs() < 1e-11,
            "mod bartlett_p={}, diff={}",
            mod_ac.bartlett_p,
            (mod_ac.bartlett_p - 0.023941219845510713).abs()
        );
        assert!((mod_ac.ljung_box_q.unwrap() - 19.908_158_095_809_82).abs() < 1e-12);
        assert!((mod_ac.ljung_box_p.unwrap() - 0.030133423296070307).abs() < 1e-12);
        assert!(
            mod_res
                .warning_codes
                .contains(&PreflightWarningCode::AutocorrelationModerate)
        );

        let iid_vals = vec![
            10.173, 10.411, 10.165, 9.348, 10.453, 10.223, 9.732, 10.291, 10.182, 10.147, 10.014,
            10.273, 9.632, 9.919, 9.759, 10.299, 10.02, 9.854, 9.609, 9.871, 10.004, 9.862, 10.647,
            10.503, 8.644, 9.055, 9.913, 9.789, 10.107, 10.109,
        ];
        let iid_input = ColumnPreflightInput {
            source_name: "iid.csv".into(),
            column_name: "x".into(),
            column_index: 0,
            total_rows: iid_vals.len(),
            total_columns: 1,
            values: iid_vals,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let iid_res = analyze_preflight_input(&iid_input, &cfg).unwrap();
        let iid_ac = iid_res.autocorrelation.as_ref().unwrap();
        assert!(!iid_ac.detected);
        assert_eq!(iid_ac.severity, AutocorrelationSeverity::None);
        assert_eq!(iid_ac.lags_tested, 6);
        assert!((iid_ac.lag1_r - 0.12711809338848926).abs() < 1e-12);
        assert!(
            (iid_ac.bartlett_p - 0.486_269_479_672_138_6).abs() < 1e-11,
            "iid bartlett_p={}",
            iid_ac.bartlett_p
        );
        assert!((iid_ac.ljung_box_q.unwrap() - 5.709_146_430_138_546).abs() < 1e-12);
        assert!((iid_ac.ljung_box_p.unwrap() - 0.45654727595847977).abs() < 1e-12);
        assert_eq!(iid_res.data_health.status, SuitabilityStatus::Good);
        assert_eq!(iid_res.spc_suitability.status, SuitabilityStatus::Good);
        assert_eq!(
            iid_res.capability_suitability.status,
            SuitabilityStatus::Good
        );
    }

    #[test]
    fn preflight_guards_zero_variance_and_single_observation() {
        let const_input = ColumnPreflightInput {
            source_name: "const.csv".into(),
            column_name: "val".into(),
            column_index: 0,
            total_rows: 10,
            total_columns: 1,
            values: vec![42.0; 10],
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let const_res =
            analyze_preflight_input(&const_input, &PreflightConfig::default_for("val")).unwrap();
        assert_eq!(const_res.stddev, Some(0.0));
        assert_eq!(const_res.skewness, None);
        assert!(const_res.autocorrelation.is_none());
        assert!(
            const_res
                .warning_codes
                .contains(&PreflightWarningCode::ZeroVariance)
        );

        let single_input = ColumnPreflightInput {
            source_name: "one.csv".into(),
            column_name: "val".into(),
            column_index: 0,
            total_rows: 1,
            total_columns: 1,
            values: vec![12.5],
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let single_res =
            analyze_preflight_input(&single_input, &PreflightConfig::default_for("val")).unwrap();
        assert_eq!(single_res.mean, Some(12.5));
        assert_eq!(single_res.stddev, None);
        assert_eq!(single_res.skewness, None);
        assert!(single_res.autocorrelation.is_none());
    }

    #[test]
    fn preflight_skips_ljung_box_when_n_below_10() {
        let short_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let input = ColumnPreflightInput {
            source_name: "short.csv".into(),
            column_name: "val".into(),
            column_index: 0,
            total_rows: 8,
            total_columns: 1,
            values: short_vals,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let res = analyze_preflight_input(&input, &PreflightConfig::default_for("val")).unwrap();
        let ac = res.autocorrelation.as_ref().unwrap();
        assert_eq!(ac.lags_tested, 0);
        assert!(ac.ljung_box_q.is_none());
        assert!(ac.ljung_box_p.is_none());
        assert!((ac.lag1_r - 0.625).abs() < 1e-12);
        assert!(
            (ac.bartlett_p - 0.077_099_871_743_541_7).abs() < 1e-11,
            "short8 bartlett_p={}, diff={}",
            ac.bartlett_p,
            (ac.bartlett_p - 0.077_099_871_743_541_7).abs()
        );
        assert!(!ac.detected);
        assert!(
            res.warning_codes
                .contains(&PreflightWarningCode::LjungBoxSkippedShortSeries)
        );
    }

    #[test]
    fn analyze_preflight_csv_parses_missing_invalid_non_finite_and_selects_column() {
        let mut csv = String::from("id,diameter,note\n");
        for i in 0..30 {
            let val = 10.0 + (i % 5) as f64 * 0.05;
            csv.push_str(&format!("{i},{val:.3},ok\n"));
        }
        csv.push_str("30,NA,missing\n");
        csv.push_str("31,bad,invalid\n");
        csv.push_str("32,Inf,non_finite\n");
        csv.push_str("33,,empty\n");

        let mut cfg = PreflightConfig::default_for("diameter");
        cfg.lsl = Some(9.5);
        cfg.usl = Some(10.5);
        cfg.source_name = "lot.csv".into();

        let res = analyze_preflight_csv(csv.as_bytes(), &cfg).unwrap();
        assert_eq!(res.report_type, "data_preflight");
        assert_eq!(res.source_name, "lot.csv");
        assert_eq!(res.column, "diameter");
        assert_eq!(res.column_index, 1);
        assert_eq!(res.rows, 34);
        assert_eq!(res.columns, 3);
        assert_eq!(res.numeric_count, 30);
        assert_eq!(res.missing_count, 2);
        assert_eq!(res.invalid_count, 1);
        assert_eq!(res.non_finite_count, 1);
        assert!(
            res.warning_codes
                .contains(&PreflightWarningCode::InvalidOrNonFiniteValues)
        );
    }

    #[test]
    fn preflight_supports_xbars_unbounded_and_imr_subgroup_modes() {
        let vals = vec![
            10.173, 10.411, 10.165, 9.348, 10.453, 10.223, 9.732, 10.291, 10.182, 10.147, 10.014,
            10.273, 9.632, 9.919, 9.759, 10.299, 10.02, 9.854, 9.609, 9.871, 10.004, 9.862, 10.647,
            10.503,
        ];
        let input = ColumnPreflightInput {
            source_name: "sub12.csv".into(),
            column_name: "x".into(),
            column_index: 0,
            total_rows: vals.len(),
            total_columns: 1,
            values: vals,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };

        let mut cfg_xs = PreflightConfig::default_for("x");
        cfg_xs.spc_chart = SpcChartKind::XbarS;
        cfg_xs.subgroup_size = 12;
        let res_xs = analyze_preflight_input(&input, &cfg_xs).unwrap();
        assert!(
            !res_xs
                .warning_codes
                .contains(&PreflightWarningCode::InvalidSubgroupSize)
        );

        let mut cfg_imr = PreflightConfig::default_for("x");
        cfg_imr.spc_chart = SpcChartKind::Imr;
        cfg_imr.subgroup_size = 1;
        let res_imr = analyze_preflight_input(&input, &cfg_imr).unwrap();
        assert!(
            !res_imr
                .warning_codes
                .contains(&PreflightWarningCode::InvalidSubgroupSize)
        );
    }

    #[test]
    fn preflight_validates_ar25_large_mean_constant_empty_and_json_roundtrip() {
        // Cross-validated against statsmodels (n=25, h=5)
        let ar25 = vec![
            10.0, 10.4, 10.6, 10.2, 9.8, 9.5, 9.7, 10.1, 10.5, 10.8, 10.9, 10.4, 10.0, 9.6, 9.4,
            9.5, 9.9, 10.3, 10.7, 10.6, 10.1, 9.8, 9.7, 9.9, 10.2,
        ];
        let ar25_input = ColumnPreflightInput {
            source_name: "ar25.csv".into(),
            column_name: "0".into(),
            column_index: 0,
            total_rows: ar25.len(),
            total_columns: 1,
            values: ar25,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let ar25_res =
            analyze_preflight_input(&ar25_input, &PreflightConfig::default_for("0")).unwrap();
        let ac = ar25_res.autocorrelation.as_ref().unwrap();
        assert_eq!(ac.lags_tested, 5);
        assert!((ac.lag1_r - 0.698_845_738_942_826_4).abs() < 1e-12);
        assert!((ac.ljung_box_q.unwrap() - 56.467_665_036_173_64).abs() < 1e-11);
        assert!((ac.ljung_box_p.unwrap() - 6.510_033_660_920_001e-11).abs() < 1e-12);

        // JSON round-trip check for wasm/studio interoperability
        let json = serde_json::to_string(&ar25_res).unwrap();
        let decoded: DataPreflightResult = serde_json::from_str(&json).unwrap();
        assert_eq!(ar25_res.report_type, decoded.report_type);
        assert_eq!(ar25_res.warning_codes, decoded.warning_codes);
        assert_eq!(ar25_res.data_health, decoded.data_health);
        assert_eq!(ar25_res.spc_suitability, decoded.spc_suitability);
        assert_eq!(
            ar25_res.capability_suitability,
            decoded.capability_suitability
        );
        assert!((ar25_res.stddev.unwrap() - decoded.stddev.unwrap()).abs() < 1e-14);
        assert!(
            (ar25_res.autocorrelation.as_ref().unwrap().lag1_r
                - decoded.autocorrelation.as_ref().unwrap().lag1_r)
                .abs()
                < 1e-14
        );

        // Large-mean constant vector must not produce NaN autocorrelation
        let large_const = vec![10_000_000.1_f64; 20];
        let large_input = ColumnPreflightInput {
            source_name: "const_large.csv".into(),
            column_name: "v".into(),
            column_index: 0,
            total_rows: 20,
            total_columns: 1,
            values: large_const,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: 0,
        };
        let large_res =
            analyze_preflight_input(&large_input, &PreflightConfig::default_for("v")).unwrap();
        assert_eq!(large_res.stddev, Some(0.0));
        assert!(large_res.autocorrelation.is_none());

        // Empty CSV & missing column errors
        assert!(matches!(
            analyze_preflight_csv(b"", &PreflightConfig::default_for("x")),
            Err(StatError::EmptyData)
        ));
        assert!(matches!(
            analyze_preflight_csv(b"a,b\n1,2\n", &PreflightConfig::default_for("missing")),
            Err(StatError::InvalidParameter(_))
        ));
    }
}
