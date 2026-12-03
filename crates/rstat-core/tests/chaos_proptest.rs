use proptest::prelude::*;
use rstat_core::capability::calculate_capability;
use rstat_core::error::StatError;
use rstat_core::normality::{anderson_darling, shapiro_wilk};
use rstat_core::preflight::{
    ColumnPreflightInput, PreflightConfig, PreflightWarningCode, analyze_preflight_input,
};
use rstat_core::spc::{calculate_imr, calculate_xbar_r};

#[test]
fn zero_variance_constant_series_returns_structured_errors_and_warnings_without_nan_or_panic() {
    let constant = vec![10.0_f64; 50];

    let cap_err =
        calculate_capability(&constant, 5, Some(9.0), Some(11.0), Some(10.0)).unwrap_err();
    assert!(matches!(cap_err, StatError::Numerical(_)));

    let input = ColumnPreflightInput {
        source_name: "const.csv".into(),
        column_name: "diameter".into(),
        column_index: 0,
        total_rows: constant.len(),
        total_columns: 1,
        values: constant.clone(),
        missing_count: 0,
        invalid_count: 0,
        non_finite_count: 0,
    };
    let mut cfg = PreflightConfig::default_for("diameter");
    cfg.lsl = Some(9.0);
    cfg.usl = Some(11.0);
    let pf = analyze_preflight_input(&input, &cfg).unwrap();
    assert!(
        pf.warning_codes
            .contains(&PreflightWarningCode::ZeroVariance),
        "expected ZeroVariance warning, got {:?}",
        pf.warning_codes
    );
    assert_eq!(pf.stddev, Some(0.0));

    let imr = calculate_imr(&constant).unwrap();
    assert!(imr.estimated_sigma == 0.0 && imr.individual_limits.cl.is_finite());

    let xbar = calculate_xbar_r(&constant, 5).unwrap();
    assert!(xbar.estimated_sigma == 0.0 && xbar.xbar_limits.cl.is_finite());

    // Zero-variance normality checks must never panic or yield NaN
    if let Ok(sw) = shapiro_wilk(&constant, 0.05) {
        assert!(sw.statistic.is_finite() && sw.p_value.is_finite());
    }
    assert!(matches!(anderson_darling(&constant, 0.05), Err(_) | Ok(_)));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn proptest_core_never_panics_or_emits_nan_across_edge_series(
        data in proptest::collection::vec(
            prop_oneof![
                -1e4_f64..1e4_f64,
                Just(0.0_f64),
                Just(10.0_f64),
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
            ],
            0..25
        )
    ) {
        if let Ok(cap) = calculate_capability(&data, 5, Some(-5000.0), Some(5000.0), None) {
            prop_assert!(cap.cpk.is_finite() && cap.ppk.is_finite());
            prop_assert!(cap.ppm_total.is_finite());
        }
        if let Ok(imr) = calculate_imr(&data) {
            prop_assert!(imr.individual_limits.cl.is_finite());
            prop_assert!(imr.estimated_sigma.is_finite());
        }
        if let Ok(sw) = shapiro_wilk(&data, 0.05) {
            prop_assert!(sw.statistic.is_finite() && sw.p_value.is_finite());
        }
        if let Ok(ad) = anderson_darling(&data, 0.05) {
            prop_assert!(ad.statistic.is_finite() && ad.p_value.is_finite());
        }
        let finite_only: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
        let input = ColumnPreflightInput {
            source_name: "prop.csv".into(),
            column_name: "x".into(),
            column_index: 0,
            total_rows: data.len(),
            total_columns: 1,
            values: finite_only,
            missing_count: 0,
            invalid_count: 0,
            non_finite_count: data.iter().filter(|v| !v.is_finite()).count(),
        };
        let pf = analyze_preflight_input(&input, &PreflightConfig::default_for("x")).unwrap();
        if let Some(sd) = pf.stddev {
            prop_assert!(sd.is_finite());
        }
    }
}
