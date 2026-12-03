# rstat-core

**Pure-Rust, zero-network, WebAssembly-ready statistical mathematics kernel — verified against 10/10 NIST StRD reference datasets.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![NIST StRD Verified: 10/10](https://img.shields.io/badge/NIST%20StRD-10%2F10%20Certified-10b981.svg)](#nist-strd-accuracy-table)
[![Zero Upload Architecture](https://img.shields.io/badge/Zero--Upload-No%20Network%20%2F%20No%20FS-0ea5e9.svg)](#zero-upload--wasm-guarantees)

Try the live zero-upload browser workbench at **[rstat Studio (`https://rstat.sh`)](https://rstat.sh)** — compiled directly to WebAssembly under strict CSP `connect-src 'none'` (0 bytes ever uploaded).

---

## Live Zero-Upload Proof (`ZeroUploadBadge`)

> **Asset Slot:** Record a 10-second loop at `docs/assets/zero-upload-badge.gif` showing DevTools `Network` tab (`0 requests / 0 B transferred`) while clicking the live `ZeroUploadBadge` and running the embedded 10/10 NIST StRD self-test inside **[rstat Studio](https://rstat.sh/studio/)**.

```text
+-------------------------------------------------------------------+
| [Zero-Upload Proof] CSP: connect-src 'none' | Egress: 0 B         |
| Live Self-Test: 10/10 NIST StRD Datasets PASS (LRE >= 8.0 digits) |
+-------------------------------------------------------------------+
```

---

## NIST StRD Accuracy Table

Every dataset below is executed directly against NIST's certified 15-digit reference values in `rstat-core::nist_oq`:

| NIST Dataset | Difficulty | Target Parameters | Precision Algorithm | Status |
|---|---|---|---|---|
| `NumAcc1` | Lower | Mean, SD (`n = 3`) | Welford one-pass recurrence | Certified PASS |
| `NumAcc2` | Average | Mean, SD (`n = 1,001`) | Welford one-pass recurrence | Certified PASS |
| `NumAcc3` | Higher | Mean, SD (`1000000.2 ± 0.1`, `n = 1,001`) | Centered Welford stability | Certified PASS |
| `NumAcc4` | Higher | Mean, SD (`10000000.2 ± 0.1`, `n = 1,001`) | Centered Welford stability | Certified PASS |
| `PiDigits` | Lower | Mean, SD (`n = 5,000`) | Welford one-pass recurrence | Certified PASS |
| `Lottery` | Average | Mean, SD (`n = 218`) | Welford one-pass recurrence | Certified PASS |
| `Lew` | Lower | Mean, SD (`n = 200`) | Welford one-pass recurrence | Certified PASS |
| `Michelso` | Higher | Mean, SD (`n = 100`, speed of light) | Welford one-pass recurrence | Certified PASS |
| `SiRstv` | Lower | One-Way ANOVA `F`, Between/Within MS (`n = 25`, 5 groups) | Centered ANOVA sums of squares | Certified PASS |
| `AtmWtAg` | Average | One-Way ANOVA `F`, Between/Within MS (`n = 48`, 2 groups) | Centered ANOVA sums of squares | Certified PASS |

See [`docs/FORMULAS.md`](docs/FORMULAS.md) for the exact LaTeX derivations and academic citations.

---

## Included Mathematical Modules

- **Descriptive Statistics (`data::summary`)**: Welford online mean & sample variance, Pearson moment skewness/kurtosis, Hyndman–Fan Type 7 quantiles.
- **Hypothesis Testing & Audit (`tests_stat`, `data::audit`, `normality`)**: One-sample, Welch two-sample, pooled two-sample, and paired Student's *t*-tests; One-way ANOVA ($\eta^2$, $\omega^2$); Pearson / Yates Chi-Square & Cramér's *V*; Jarque–Bera, Bartlett, Shapiro–Wilk (AS R94, $3 \le n \le 5000$), and Anderson–Darling (Stephens $A^{*2}$ with overflow cap).
- **Confidence Intervals (`interval::ci`)**: Mean (*t*-interval), Proportion (Wald & Wilson Score), Variance / Standard Deviation ($\chi^2$ interval).
- **Statistical Process Control & Capability (`spc`, `capability`)**: $\bar{X}\text{–}R$ charts with Montgomery Appendix VI constants, Nelson sensitizing rules, short-term ($\bar{R}/d_2$) and long-term ($s$) $C_p, C_{pk}, C_{pm}, P_p, P_{pk}$ plus expected tail PPM.
- **Data Preflight & AIAG-VDA 2026 Autocorrelation (`preflight`)**: Data Health, SPC Suitability, Capability Suitability scores, Bartlett SE/p-value at lag-1, and Ljung–Box $Q$ diagnostics.

---

## Zero-Upload & WASM Guarantees

`rstat-core` is strictly audited to remain safe for offline, air-gapped, and WebAssembly runtimes:

- Zero filesystem access (`no std::fs`, `no dirs`)
- Zero network dependencies (`no reqwest`, `no hyper`, `no sockets`)
- Zero OS entropy requirements in pure math kernels (`wasm32-unknown-unknown` compatible)
- Fuzz/property-tested with `proptest` on constant series, NaN/Inf rejection, and finite edge cases
- Pure **Apache-2.0** license (`LICENSE`)

---

## Quick Start

Add `rstat-core` to your `Cargo.toml` or clone this standalone repository and run the full test suite:

```bash
cargo test
```

```rust
use rstat_core::nist_oq::run_nist_strd_self_test;
use rstat_core::tests_stat::ttest::{one_sample_ttest, Alternative};

fn main() {
    // 1. Run embedded 10/10 NIST StRD Operational Qualification self-test
    let oq = run_nist_strd_self_test(8.0);
    assert!(oq.overall_passed);
    println!("NIST StRD OQ: {}/{} passed (worst LRE {:.2} digits)",
        oq.datasets_passed, oq.datasets_total, oq.worst_lre);

    // 2. Run a one-sample Student's t-test
    let sample = [10.01, 9.99, 10.02, 10.00, 9.98, 10.03];
    let res = one_sample_ttest(&sample, 10.0, 0.95, Alternative::TwoSided).unwrap();
    println!("t = {:.4}, p = {:.6}", res.statistic, res.p_value);
}
```

---

## Documentation & License

- Mathematical specification & academic references: [`docs/FORMULAS.md`](docs/FORMULAS.md)
- Standalone audit verification script: [`scripts/`](scripts/)
- Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).
