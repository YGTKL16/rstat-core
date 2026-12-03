# rstat — Mathematical Reference

This document specifies the mathematical models and formulas implemented by the `rstat` CLI. Every formula below is transcribed directly from the Rust source code of the corresponding module; numerical results are cross-validated against SciPy and R reference implementations (tolerance ≤ 1e-9 in the test suite). Each section states the formulas in LaTeX notation, defines the symbols, summarizes the method, and cites the canonical academic reference.

**Convention.** Unless stated otherwise, $n$ denotes the sample size, $\bar{x}$ the sample mean, $s$ the sample standard deviation (with $n-1$ in the denominator), $\Phi(\cdot)$ and $\varphi(\cdot)$ the standard normal CDF and PDF, and $\alpha$ the significance level.

## Contents

1. [Descriptive Statistics](#1-descriptive-statistics)
2. [p-Values and Critical Values](#2-p-values-and-critical-values)
3. [Student's t-Tests](#3-students-t-tests)
4. [One-Way ANOVA](#4-one-way-anova)
5. [Confidence Intervals](#5-confidence-intervals)
6. [Chi-Square Tests](#6-chi-square-tests)
7. [Distributional Audit Tests (Jarque–Bera, Bartlett)](#7-distributional-audit-tests)
8. [Statistical Process Control: X̄–R Charts](#8-statistical-process-control-x̄r-charts)
9. [Process Capability Analysis](#9-process-capability-analysis)

---

## 1. Descriptive Statistics

*Source: `crates/rstat-core/src/data/summary.rs` — command: `rstat summary`*

### 1.1 Mean and Sample Variance (Welford's Algorithm)

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad
s^2 = \frac{M_{2,n}}{n-1}
$$

where the second central-moment accumulator is updated online:

$$
\bar{x}_k = \bar{x}_{k-1} + \frac{x_k - \bar{x}_{k-1}}{k}, \qquad
M_{2,k} = M_{2,k-1} + (x_k - \bar{x}_{k-1})(x_k - \bar{x}_k)
$$

- $\bar{x}_k$, $M_{2,k}$ — running mean and sum of squared deviations after $k$ observations.
- $s^2$ — unbiased sample variance (Bessel's correction, $n-1$); $s = \sqrt{s^2}$.

The single-pass Welford recurrence avoids the catastrophic cancellation of the naive $\sum x_i^2 - n\bar{x}^2$ formula for large-magnitude data.

**Reference:** Welford, B. P. (1962). "Note on a Method for Calculating Corrected Sums of Squares and Products." *Technometrics* 4(3), 419–420.

### 1.2 Skewness and Kurtosis (Moment Estimators)

$$
g_1 = \frac{m_3}{m_2^{3/2}}, \qquad
b_2 = \frac{m_4}{m_2^{2}}, \qquad
m_j = \frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^j
$$

- $g_1$ — sample skewness (biased moment estimator, equivalent to `scipy.stats.skew` with `bias=True`).
- $b_2$ — sample kurtosis in **non-excess** (Pearson) form; the normal distribution has $b_2 = 3$. Excess kurtosis is $b_2 - 3$.

**Reference:** Joanes, D. N. & Gill, C. A. (1998). "Comparing Measures of Sample Skewness and Kurtosis." *Journal of the Royal Statistical Society, Series D* 47(1), 183–189.

### 1.3 Quantiles (Linear Interpolation, Type 7)

For sorted data $x_{(1)} \le \dots \le x_{(n)}$ and probability $p \in [0,1]$:

$$
h = p\,(n-1), \qquad
Q(p) = x_{(\lfloor h \rfloor + 1)} + \left(h - \lfloor h \rfloor\right)\left(x_{(\lceil h \rceil + 1)} - x_{(\lfloor h \rfloor + 1)}\right)
$$

This is the Type 7 definition of Hyndman & Fan — the default in R, NumPy, and SciPy. The five-number summary reports $Q(0.25)$, $Q(0.50)$, $Q(0.75)$ together with the minimum and maximum.

**Reference:** Hyndman, R. J. & Fan, Y. (1996). "Sample Quantiles in Statistical Packages." *The American Statistician* 50(4), 361–365.

---

## 2. p-Values and Critical Values

*Source: `crates/rstat-core/src/dist/pvalue.rs`*

Let $F_{t,\nu}$, $F_{F(d_1,d_2)}$, and $F_{\chi^2_\nu}$ denote the CDFs of the Student's $t$, Fisher–Snedecor $F$, and chi-square distributions, and $S = 1 - F$ the survival function.

### 2.1 t-Distribution p-Values

$$
p =
\begin{cases}
2\,S_{t,\nu}(|t|) & \text{two-sided} \\[2pt]
S_{t,\nu}(t) & \text{greater} \\[2pt]
F_{t,\nu}(t) & \text{less}
\end{cases}
$$

The result is clamped to $[0,1]$; the two-sided form matches SciPy exactly.

### 2.2 Critical Value and Confidence Bounds

$$
t_c = F_{t,\nu}^{-1}\!\left(1 - \tfrac{1-\gamma}{2}\right)
$$

For an estimate $\hat\theta$ with standard error $\mathrm{SE}$, confidence level $\gamma$, and $\nu$ degrees of freedom:

$$
\text{CI} =
\begin{cases}
\left[\hat\theta - t_c\,\mathrm{SE},\; \hat\theta + t_c\,\mathrm{SE}\right] & \text{two-sided}, \; t_c = F_{t,\nu}^{-1}(1-\tfrac{1-\gamma}{2}) \\[2pt]
\left[\hat\theta - t_\gamma\,\mathrm{SE},\; +\infty\right) & \text{greater}, \; t_\gamma = F_{t,\nu}^{-1}(\gamma) \\[2pt]
\left(-\infty,\; \hat\theta + t_\gamma\,\mathrm{SE}\right] & \text{less}
\end{cases}
$$

### 2.3 F and Chi-Square p-Values (Right Tail)

$$
p_F = 1 - F_{F(d_1,d_2)}(F), \qquad
p_{\chi^2} = 1 - F_{\chi^2_\nu}(\chi^2)
$$

**Reference:** Johnson, N. L., Kotz, S. & Balakrishnan, N. (1995). *Continuous Univariate Distributions*, Vol. 2, 2nd ed. Wiley.

---

## 3. Student's t-Tests

*Source: `crates/rstat-core/src/tests_stat/ttest.rs` — command: `rstat ttest`*

### 3.1 One-Sample t-Test

$$
t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \qquad \nu = n - 1
$$

- $\mu_0$ — hypothesized population mean.
- Effect size (Cohen's $d$): $d = \dfrac{\bar{x} - \mu_0}{s}$.

**Reference:** Student [W. S. Gosset] (1908). "The Probable Error of a Mean." *Biometrika* 6(1), 1–25.

### 3.2 Two-Sample Welch t-Test (default)

$$
t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}, \qquad
\nu = \frac{\left(\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}\right)^{2}}
           {\dfrac{(s_1^2/n_1)^2}{n_1-1} + \dfrac{(s_2^2/n_2)^2}{n_2-1}}
$$

The Welch–Satterthwaite approximation for $\nu$ does not assume equal variances. This is the default method, matching `scipy.stats.ttest_ind(equal_var=False)`.

**Reference:** Welch, B. L. (1947). "The Generalization of 'Student's' Problem when Several Different Population Variances are Involved." *Biometrika* 34(1–2), 28–35; Satterthwaite, F. E. (1946). *Biometrics Bulletin* 2(6), 110–114.

### 3.3 Two-Sample Pooled t-Test

$$
s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}, \qquad
t = \frac{\bar{x}_1 - \bar{x}_2}{s_p\sqrt{\dfrac{1}{n_1} + \dfrac{1}{n_2}}}, \qquad
\nu = n_1 + n_2 - 2
$$

Effect size (both two-sample methods, by convention): $d = \dfrac{\bar{x}_1 - \bar{x}_2}{s_p}$.

**Reference:** Snedecor, G. W. & Cochran, W. G. (1989). *Statistical Methods*, 8th ed. Iowa State University Press; Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Lawrence Erlbaum.

### 3.4 Paired t-Test

With paired differences $d_i = a_i - b_i$:

$$
t = \frac{\bar{d}}{s_d / \sqrt{n}}, \qquad \nu = n - 1, \qquad
d_{\text{Cohen}} = \frac{\bar{d}}{s_d}
$$

- $\bar{d}$, $s_d$ — mean and standard deviation of the differences.

**Reference:** Student (1908), op. cit.

---

## 4. One-Way ANOVA

*Source: `crates/rstat-core/src/tests_stat/anova.rs` — command: `rstat anova`*

For $k$ groups with sizes $n_j$, group means $\bar{x}_j$, group variances $s_j^2$, total size $N = \sum_j n_j$, and grand mean $\bar{x}_{\cdot\cdot}$:

$$
SS_B = \sum_{j=1}^{k} n_j\,(\bar{x}_j - \bar{x}_{\cdot\cdot})^2, \qquad
SS_W = \sum_{j=1}^{k} (n_j - 1)\,s_j^2, \qquad
SS_T = SS_B + SS_W
$$

$$
MS_B = \frac{SS_B}{k-1}, \qquad
MS_W = \frac{SS_W}{N-k}, \qquad
F = \frac{MS_B}{MS_W} \;\sim\; F(k-1,\; N-k) \text{ under } H_0
$$

The p-value is the right tail of the $F(k-1, N-k)$ distribution. Unbalanced designs are supported.

**Effect sizes:**

$$
\eta^2 = \frac{SS_B}{SS_T}, \qquad
\omega^2 = \max\!\left(0,\; \frac{SS_B - (k-1)\,MS_W}{SS_T + MS_W}\right)
$$

$\eta^2$ is the proportion of total variance explained; $\omega^2$ is its less biased counterpart (computed in the CLI report layer, `crates/rstat-cli/src/render/anova.rs`).

**Reference:** Fisher, R. A. (1925). *Statistical Methods for Research Workers*. Oliver & Boyd; Hays, W. L. (1963). *Statistics for Psychologists* (for $\omega^2$).

---

## 5. Confidence Intervals

*Source: `crates/rstat-core/src/interval/ci.rs` — command: `rstat ci`*

### 5.1 Mean (t-Interval)

$$
\bar{x} \;\pm\; t_{1-\alpha/2,\;n-1}\,\frac{s}{\sqrt{n}}
$$

**Reference:** Student (1908), op. cit.

### 5.2 Proportion — Wald Interval

$$
\hat{p} \;\pm\; z_{1-\alpha/2}\,\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}, \qquad \hat{p} = \frac{x}{n}
$$

- $x$ — number of successes, $n$ — number of trials, $z_{1-\alpha/2} = \Phi^{-1}(1-\alpha/2)$.
- Bounds are clamped to $[0,1]$.

**Reference:** Wald, A. & Wolfowitz, J. (1939). "Confidence Limits for Continuous Distribution Functions." *Annals of Mathematical Statistics* 10(2), 105–118.

### 5.3 Proportion — Wilson Score Interval

$$
\frac{\hat{p} + \dfrac{z^2}{2n} \;\pm\; z\sqrt{\dfrac{\hat{p}(1-\hat{p})}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}
$$

The Wilson interval has markedly better coverage than Wald for small $n$ or extreme $\hat{p}$; bounds are clamped to $[0,1]$.

**Reference:** Wilson, E. B. (1927). "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association* 22(158), 209–212; see also Brown, Cai & DasGupta (2001), *Statistical Science* 16(2).

### 5.4 Variance and Standard Deviation (Chi-Square Interval)

$$
\left[\frac{(n-1)s^2}{\chi^2_{1-\alpha/2,\;n-1}},\;\; \frac{(n-1)s^2}{\chi^2_{\alpha/2,\;n-1}}\right]
$$

- $\chi^2_{q,\nu}$ — the $q$-quantile of the chi-square distribution with $\nu = n-1$ degrees of freedom.
- The interval for $\sigma$ is obtained by taking square roots of both endpoints. Assumes normally distributed data.

**Reference:** Snedecor, G. W. & Cochran, W. G. (1989). *Statistical Methods*, 8th ed. Iowa State University Press.

---

## 6. Chi-Square Tests

*Source: `crates/rstat-core/src/tests_stat/chisq.rs` — command: `rstat chisq`*

### 6.1 Test of Independence

For an $r \times c$ contingency table with observed counts $O_{ij}$, row sums $R_i$, column sums $C_j$, and grand total $N$:

$$
E_{ij} = \frac{R_i\,C_j}{N}, \qquad
\chi^2 = \sum_{i=1}^{r}\sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}, \qquad
\nu = (r-1)(c-1)
$$

A warning is emitted when any $E_{ij} < 5$ (Cochran's rule of thumb for the validity of the chi-square approximation).

**Reference:** Pearson, K. (1900). "On the Criterion that a Given System of Deviations …" *Philosophical Magazine*, Series 5, 50(302), 157–175; Cochran, W. G. (1954). *Biometrics* 10(4), 417–451.

### 6.2 Yates Continuity Correction (2×2 tables only)

$$
\chi^2_{\text{Yates}} = \sum_{i,j} \frac{\big(\max(|O_{ij} - E_{ij}| - 0.5,\; 0)\big)^2}{E_{ij}}
$$

Applied only when the table is 2×2 and correction is requested, matching `scipy.stats.chi2_contingency(correction=True)`.

**Reference:** Yates, F. (1934). "Contingency Tables Involving Small Numbers and the χ² Test." *Supplement to the Journal of the Royal Statistical Society* 1(2), 217–235.

### 6.3 Cramér's V

$$
V = \sqrt{\frac{\chi^2_{\text{uncorrected}}}{N\,\big(\min(r,c) - 1\big)}}
$$

Effect-size measure in $[0,1]$; always computed from the **uncorrected** statistic even when the Yates-corrected statistic is reported.

**Reference:** Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton University Press, §21.9.

### 6.4 Goodness-of-Fit Test

Expected counts are first rescaled so their total matches the observed total (SciPy convention):

$$
E_i' = E_i \cdot \frac{\sum_i O_i}{\sum_i E_i}, \qquad
\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i')^2}{E_i'}, \qquad
\nu = k - 1
$$

This allows expected values to be supplied either as counts or as probabilities.

**Reference:** Pearson (1900), op. cit.

---

## 7. Distributional Audit Tests

*Source: `crates/rstat-core/src/data/audit.rs` — automatic assumption checks for `ttest`/`anova`*

### 7.1 Jarque–Bera Normality Test

$$
JB = \frac{n}{6}\left(g_1^2 + \frac{(b_2 - 3)^2}{4}\right) \;\sim\; \chi^2_2 \text{ under } H_0
$$

- $g_1$ — sample skewness, $b_2$ — sample (non-excess) kurtosis (§1.2).
- Data are flagged non-normal when the right-tail p-value from $\chi^2_2$ is below 0.05.
- For a multi-group audit, the statistic is computed on **within-group residuals** $x_{ij} - \bar{x}_i$ (each value minus its own group mean) rather than on raw pooled values, so that between-group mean differences do not masquerade as skewness or heavy tails. Because $g_1$ and $b_2$ are location-invariant, this centering is a no-op for a single group.

**Reference:** Jarque, C. M. & Bera, A. K. (1987). "A Test for Normality of Observations and Regression Residuals." *International Statistical Review* 55(2), 163–172.

### 7.2 Bartlett's Test for Homogeneity of Variances

For $k$ groups with sizes $n_i$, sample variances $s_i^2$, $N = \sum_i n_i$, and pooled variance
$s_p^2 = \frac{\sum_i (n_i-1)s_i^2}{N-k}$:

$$
T = \frac{(N-k)\ln s_p^2 - \sum_{i=1}^{k}(n_i-1)\ln s_i^2}
         {1 + \dfrac{1}{3(k-1)}\left(\sum_{i=1}^{k}\dfrac{1}{n_i-1} - \dfrac{1}{N-k}\right)}
\;\sim\; \chi^2_{k-1} \text{ under } H_0
$$

Equal variances are rejected when the right-tail p-value is below 0.05.

**Reference:** Bartlett, M. S. (1937). "Properties of Sufficiency and Statistical Tests." *Proceedings of the Royal Society of London, Series A* 160(901), 268–282.

---

## 8. Statistical Process Control: X̄–R Charts

*Source: `crates/rstat-core/src/spc/xbar_r.rs`, `crates/rstat-core/src/spc/rules.rs` — command: `rstat spc`*

Observations are partitioned into $m$ rational subgroups of fixed size $n$ ($2 \le n \le 10$). For subgroup $i$ let $\bar{x}_i$ be its mean and $R_i = \max - \min$ its range; then

$$
\bar{\bar{x}} = \frac{1}{m}\sum_{i=1}^{m}\bar{x}_i, \qquad
\bar{R} = \frac{1}{m}\sum_{i=1}^{m} R_i, \qquad
\hat{\sigma} = \frac{\bar{R}}{d_2}
$$

**X̄ chart:**

$$
UCL_{\bar{x}} = \bar{\bar{x}} + A_2\bar{R}, \qquad
CL_{\bar{x}} = \bar{\bar{x}}, \qquad
LCL_{\bar{x}} = \bar{\bar{x}} - A_2\bar{R}
$$

**R chart:**

$$
UCL_R = D_4\bar{R}, \qquad
CL_R = \bar{R}, \qquad
LCL_R = D_3\bar{R}
$$

### Control Chart Constants (as implemented)

| $n$ | $A_2$ | $D_3$ | $D_4$ | $d_2$ |
|----:|------:|------:|------:|------:|
| 2   | 1.880 | 0.000 | 3.267 | 1.128 |
| 3   | 1.023 | 0.000 | 2.574 | 1.693 |
| 4   | 0.729 | 0.000 | 2.282 | 2.059 |
| 5   | 0.577 | 0.000 | 2.114 | 2.326 |
| 6   | 0.483 | 0.000 | 2.004 | 2.534 |
| 7   | 0.419 | 0.076 | 1.924 | 2.704 |
| 8   | 0.373 | 0.136 | 1.864 | 2.847 |
| 9   | 0.337 | 0.184 | 1.816 | 2.970 |
| 10  | 0.308 | 0.223 | 1.777 | 3.078 |

### Run Rules (applied to the X̄ chart)

| Rule | Signal |
|------|--------|
| 1 | One point beyond the control limits ($\bar{x}_i < LCL$ or $\bar{x}_i > UCL$) |
| 2 | Nine consecutive points on the same side of the center line |
| 3 | Six consecutive points strictly increasing or strictly decreasing |
| 4 | Fourteen consecutive points alternating up and down |

These correspond to sensitizing rules 1–4 of Nelson (1984), which extend the classical Western Electric zone tests.

**Reference:** Shewhart, W. A. (1931). *Economic Control of Quality of Manufactured Product*. Van Nostrand; Montgomery, D. C. (2020). *Introduction to Statistical Quality Control*, 8th ed. Wiley (control chart constants, Appendix VI); Nelson, L. S. (1984). "The Shewhart Control Chart — Tests for Special Causes." *Journal of Quality Technology* 16(4), 237–239; Western Electric Company (1956). *Statistical Quality Control Handbook*.

---

## 9. Process Capability Analysis

*Source: `crates/rstat-core/src/capability/mod.rs` — command: `rstat capability`*

Two variability estimates are used: the **within-subgroup** (short-term) sigma $\hat{\sigma}_w = \bar{R}/d_2$ from the X̄–R analysis (§8), and the **overall** (long-term) sigma $\hat{\sigma}_o = s$, the sample standard deviation of all observations. With process mean $\mu$, lower/upper specification limits $LSL$, $USL$:

**Potential capability (both limits required):**

$$
C_p = \frac{USL - LSL}{6\hat{\sigma}_w}, \qquad
P_p = \frac{USL - LSL}{6\hat{\sigma}_o}
$$

**Actual capability (one or both limits):**

$$
C_{pk} = \min\!\left(\frac{USL - \mu}{3\hat{\sigma}_w},\; \frac{\mu - LSL}{3\hat{\sigma}_w}\right), \qquad
P_{pk} = \min\!\left(\frac{USL - \mu}{3\hat{\sigma}_o},\; \frac{\mu - LSL}{3\hat{\sigma}_o}\right)
$$

If only one specification limit is given, the corresponding one-sided ratio is used directly.

**Expected nonconforming parts per million** (normal model with overall sigma):

$$
PPM_{LSL} = \Phi\!\left(\frac{LSL - \mu}{\hat{\sigma}_o}\right)\times 10^{6}, \qquad
PPM_{USL} = \left[1 - \Phi\!\left(\frac{USL - \mu}{\hat{\sigma}_o}\right)\right]\times 10^{6}, \qquad
PPM_{\text{total}} = PPM_{LSL} + PPM_{USL}
$$

A normality warning is raised when $|g_1| > 1$ (sample skewness, §1.2), since all capability indices assume approximate normality.

**Reference:** Kane, V. E. (1986). "Process Capability Indices." *Journal of Quality Technology* 18(1), 41–52; Montgomery, D. C. (2020). *Introduction to Statistical Quality Control*, 8th ed. Wiley, Ch. 8; NIST/SEMATECH e-Handbook of Statistical Methods, §6.1.6, https://doi.org/10.18434/M32189.

---

*Document generated from the rstat source tree. When the implementation and this document disagree, the source code and its scipy/R cross-validation tests are authoritative.*
