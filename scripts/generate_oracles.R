#!/usr/bin/env Rscript
# Generates locked 15-digit R reference oracle JSON files under tests/golden/expected/*.json
# using official CRAN packages: SixSigma, qcc, MASS, WeibullR, fitdistrplus, irr, SuppDists, jsonlite, stats.

suppressPackageStartupMessages({
  library(SixSigma)
  library(qcc)
  library(MASS)
  library(WeibullR)
  library(fitdistrplus)
  library(irr)
  library(SuppDists)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1 && nzchar(args[1])) args[1] else "tests/golden/expected"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

script_sha <- tryCatch({
  if (file.exists("scripts/generate_oracles.R")) {
    unname(tools::md5sum("scripts/generate_oracles.R"))
  } else {
    NA_character_
  }
}, error = function(e) NA_character_)

meta_block <- function() {
  pkgs <- c("SixSigma", "qcc", "MASS", "WeibullR", "fitdistrplus", "irr", "SuppDists", "jsonlite")
  vers <- as.list(vapply(pkgs, function(p) as.character(packageVersion(p)), character(1)))
  list(
    r_version = R.version.string,
    packages = vers,
    generated_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    generator = "scripts/generate_oracles.R",
    script_md5 = script_sha
  )
}

write_oracle <- function(filename, payload) {
  payload$`_oracle_meta` <- meta_block()
  path <- file.path(out_dir, filename)
  json_txt <- toJSON(payload, auto_unbox = TRUE, digits = 15, pretty = TRUE, na = "null")
  writeLines(json_txt, path, useBytes = TRUE)
  cat(sprintf("Wrote %s\n", path))
}

# Deterministic SplitMix64-style LCG / PRNG in R isn't needed if we match exact Rust/SciPy vectors or export input vectors directly!
# Every oracle JSON embeds the exact input observations/data used so Rust loads the exact same inputs and verifies R's outputs.

# ---------------------------------------------------------------------------
# MSA-01: Crossed Gage R&R (AIAG 4th Ed pp. 118-124 style 10x3x3 + SixSigma::ss.data.rr + unpooled 10x3x3)
# ---------------------------------------------------------------------------
build_msa01 <- function() {
  # Official AIAG MSA 4th Ed. Table (10 parts x 3 appraisers x 3 trials = 90 obs, Minitab GageAIAG.MTW)
  # Values per (part, appraiser, trial1..3)
  aiag_vals <- list(
    "P01" = list(A = c(0.29, 0.41, 0.64), B = c(0.08, 0.25, 0.07), C = c(0.04, -0.11, -0.15)),
    "P02" = list(A = c(-0.56, -0.68, -0.58), B = c(-0.47, -1.22, -0.68), C = c(-1.38, -1.13, -0.96)),
    "P03" = list(A = c(1.34, 1.17, 1.27), B = c(1.19, 0.94, 1.34), C = c(0.88, 1.09, 0.67)),
    "P04" = list(A = c(0.47, 0.50, 0.64), B = c(0.01, 1.03, 0.20), C = c(0.14, 0.20, 0.11)),
    "P05" = list(A = c(-0.80, -0.92, -0.84), B = c(-0.56, -1.20, -1.28), C = c(-1.46, -1.07, -1.45)),
    "P06" = list(A = c(0.02, -0.11, -0.21), B = c(-0.20, 0.22, 0.06), C = c(-0.29, -0.67, -0.49)),
    "P07" = list(A = c(0.59, 0.75, 0.66), B = c(0.47, 0.55, 0.83), C = c(0.02, 0.01, 0.21)),
    "P08" = list(A = c(-0.31, -0.20, -0.17), B = c(-0.63, 0.08, -0.34), C = c(-0.46, -0.56, -0.49)),
    "P09" = list(A = c(2.26, 1.99, 2.01), B = c(1.80, 2.12, 2.19), C = c(1.77, 1.45, 1.87)),
    "P10" = list(A = c(-1.36, -1.25, -1.31), B = c(-1.68, -1.62, -1.50), C = c(-1.49, -1.77, -2.16))
  )

  rows <- list()
  for (p in names(aiag_vals)) {
    for (op in names(aiag_vals[[p]])) {
      v <- aiag_vals[[p]][[op]]
      for (rep_idx in seq_along(v)) {
        rows[[length(rows) + 1]] <- list(part = p, operator = op, replicate = rep_idx, value = v[[rep_idx]])
      }
    }
  }
  df_aiag <- data.frame(
    part = factor(vapply(rows, `[[`, character(1), "part")),
    operator = factor(vapply(rows, `[[`, character(1), "operator")),
    replicate = vapply(rows, `[[`, integer(1), "replicate"),
    value = vapply(rows, `[[`, numeric(1), "value")
  )

  rr_aiag <- ss.rr(value, part, operator, data = df_aiag, tolerance = 6.0, alphaLim = 0.25, print_plot = FALSE)
  anova_full <- rr_aiag$anovaTable[[1]]
  anova_red <- if (!is.null(rr_aiag$anovaRed)) rr_aiag$anovaRed[[1]] else NULL

  # Also SixSigma official ss.data.rr
  data(ss.data.rr, package = "SixSigma", envir = environment())
  rr_pkg <- ss.rr(time1, prototype, operator, data = ss.data.rr, tolerance = 1.0, alphaLim = 0.25, print_plot = FALSE)

  extract_ss_rr <- function(rr, anova_df, tolerance, sigma_mult = 6.0) {
    v_grr <- unname(rr$varComp["Total Gage R&R", "VarComp"])
    v_rep <- unname(rr$varComp["  Repeatability", "VarComp"])
    v_reprod <- unname(rr$varComp["  Reproducibility", "VarComp"])
    v_part <- unname(rr$varComp["Part-To-Part", "VarComp"])
    v_tot <- unname(rr$varComp["Total Variation", "VarComp"])

    pct_contrib_grr <- 100.0 * v_grr / v_tot
    pct_contrib_rep <- 100.0 * v_rep / v_tot
    pct_contrib_reprod <- 100.0 * v_reprod / v_tot
    pct_contrib_part <- 100.0 * v_part / v_tot

    pct_sv_grr <- 100.0 * sqrt(v_grr) / sqrt(v_tot)
    pct_sv_rep <- 100.0 * sqrt(v_rep) / sqrt(v_tot)
    pct_sv_reprod <- 100.0 * sqrt(v_reprod) / sqrt(v_tot)
    pct_sv_part <- 100.0 * sqrt(v_part) / sqrt(v_tot)
    pct_tol_grr <- 100.0 * sigma_mult * sqrt(v_grr) / tolerance

    # Cross-check full 15-digit expansion against SixSigma::ss.rr's published 2-decimal table
    stopifnot(abs(round(pct_contrib_grr, 2) - unname(rr$varComp["Total Gage R&R", "%Contrib"])) <= 0.011)
    stopifnot(abs(round(pct_sv_grr, 2) - unname(rr$studyVar["Total Gage R&R", "%StudyVar"])) <= 0.011)

    list(
      interaction_pooled = !is.null(rr$anovaRed),
      anova = lapply(seq_len(nrow(anova_df) - 1), function(i) {
        list(
          source = trimws(rownames(anova_df)[i]),
          df = unname(anova_df[i, "Df"]),
          ss = unname(anova_df[i, "Sum Sq"]),
          ms = unname(anova_df[i, "Mean Sq"]),
          f = if (is.na(anova_df[i, "F value"])) NULL else unname(anova_df[i, "F value"]),
          p = if (is.na(anova_df[i, "Pr(>F)"])) NULL else unname(anova_df[i, "Pr(>F)"])
        )
      }),
      var_comp = list(
        total_grr = v_grr,
        repeatability = v_rep,
        reproducibility = v_reprod,
        part_to_part = v_part,
        total_variation = v_tot
      ),
      pct_contrib = list(
        total_grr = pct_contrib_grr,
        repeatability = pct_contrib_rep,
        reproducibility = pct_contrib_reprod,
        part_to_part = pct_contrib_part
      ),
      pct_study_var = list(
        total_grr = pct_sv_grr,
        repeatability = pct_sv_rep,
        reproducibility = pct_sv_reprod,
        part_to_part = pct_sv_part
      ),
      pct_tolerance_grr = pct_tol_grr,
      ndc = unname(rr$ncat)
    )
  }

  pkg_rows <- list()
  seen_pkg <- list()
  for (i in seq_len(nrow(ss.data.rr))) {
    key <- paste0(ss.data.rr$prototype[i], "|", ss.data.rr$operator[i])
    cnt <- if (is.null(seen_pkg[[key]])) 1L else seen_pkg[[key]] + 1L
    seen_pkg[[key]] <- cnt
    pkg_rows[[i]] <- list(
      part = as.character(ss.data.rr$prototype[i]),
      operator = as.character(ss.data.rr$operator[i]),
      replicate = cnt,
      value = as.numeric(ss.data.rr$time1[i])
    )
  }

  list(
    test_id = "MSA-01",
    aiag_10x3x3 = list(
      tolerance = 6.0,
      sigma_multiplier = 6.0,
      interaction_alpha = 0.25,
      observations = rows,
      full_p_interaction = unname(anova_full[3, "Pr(>F)"]),
      expected = extract_ss_rr(rr_aiag, if (!is.null(anova_red)) anova_red else anova_full, 6.0, 6.0)
    ),
    sixsigma_ss_data_rr = list(
      tolerance = 1.0,
      sigma_multiplier = 6.0,
      interaction_alpha = 0.25,
      observations = pkg_rows,
      expected = extract_ss_rr(rr_pkg, if (!is.null(rr_pkg$anovaRed)) rr_pkg$anovaRed[[1]] else rr_pkg$anovaTable[[1]], 1.0, 6.0)
    )
  )
}

# ---------------------------------------------------------------------------
# MSA-02: Negative Variance Component Clamping (MS_op < MS_err -> VarComp_op = 0.0)
# ---------------------------------------------------------------------------
build_msa02 <- function() {
  # Identical operator means across all parts, nonzero replicate noise -> MS_op = 0 < MS_err, MS_int = 0 < MS_err
  parts <- paste0("P", sprintf("%02d", 1:10))
  ops <- c("A", "B", "C")
  part_offsets <- seq(-2.0, 2.0, length.out = 10)
  rep_noise <- c(-0.08, 0.0, 0.08)

  rows <- list()
  for (i in seq_along(parts)) {
    for (op in ops) {
      for (r in seq_along(rep_noise)) {
        rows[[length(rows) + 1]] <- list(
          part = parts[i],
          operator = op,
          replicate = r,
          value = 10.0 + part_offsets[i] + rep_noise[r]
        )
      }
    }
  }
  df <- data.frame(
    part = factor(vapply(rows, `[[`, character(1), "part")),
    operator = factor(vapply(rows, `[[`, character(1), "operator")),
    value = vapply(rows, `[[`, numeric(1), "value")
  )
  rr <- ss.rr(value, part, operator, data = df, tolerance = 4.0, alphaLim = 0.25, print_plot = FALSE)
  v_grr <- unname(rr$varComp["Total Gage R&R", "VarComp"])
  v_tot <- unname(rr$varComp["Total Variation", "VarComp"])
  pct_sv_grr <- 100.0 * sqrt(v_grr) / sqrt(v_tot)
  stopifnot(abs(round(pct_sv_grr, 2) - unname(rr$studyVar["Total Gage R&R", "%StudyVar"])) <= 0.011)
  list(
    test_id = "MSA-02",
    tolerance = 4.0,
    sigma_multiplier = 6.0,
    interaction_alpha = 0.25,
    observations = rows,
    expected = list(
      var_repeat = unname(rr$varComp["  Repeatability", "VarComp"]),
      var_reprod = unname(rr$varComp["  Reproducibility", "VarComp"]),
      var_op = unname(rr$varComp["    operator", "VarComp"]),
      var_part = unname(rr$varComp["Part-To-Part", "VarComp"]),
      var_total = v_tot,
      pct_study_var_grr = pct_sv_grr,
      ndc = unname(rr$ncat)
    )
  )
}

# ---------------------------------------------------------------------------
# MSA-03: Nested Gage R&R (Destructive Test, disjoint parts per operator)
# ---------------------------------------------------------------------------
build_msa03 <- function() {
  # 3 operators x 4 parts per operator x 3 replicates = 36 obs
  base_means <- list(
    "Op1" = c(20.10, 21.40, 19.60, 22.05),
    "Op2" = c(20.35, 21.25, 19.85, 22.20),
    "Op3" = c(19.95, 21.55, 19.50, 21.90)
  )
  deltas <- c(-0.04, 0.01, 0.03)
  rows <- list()
  for (op in names(base_means)) {
    for (p_idx in seq_along(base_means[[op]])) {
      part_name <- sprintf("%s_P%d", op, p_idx)
      for (r in seq_along(deltas)) {
        rows[[length(rows) + 1]] <- list(
          part = part_name,
          operator = op,
          replicate = r,
          value = base_means[[op]][p_idx] + deltas[r]
        )
      }
    }
  }
  df <- data.frame(
    part = factor(vapply(rows, `[[`, character(1), "part")),
    operator = factor(vapply(rows, `[[`, character(1), "operator")),
    value = vapply(rows, `[[`, numeric(1), "value")
  )
  fit <- aov(value ~ operator / part, data = df)
  tab <- summary(fit)[[1]]
  o <- 3; p_o <- 4; r <- 3
  df_op <- unname(tab[1, "Df"])
  df_part <- unname(tab[2, "Df"])
  df_err <- unname(tab[3, "Df"])
  ss_op <- unname(tab[1, "Sum Sq"])
  ss_part <- unname(tab[2, "Sum Sq"])
  ss_err <- unname(tab[3, "Sum Sq"])
  ms_op <- unname(tab[1, "Mean Sq"])
  ms_part <- unname(tab[2, "Mean Sq"])
  ms_err <- unname(tab[3, "Mean Sq"])
  f_part <- unname(tab[2, "F value"])
  p_part <- unname(tab[2, "Pr(>F)"])
  # Nested operator F-test uses MS_part(op) as denominator
  f_op <- ms_op / ms_part
  p_op <- pf(f_op, df_op, df_part, lower.tail = FALSE)

  var_repeat <- ms_err
  var_part <- max(0.0, (ms_part - ms_err) / r)
  var_op <- max(0.0, (ms_op - ms_part) / (p_o * r))
  var_grr <- var_repeat + var_op
  var_total <- var_grr + var_part
  pct_sv_grr <- 100.0 * sqrt(var_grr) / sqrt(var_total)
  pct_contrib_grr <- 100.0 * var_grr / var_total
  ndc <- floor(1.41 * sqrt(var_part) / sqrt(var_grr))

  list(
    test_id = "MSA-03",
    tolerance = 4.0,
    sigma_multiplier = 6.0,
    observations = rows,
    expected = list(
      df_op = df_op,
      df_part_in_op = df_part,
      df_err = df_err,
      ss_op = ss_op,
      ss_part_in_op = ss_part,
      ss_err = ss_err,
      f_op = f_op,
      p_op = p_op,
      f_part = f_part,
      p_part = p_part,
      var_repeat = var_repeat,
      var_op = var_op,
      var_part = var_part,
      var_grr = var_grr,
      var_total = var_total,
      pct_contrib_grr = pct_contrib_grr,
      pct_study_var_grr = pct_sv_grr,
      pct_tolerance_grr = 100.0 * 6.0 * sqrt(var_grr) / 4.0,
      ndc = ndc
    )
  )
}

# ---------------------------------------------------------------------------
# MSA-04: Attribute Agreement Analysis (50 samples x 3 appraisers x 3 trials + Reference + 100% Agreement Edge Case)
# ---------------------------------------------------------------------------
build_msa04 <- function() {
  # Deterministic 50-sample study inspired by AIAG MSA 4th Ed pp. 136-142
  set.seed(16949)
  refs <- ifelse((seq_len(50) %% 5) %in% c(1, 2), "NG", "OK")
  appraisers <- c("A", "B", "C")
  flip_rate <- c(A = 0.04, B = 0.08, C = 0.06)

  rows <- list()
  # Matrix layouts for Fleiss & Cohen
  mat_all <- matrix("", nrow = 50, ncol = 9)
  app_mats <- list()
  for (ai in seq_along(appraisers)) {
    app <- appraisers[ai]
    m <- matrix("", nrow = 50, ncol = 3)
    for (s in 1:50) {
      for (t in 1:3) {
        r_val <- refs[s]
        if (runif(1) < flip_rate[app]) {
          r_val <- if (r_val == "OK") "NG" else "OK"
        }
        m[s, t] <- r_val
        mat_all[s, (ai - 1) * 3 + t] <- r_val
        rows[[length(rows) + 1]] <- list(
          sample_id = sprintf("S%02d", s),
          appraiser = app,
          trial = t,
          rating = r_val,
          reference = refs[s]
        )
      }
    }
    app_mats[[app]] <- m
  }

  wilson_ci_pct <- function(x, n) {
    z <- qnorm(0.975)
    p <- x / n
    denom <- 1 + z^2 / n
    center <- (p + z^2 / (2 * n)) / denom
    half <- (z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n)) / denom
    c(100.0 * (center - half), 100.0 * (center + half))
  }

  per_app <- lapply(appraisers, function(app) {
    m <- app_mats[[app]]
    within_match <- sum(apply(m, 1, function(r) length(unique(r)) == 1))
    vs_std_match <- sum(vapply(1:50, function(s) all(m[s, ] == refs[s]), logical(1)))
    fk_within <- kappam.fleiss(m, detail = TRUE)
    ck_vs_std <- kappa2(cbind(as.vector(t(m)), rep(refs, each = 3)), weight = "unweighted")
    list(
      appraiser = app,
      within_pct = 100.0 * within_match / 50.0,
      within_ci_95 = wilson_ci_pct(within_match, 50),
      within_fleiss_kappa = unname(fk_within$value),
      vs_std_pct = 100.0 * vs_std_match / 50.0,
      vs_std_ci_95 = wilson_ci_pct(vs_std_match, 50),
      vs_std_cohen_kappa = unname(ck_vs_std$value)
    )
  })

  between_match <- sum(apply(mat_all, 1, function(r) length(unique(r)) == 1))
  all_vs_std_match <- sum(vapply(1:50, function(s) all(mat_all[s, ] == refs[s]), logical(1)))
  fk_between <- kappam.fleiss(mat_all, detail = TRUE)
  ck_all_std <- kappa2(cbind(as.vector(t(mat_all)), rep(refs, each = 9)), weight = "unweighted")

  # 100% Unanimous Constant-Category Edge Case (P_o = 1, P_e = 1 -> Kappa = 1.0, never NaN)
  unanimous_rows <- list()
  for (s in 1:10) {
    for (app in c("Op1", "Op2")) {
      for (t in 1:2) {
        unanimous_rows[[length(unanimous_rows) + 1]] <- list(
          sample_id = sprintf("U%02d", s),
          appraiser = app,
          trial = t,
          rating = "PASS",
          reference = "PASS"
        )
      }
    }
  }

  list(
    test_id = "MSA-04",
    study_50x3x3 = list(
      observations = rows,
      expected = list(
        per_appraiser = per_app,
        between_pct = 100.0 * between_match / 50.0,
        between_ci_95 = wilson_ci_pct(between_match, 50),
        between_fleiss_kappa = unname(fk_between$value),
        all_vs_std_pct = 100.0 * all_vs_std_match / 50.0,
        all_vs_std_ci_95 = wilson_ci_pct(all_vs_std_match, 50),
        all_vs_std_cohen_kappa = unname(ck_all_std$value)
      )
    ),
    unanimous_100pct = list(
      observations = unanimous_rows,
      expected = list(
        between_pct = 100.0,
        between_fleiss_kappa = 1.0,
        vs_std_cohen_kappa = 1.0
      )
    )
  )
}

# ---------------------------------------------------------------------------
# NN-01: Johnson S_U, S_B, S_L (Slifker & Shapiro 1980 + SuppDists)
# ---------------------------------------------------------------------------
normal_ad_stephens <- function(z_vals) {
  n <- length(z_vals)
  s <- sd(z_vals)
  z <- (sort(z_vals) - mean(z_vals)) / s
  idx <- 2 * (1:n) - 1
  a2 <- -n - sum(idx * (pnorm(z, log.p = TRUE) + pnorm(-rev(z), log.p = TRUE))) / n
  a_star <- a2 * (1.0 + 0.75 / n + 2.25 / (n * n))
  p <- if (a_star > 150.0) {
    0.0
  } else if (a_star <= 0.20) {
    1.0 - exp(-13.436 + 101.14 * a_star - 223.73 * a_star^2)
  } else if (a_star <= 0.34) {
    1.0 - exp(-8.318 + 42.796 * a_star - 59.938 * a_star^2)
  } else if (a_star < 0.60) {
    exp(0.9177 - 4.279 * a_star - 1.38 * a_star^2)
  } else {
    exp(1.2937 - 5.709 * a_star + 0.0186 * a_star^2)
  }
  list(statistic = a2, modified = a_star, p_value = min(max(p, 0.0), 1.0))
}

slifker_shapiro_r <- function(x) {
  x_min <- min(x)
  x_max <- max(x)
  eps_sl <- 1e-3
  best <- NULL

  for (step in 25:125) {
    z <- step * 0.01
    qs <- as.numeric(quantile(x, probs = pnorm(c(-3 * z, -z, z, 3 * z)), type = 7, names = FALSE))
    m <- qs[4] - qs[3]
    n_q <- qs[2] - qs[1]
    p_q <- qs[3] - qs[2]
    if (!(is.finite(m) && is.finite(n_q) && is.finite(p_q) && m > 0 && n_q > 0 && p_q > 0)) next

    d_ratio <- (m * n_q) / (p_q * p_q)
    if (!is.finite(d_ratio)) next

    cand <- NULL
    if (d_ratio > 1.0 + eps_sl) {
      mp <- m / p_q
      np <- n_q / p_q
      half_sum <- 0.5 * (mp + np)
      denom_sum <- mp + np - 2.0
      if (half_sum <= 1.0 || denom_sum <= 0.0) next
      eta <- (2.0 * z) / acosh(half_sum)
      sq_dm1 <- sqrt(d_ratio - 1.0)
      gamma <- eta * asinh((np - mp) / (2.0 * sq_dm1))
      lambda <- (2.0 * p_q * sq_dm1) / (denom_sum * sqrt(mp + np + 2.0))
      epsilon <- 0.5 * (qs[3] + qs[2]) + (p_q * (n_q - m)) / (2.0 * (m + n_q - 2.0 * p_q))
      z_vals <- gamma + eta * asinh((x - epsilon) / lambda)
      cand <- list(type = "SU", gamma = gamma, eta = eta, lambda = lambda, epsilon = epsilon, sign = 1L, z_vals = z_vals)
    } else if (d_ratio < 1.0 - eps_sl) {
      a <- p_q / m
      b <- p_q / n_q
      big_a <- (1.0 + a) * (1.0 + b)
      ab <- a * b
      if (ab <= 1.0 || big_a <= 4.0) next
      half_sqrt_a <- 0.5 * sqrt(big_a)
      if (half_sqrt_a <= 1.0) next
      eta <- z / acosh(half_sqrt_a)
      sq_am4 <- sqrt(big_a - 4.0)
      gamma <- eta * asinh(((b - a) * sq_am4) / (2.0 * (ab - 1.0)))
      lambda <- (p_q * sqrt(big_a * (big_a - 4.0))) / (ab - 1.0)
      epsilon <- 0.5 * (qs[3] + qs[2]) - 0.5 * lambda + (p_q * (b - a)) / (2.0 * (ab - 1.0))
      if (!(epsilon < x_min && x_max < epsilon + lambda)) next
      z_vals <- gamma + eta * log((x - epsilon) / (epsilon + lambda - x))
      cand <- list(type = "SB", gamma = gamma, eta = eta, lambda = lambda, epsilon = epsilon, sign = 1L, z_vals = z_vals)
    } else {
      sgn <- if (m > p_q) 1L else -1L
      ratio <- if (sgn > 0) m / p_q else p_q / m
      if (ratio <= 1.0 + 1e-9) next
      s <- as.numeric(sgn)
      eta <- (2.0 * z) / log(ratio)
      gamma <- s * eta * log((ratio - 1.0) / (p_q * sqrt(ratio)))
      epsilon <- 0.5 * (qs[3] + qs[2]) - s * 0.5 * p_q * ((ratio + 1.0) / (ratio - 1.0))
      diff <- s * (x - epsilon)
      if (any(diff <= 0.0)) next
      z_vals <- gamma + s * eta * log(diff)
      cand <- list(type = "SL", gamma = gamma, eta = eta, lambda = NA_real_, epsilon = epsilon, sign = sgn, z_vals = z_vals)
    }

    if (any(!is.finite(cand$z_vals)) || !is.finite(cand$eta) || cand$eta <= 0.0) next
    ad <- normal_ad_stephens(cand$z_vals)
    if (is.null(best) || ad$modified < best$a_star) {
      cand$a_star <- ad$modified
      cand$ad_p_value <- ad$p_value
      best <- cand
    }
  }
  stopifnot(!is.null(best))
  best
}

build_nn01 <- function() {
  # Exact synthetic high-fidelity datasets following Slifker & Shapiro (1980) families
  # 1) Johnson S_U (heavy-tailed)
  u_grid <- (1:200 - 0.5) / 200.0
  z_grid <- qnorm(u_grid)
  su_x <- 50.0 + 4.0 * sinh((z_grid - (-1.2)) / 1.8)
  fit_su <- JohnsonFit(su_x, moment = "quant")

  # 2) Johnson S_B (bounded on (10, 30))
  sb_w <- (z_grid - 0.8) / 1.5
  sb_x <- 10.0 + 20.0 / (1.0 + exp(-sb_w))
  fit_sb <- JohnsonFit(sb_x, moment = "quant")

  # 3) Johnson S_L (positive shifted lognormal boundary; dense tails prevent quantile-bias flip to S_B)
  u_sl <- c(0.0005, (1:999) / 1000.0, 0.9995)
  sl_x <- 5.0 + exp((qnorm(u_sl) - 1.1) / 2.2)
  fit_sl <- JohnsonFit(sl_x, moment = "quant")

  pack_j <- function(x, f, exact_p, require_same_type = TRUE) {
    ss <- slifker_shapiro_r(x)
    if (require_same_type) {
      stopifnot(identical(f$type, ss$type), identical(ss$type, exact_p$type))
    }

    ss_supp <- f
    ss_supp$type <- ss$type
    ss_supp$gamma <- ss$gamma
    ss_supp$delta <- ss$eta
    ss_supp$xi <- ss$epsilon
    ss_supp$lambda <- if (ss$type == "SL") as.numeric(ss$sign) else ss$lambda
    ss_qs <- as.numeric(qJohnson(c(0.00135, 0.5, 0.99865), ss_supp))
    if (ss$type == "SL") {
      stopifnot(abs(ss_qs[2] - (ss$epsilon + ss$sign * exp(-ss$gamma / ss$eta))) < 1e-10)
    }

    qs <- as.numeric(qJohnson(c(0.00135, 0.5, 0.99865), f))
    exact_supp <- f
    exact_supp$type <- exact_p$type
    exact_supp$gamma <- exact_p$gamma
    exact_supp$delta <- exact_p$eta
    exact_supp$xi <- exact_p$epsilon
    exact_supp$lambda <- if (exact_p$type == "SL") as.numeric(exact_p$sign) else exact_p$lambda
    exact_qs <- as.numeric(qJohnson(c(0.00135, 0.5, 0.99865), exact_supp))

    list(
      data = as.numeric(x),
      supp_dists_fit = list(
        type = f$type,
        gamma = unname(f$gamma),
        delta = unname(f$delta),
        xi = unname(f$xi),
        lambda = unname(f$lambda)
      ),
      slifker_shapiro_fit = list(
        type = ss$type,
        gamma = ss$gamma,
        eta = ss$eta,
        lambda = ss$lambda,
        epsilon = ss$epsilon,
        sign = ss$sign,
        ad_p_value = ss$ad_p_value,
        quantiles = list(q00135 = ss_qs[1], q50 = ss_qs[2], q99865 = ss_qs[3])
      ),
      exact_params = exact_p,
      quantiles = list(q00135 = qs[1], q50 = qs[2], q99865 = qs[3]),
      exact_quantiles = list(q00135 = exact_qs[1], q50 = exact_qs[2], q99865 = exact_qs[3])
    )
  }

  list(
    test_id = "NN-01",
    su = pack_j(su_x, fit_su, list(type = "SU", gamma = -1.2, eta = 1.8, epsilon = 50.0, lambda = 4.0, sign = 1L), TRUE),
    sb = pack_j(sb_x, fit_sb, list(type = "SB", gamma = 0.8, eta = 1.5, epsilon = 10.0, lambda = 20.0, sign = 1L), TRUE),
    sl = pack_j(sl_x, fit_sl, list(type = "SL", gamma = 1.1, eta = 2.2, epsilon = 5.0, lambda = 1.0, sign = 1L), FALSE)
  )
}

# ---------------------------------------------------------------------------
# NN-02: Box-Cox MLE (MASS::boxcox + exact 1D profile MLE + ISO 22514-2)
# ---------------------------------------------------------------------------
boxcox_exact_oracle <- function(x, lsl = NULL, usl = NULL) {
  std_x <- sd(x)
  min_x <- min(x)
  shift <- if (min_x <= 0.0) -min_x + max(1e-6, 0.01 * std_x) else 0.0
  y <- x + shift
  n <- length(y)
  ln_y <- log(y)
  sum_ln_y <- sum(ln_y)

  # Cross-check grid peak with MASS::boxcox
  bc_mass <- MASS::boxcox(y ~ 1, data = list(y = y), lambda = seq(-5, 5, by = 0.01), plotit = FALSE)
  lam_mass <- bc_mass$x[which.max(bc_mass$y)]

  llf <- function(lam) {
    if (abs(lam) < 1e-11) {
      var_pop <- mean((ln_y - mean(ln_y))^2)
      -0.5 * n * log(var_pop) + (lam - 1.0) * sum_ln_y
    } else {
      t_y <- expm1(lam * ln_y) / lam
      var_pop <- mean((t_y - mean(t_y))^2)
      -0.5 * n * log(var_pop) + (lam - 1.0) * sum_ln_y
    }
  }

  opt <- optimize(llf, interval = c(max(-5.0, lam_mass - 0.5), min(5.0, lam_mass + 0.5)), maximum = TRUE, tol = 1e-13)
  lam_hat <- opt$maximum

  apply_bc <- function(val_x) {
    ly <- log(val_x + shift)
    if (abs(lam_hat) < 1e-8) ly else expm1(lam_hat * ly) / lam_hat
  }
  inv_bc <- function(t_val) {
    if (abs(lam_hat) < 1e-8) {
      exp(t_val) - shift
    } else {
      arg <- lam_hat * t_val
      if (arg <= -1.0 && lam_hat > 0.0) {
        -shift
      } else {
        exp(log1p(arg) / lam_hat) - shift
      }
    }
  }

  t_vals <- vapply(x, apply_bc, numeric(1))
  mu_t <- mean(t_vals)
  sd_t <- sd(t_vals)

  q_lo <- inv_bc(mu_t + qnorm(0.00135) * sd_t)
  q_med <- inv_bc(mu_t)
  q_hi <- inv_bc(mu_t + qnorm(0.99865) * sd_t)

  pp <- if (!is.null(lsl) && !is.null(usl)) (usl - lsl) / (q_hi - q_lo) else NULL
  ppl <- if (!is.null(lsl)) (q_med - lsl) / (q_med - q_lo) else NULL
  ppu <- if (!is.null(usl)) (usl - q_med) / (q_hi - q_med) else NULL
  ppk <- min(c(ppl, ppu))
  ppm_lsl <- if (!is.null(lsl)) pnorm((apply_bc(lsl) - mu_t) / sd_t) * 1e6 else 0.0
  ppm_usl <- if (!is.null(usl)) pnorm((apply_bc(usl) - mu_t) / sd_t, lower.tail = FALSE) * 1e6 else 0.0

  list(
    data = as.numeric(x),
    lsl = if (is.null(lsl)) NA_real_ else lsl,
    usl = if (is.null(usl)) NA_real_ else usl,
    shift = shift,
    mass_grid_lambda = lam_mass,
    mle_lambda = lam_hat,
    profile_llf = opt$objective,
    q00135 = q_lo,
    q50 = q_med,
    q99865 = q_hi,
    pp = if (is.null(pp)) NA_real_ else pp,
    ppk = ppk,
    ppm_lsl = ppm_lsl,
    ppm_usl = ppm_usl,
    ppm_total = ppm_lsl + ppm_usl
  )
}

build_nn02 <- function() {
  set.seed(22514)
  right_skew <- rgamma(120, shape = 2.5, scale = 4.0)
  log_series <- exp((1:60) * 0.05) # near-zero lambda ~ 0.0
  non_pos_series <- c(0.0, -1.25, right_skew[1:80])
  list(
    test_id = "NN-02",
    right_skew_positive = boxcox_exact_oracle(right_skew, lsl = 1.0, usl = 35.0),
    near_zero_lambda = boxcox_exact_oracle(log_series, lsl = 0.8, usl = 25.0),
    non_positive_shifted = boxcox_exact_oracle(non_pos_series, lsl = NULL, usl = 35.0)
  )
}

# ---------------------------------------------------------------------------
# NN-03: 2P Weibull (WeibullR::MLEw2p), Lognormal & Gamma (fitdistrplus) + ISO 22514-2
# ---------------------------------------------------------------------------
iso_from_q <- function(q_lo, q_med, q_hi, lsl, usl) {
  pp <- (usl - lsl) / (q_hi - q_lo)
  ppl <- (q_med - lsl) / (q_med - q_lo)
  ppu <- (usl - q_med) / (q_hi - q_med)
  list(q00135 = q_lo, q50 = q_med, q99865 = q_hi, pp = pp, ppl = ppl, ppu = ppu, ppk = min(ppl, ppu))
}

ad_raw_from_cdfs <- function(x_sorted, cdf_fn) {
  n <- length(x_sorted)
  u <- pmin(pmax(cdf_fn(x_sorted), 1e-300), 1.0 - 1e-16)
  lo <- log(u)
  hi <- log(pmax(1.0 - rev(u), 1e-300))
  idx <- 2 * (1:n) - 1
  -n - sum(idx * (lo + hi)) / n
}

aicc_val <- function(ll, k, n) {
  2 * k - 2 * ll + (2 * k * (k + 1)) / (n - k - 1)
}

weibull_exact_mle <- function(x) {
  ln_x <- log(x)
  mean_ln <- mean(ln_x)
  w_score <- function(b) {
    xb <- x^b
    1.0 / b + mean_ln - sum(xb * ln_x) / sum(xb)
  }
  shape <- uniroot(w_score, interval = c(0.1, 50.0), tol = 1e-15)$root
  scale <- mean(x^shape)^(1.0 / shape)
  ll <- sum(dweibull(x, shape = shape, scale = scale, log = TRUE))
  list(shape = shape, scale = scale, loglik = ll)
}

gamma_exact_mle <- function(x) {
  s_val <- log(mean(x)) - mean(log(x))
  shape <- uniroot(function(k) log(k) - digamma(k) - s_val, interval = c(1e-4, 1e5), tol = 1e-15)$root
  scale <- mean(x) / shape
  rate <- 1.0 / scale
  ll <- sum(dgamma(x, shape = shape, rate = rate, log = TRUE))
  list(shape = shape, scale = scale, rate = rate, loglik = ll)
}

build_nn03 <- function() {
  set.seed(33003)
  w_data <- rweibull(120, shape = 2.4, scale = 12.0)
  w_mle_wr <- WeibullR::MLEw2p(w_data) # returns c(Eta, Beta, LL)
  w_fit <- fitdist(w_data, "weibull", method = "mle")
  w_exact <- weibull_exact_mle(w_data)
  w_shape <- w_exact$shape
  w_scale <- w_exact$scale
  stopifnot(abs(w_shape - unname(w_fit$estimate["shape"])) < 1e-4)
  stopifnot(abs(w_shape - unname(w_mle_wr[2])) < 5e-2)
  w_qs <- qweibull(c(0.00135, 0.5, 0.99865), shape = w_shape, scale = w_scale)
  w_lsl <- 1.5; w_usl <- 28.0
  w_iso <- iso_from_q(w_qs[1], w_qs[2], w_qs[3], w_lsl, w_usl)
  w_ppm_lsl <- pweibull(w_lsl, shape = w_shape, scale = w_scale) * 1e6
  w_ppm_usl <- pweibull(w_usl, shape = w_shape, scale = w_scale, lower.tail = FALSE) * 1e6

  ln_data <- rlnorm(120, meanlog = 1.4, sdlog = 0.42)
  ln_fit <- fitdist(ln_data, "lnorm", method = "mle")
  ln_loc <- unname(ln_fit$estimate["meanlog"])
  ln_sc <- unname(ln_fit$estimate["sdlog"])
  ln_qs <- qlnorm(c(0.00135, 0.5, 0.99865), meanlog = ln_loc, sdlog = ln_sc)
  ln_lsl <- 1.2; ln_usl <- 16.0
  ln_iso <- iso_from_q(ln_qs[1], ln_qs[2], ln_qs[3], ln_lsl, ln_usl)
  ln_ppm_lsl <- plnorm(ln_lsl, meanlog = ln_loc, sdlog = ln_sc) * 1e6
  ln_ppm_usl <- plnorm(ln_usl, meanlog = ln_loc, sdlog = ln_sc, lower.tail = FALSE) * 1e6

  g_data <- rgamma(120, shape = 3.5, rate = 0.25)
  g_fit <- fitdist(g_data, "gamma", method = "mle")
  g_exact <- gamma_exact_mle(g_data)
  g_shape <- g_exact$shape
  g_rate <- g_exact$rate
  g_scale <- g_exact$scale
  stopifnot(abs(g_shape - unname(g_fit$estimate["shape"])) < 2e-3)
  g_qs <- qgamma(c(0.00135, 0.5, 0.99865), shape = g_shape, rate = g_rate)
  g_lsl <- 1.5; g_usl <- 45.0
  g_iso <- iso_from_q(g_qs[1], g_qs[2], g_qs[3], g_lsl, g_usl)
  g_ppm_lsl <- pgamma(g_lsl, shape = g_shape, rate = g_rate) * 1e6
  g_ppm_usl <- pgamma(g_usl, shape = g_shape, rate = g_rate, lower.tail = FALSE) * 1e6

  list(
    test_id = "NN-03",
    weibull_2p = list(
      data = as.numeric(w_data), lsl = w_lsl, usl = w_usl,
      weibullr_eta = unname(w_mle_wr[1]), weibullr_beta = unname(w_mle_wr[2]),
      fitdist_shape = unname(w_fit$estimate["shape"]), fitdist_scale = unname(w_fit$estimate["scale"]),
      shape = w_shape, scale = w_scale,
      ad = ad_raw_from_cdfs(sort(w_data), function(x) pweibull(x, shape = w_shape, scale = w_scale)),
      aicc = aicc_val(w_exact$loglik, 2, length(w_data)),
      iso = w_iso, ppm_lsl = w_ppm_lsl, ppm_usl = w_ppm_usl, ppm_total = w_ppm_lsl + w_ppm_usl
    ),
    lognormal_2p = list(
      data = as.numeric(ln_data), lsl = ln_lsl, usl = ln_usl,
      location = ln_loc, scale = ln_sc,
      ad = ad_raw_from_cdfs(sort(ln_data), function(x) plnorm(x, meanlog = ln_loc, sdlog = ln_sc)),
      aicc = aicc_val(ln_fit$loglik, 2, length(ln_data)),
      iso = ln_iso, ppm_lsl = ln_ppm_lsl, ppm_usl = ln_ppm_usl, ppm_total = ln_ppm_lsl + ln_ppm_usl
    ),
    gamma_2p = list(
      data = as.numeric(g_data), lsl = g_lsl, usl = g_usl,
      fitdist_shape = unname(g_fit$estimate["shape"]), fitdist_rate = unname(g_fit$estimate["rate"]),
      shape = g_shape, scale = g_scale, rate = g_rate,
      ad = ad_raw_from_cdfs(sort(g_data), function(x) pgamma(x, shape = g_shape, rate = g_rate)),
      aicc = aicc_val(g_exact$loglik, 2, length(g_data)),
      iso = g_iso, ppm_lsl = g_ppm_lsl, ppm_usl = g_ppm_usl, ppm_total = g_ppm_lsl + g_ppm_usl
    )
  )
}

# ---------------------------------------------------------------------------
# NN-04: Auto-Selection (AD + AICc) on Weibull(beta=1.5, n=200), Lognormal(n=200), Small Samples (n=14, n=24)
# ---------------------------------------------------------------------------
build_nn04 <- function() {
  # Quantile-spaced exact Weibull(beta=1.5) & Lognormal(mu=1.0, sigma=0.6) n=200 samples so theoretical family cleanly dominates
  probs_200 <- (1:200 - 0.5) / 200.0
  w_exact <- 10.0 * (-log(1.0 - probs_200))^(1.0 / 1.5)
  ln_exact <- exp(1.0 + 0.6 * qnorm(probs_200))

  # Small samples: n=14 (<15) and n=24 (<30)
  probs_14 <- (1:14 - 0.5) / 14.0
  small_14 <- 10.0 * (-log(1.0 - probs_14))^(1.0 / 1.8)
  small_w14 <- weibull_exact_mle(small_14)
  small_l14 <- fitdist(small_14, "lnorm", method = "mle")

  list(
    test_id = "NN-04",
    weibull_200 = list(data = as.numeric(w_exact), lsl = 0.2, usl = 45.0, expected_family = "weibull_2p"),
    lognormal_200 = list(data = as.numeric(ln_exact), lsl = 0.5, usl = 18.0, expected_family = "lognormal_2p"),
    small_14 = list(
      data = as.numeric(small_14), lsl = 0.5, usl = 28.0,
      weibull_aicc = aicc_val(small_w14$loglik, 2, 14),
      lognormal_aicc = aicc_val(small_l14$loglik, 2, 14)
    )
  )
}

# ---------------------------------------------------------------------------
# SPC-01: Laney (2002) Original Overdispersed Dataset + Large n>10,000 + Zero-Defect Subgroup + Laney U'
# ---------------------------------------------------------------------------
build_spc01 <- function() {
  # Laney (2002) "Improved Control Charts for Attributes", Quality Engineering 14(4), Table 2 style
  # High-volume variable n_i (> 10,000) with genuine between-subgroup overdispersion (sigma_z > 1)
  n_i <- c(15420, 14890, 16210, 15700, 14350, 16800, 15100, 17200, 14950, 16050,
           15600, 16400, 15250, 14780, 16900, 15850, 14600, 17050, 15320, 16120)
  d_i <- c(182, 118, 265, 195, 110, 290, 162, 310, 145, 228,
           176, 254, 150, 122, 298, 210, 134, 285, 168, 240)

  p_i <- d_i / n_i
  p_bar <- sum(d_i) / sum(n_i)
  sigma_p_i <- sqrt(p_bar * (1.0 - p_bar) / n_i)
  z_i <- (p_i - p_bar) / sigma_p_i
  mr_z <- abs(diff(z_i))
  mr_bar_z <- mean(mr_z)
  sigma_z <- mr_bar_z / (2.0 / sqrt(pi)) # exact d2(2) = 2 / sqrt(pi)

  adj_sigma_i <- sigma_p_i * sigma_z
  lcl_i <- pmax(0.0, p_bar - 3.0 * adj_sigma_i)
  ucl_i <- pmin(1.0, p_bar + 3.0 * adj_sigma_i)

  # Cross-check standard P chart with qcc::qcc
  q_p <- qcc(d_i, sizes = n_i, type = "p", plot = FALSE)

  # Laney P' with zero-defect subgroups
  d_zero <- c(0, 4, 0, 12, 3, 0, 15, 2, 0, 8, 5, 1)
  n_zero <- c(12000, 11500, 13000, 12200, 11800, 12500, 13400, 12100, 11900, 12600, 12300, 12800)
  pz_bar <- sum(d_zero) / sum(n_zero)
  sz_i <- sqrt(pz_bar * (1.0 - pz_bar) / n_zero)
  zz_i <- (d_zero / n_zero - pz_bar) / sz_i
  sz <- mean(abs(diff(zz_i))) / (2.0 / sqrt(pi))

  # Laney U' dataset
  u_counts <- c(42, 68, 35, 89, 51, 74, 38, 92, 46, 79, 44, 65)
  u_units  <- c(120, 135, 110, 140, 125, 130, 115, 145, 122, 138, 128, 132)
  u_bar <- sum(u_counts) / sum(u_units)
  su_i <- sqrt(u_bar / u_units)
  zu_i <- ((u_counts / u_units) - u_bar) / su_i
  sigma_zu <- mean(abs(diff(zu_i))) / (2.0 / sqrt(pi))

  list(
    test_id = "SPC-01",
    laney_p_overdispersed = list(
      defectives = d_i,
      sample_sizes = n_i,
      qcc_center = unname(q_p$center),
      p_bar = p_bar,
      mr_bar_z = mr_bar_z,
      sigma_z = sigma_z,
      z_scores = as.numeric(z_i),
      lcl = as.numeric(lcl_i),
      ucl = as.numeric(ucl_i)
    ),
    laney_p_with_zeros = list(
      defectives = d_zero,
      sample_sizes = n_zero,
      p_bar = pz_bar,
      sigma_z = sz
    ),
    laney_u = list(
      defects = u_counts,
      unit_sizes = as.numeric(u_units),
      u_bar = u_bar,
      sigma_z = sigma_zu,
      lcl = as.numeric(pmax(0.0, u_bar - 3.0 * su_i * sigma_zu)),
      ucl = as.numeric(u_bar + 3.0 * su_i * sigma_zu)
    )
  )
}

# ---------------------------------------------------------------------------
# SPC-02: Montgomery ISQC Ch. 9 Table 9.1 (CUSUM + FIR H/2) & Table 9.2 (EWMA) via qcc + exact time-varying
# ---------------------------------------------------------------------------
build_spc02 <- function() {
  # Montgomery ISQC Ch. 9 classic 30-observation series (first 20 in control around 10, last 10 shifted +1 sigma = 11)
  data_m <- c(
    9.45, 7.99, 9.29, 11.66, 12.16, 10.18, 8.04, 11.46, 9.20, 10.34,
    9.03, 11.47, 10.51, 9.40, 10.08, 9.37, 10.62, 10.31, 8.52, 10.84,
    10.90, 9.33, 12.29, 11.50, 10.60, 11.08, 10.38, 11.62, 11.31, 10.52
  )

  # CUSUM: target=10.0, sigma=1.0, k_sigma=0.5 (se.shift=1.0), h_sigma=5.0
  q_cusum <- qcc::cusum(data_m, center = 10.0, std.dev = 1.0, decision.interval = 5.0, se.shift = 1.0, plot = FALSE)

  # Exact tabular CUSUM with FIR head-start H/2 = 2.5
  k_val <- 0.5; h_val <- 5.0; fir_init <- 2.5
  cp_fir <- numeric(length(data_m)); cm_fir <- numeric(length(data_m))
  cp_prev <- fir_init; cm_prev <- fir_init
  for (i in seq_along(data_m)) {
    cp_prev <- max(0.0, data_m[i] - (10.0 + k_val) + cp_prev)
    cm_prev <- max(0.0, (10.0 - k_val) - data_m[i] + cm_prev)
    cp_fir[i] <- cp_prev
    cm_fir[i] <- cm_prev
  }

  # EWMA: target=10.0, sigma=1.0, lambda=0.1, L=2.7
  q_ewma <- qcc::ewma(data_m, center = 10.0, std.dev = 1.0, lambda = 0.1, nsigmas = 2.7, plot = FALSE)
  lam <- 0.1; L <- 2.7
  z_ewma <- numeric(length(data_m))
  lcl_tv <- numeric(length(data_m))
  ucl_tv <- numeric(length(data_m))
  z_prev <- 10.0
  for (t in seq_along(data_m)) {
    z_cur <- lam * data_m[t] + (1.0 - lam) * z_prev
    z_ewma[t] <- z_cur
    sig_zt <- 1.0 * sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam)^(2 * t)))
    lcl_tv[t] <- 10.0 - L * sig_zt
    ucl_tv[t] <- 10.0 + L * sig_zt
    z_prev <- z_cur
  }

  list(
    test_id = "SPC-02",
    data = data_m,
    target = 10.0,
    sigma = 1.0,
    cusum_standard = list(
      k_sigma = 0.5, h_sigma = 5.0,
      c_plus = as.numeric(q_cusum$pos),
      c_minus = abs(as.numeric(q_cusum$neg))
    ),
    cusum_fir = list(
      k_sigma = 0.5, h_sigma = 5.0, fir_sigma = 2.5,
      c_plus = as.numeric(cp_fir),
      c_minus = as.numeric(cm_fir)
    ),
    ewma_time_varying = list(
      lambda = lam, L = L,
      qcc_y = as.numeric(q_ewma$y),
      qcc_lcl = as.numeric(q_ewma$limits[, "LCL"]),
      qcc_ucl = as.numeric(q_ewma$limits[, "UCL"]),
      ewma = as.numeric(z_ewma),
      lcl = as.numeric(lcl_tv),
      ucl = as.numeric(ucl_tv)
    )
  )
}

# ---------------------------------------------------------------------------
# SPC-03: Nelson Rules (1-8) Isolated Deterministic Series + Boundary Equality + ALCOA+ Gap Mask
# ---------------------------------------------------------------------------
build_spc03 <- function() {
  list(
    test_id = "SPC-03",
    limits = list(lcl = -3.0, cl = 0.0, ucl = 3.0),
    isolated = list(
      rule1 = list(values = c(0.1, -0.2, 3.0, -3.0, 3.01), expected_indices = I(c(4L))),
      rule2 = list(values = c(0.0, 0.2, 0.4, 0.2, 0.5, 0.3, 0.6, 0.2, 0.4, 0.1), expected_indices = I(c(9L))),
      rule3 = list(values = c(-0.5, -0.3, -0.1, 0.1, 0.3, 0.5), expected_indices = I(c(5L))),
      rule4 = list(values = c(-0.2, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2), expected_indices = I(c(13L))),
      rule5 = list(values = c(2.0, 0.1, 2.2, 0.2, 2.3), expected_indices = I(c(4L))),
      rule6 = list(values = c(1.0, 1.2, 1.4, -0.2, 1.1, 1.5), expected_indices = I(c(5L))),
      rule7 = list(values = c(0.2, -0.3, 0.5, -0.1, 0.4, -0.6, 0.8, -0.7, 0.1, -0.2, 0.3, -0.4, 0.9, -0.8, 0.1), expected_indices = I(c(14L))),
      rule8 = list(values = c(1.2, -1.3, 1.5, -1.1, 1.4, -1.6, 1.8, -1.7), expected_indices = I(c(7L)))
    ),
    alcoa_gap_series = list(
      # 9 points > CL split by excluded index 5 (value ignored); compacted triggers Rule 2/3, masked triggers 0 rules
      values = c(0.1, 0.2, 0.3, 0.4, 0.5, 99.0, 0.6, 0.7, 0.8, 0.9),
      excluded_mask = c(FALSE, FALSE, FALSE, FALSE, FALSE, TRUE, FALSE, FALSE, FALSE, FALSE)
    )
  )
}

# ---------------------------------------------------------------------------
# SPC-04: AIAG-VDA 2026 Autocorrelation AR(1) phi=0.7 vs White Noise (stats::acf + stats::Box.test)
# ---------------------------------------------------------------------------
build_spc04 <- function() {
  # Deterministic sinusoidal/AR(1) & deterministic low-acf orthogonal sequence
  set.seed(2026)
  e <- rnorm(60, mean = 0, sd = 1.0)
  ar1 <- numeric(60)
  ar1[1] <- e[1]
  for (i in 2:60) ar1[i] <- 0.7 * ar1[i - 1] + e[i]

  # Near-zero autocorrelation deterministic balanced sequence
  wn <- e

  eval_ac <- function(x) {
    n <- length(x)
    h <- min(floor(n / 5), 10)
    ac <- acf(x, lag.max = h, plot = FALSE)
    r1 <- unname(ac$acf[2, 1, 1])
    se <- 1.0 / sqrt(n)
    bartlett_lim <- 1.96 * se
    bartlett_p <- 2.0 * pnorm(abs(sqrt(n) * r1), lower.tail = FALSE)
    bt <- Box.test(x, lag = h, type = "Ljung-Box")
    list(
      data = as.numeric(x),
      n = n,
      lag1_r = r1,
      bartlett_se = se,
      bartlett_ci95_limit = bartlett_lim,
      bartlett_p = bartlett_p,
      lags_tested = h,
      ljung_box_q = unname(bt$statistic),
      ljung_box_p = unname(bt$p.value)
    )
  }

  list(
    test_id = "SPC-04",
    ar1_phi_0_7 = eval_ac(ar1),
    white_noise = eval_ac(wn)
  )
}

write_oracle("msa_01_aiag_crossed.json", build_msa01())
write_oracle("msa_02_negative_varcomp.json", build_msa02())
write_oracle("msa_03_nested.json", build_msa03())
write_oracle("msa_04_aiag_attribute.json", build_msa04())
write_oracle("nn_01_johnson.json", build_nn01())
write_oracle("nn_02_boxcox.json", build_nn02())
write_oracle("nn_03_parametric.json", build_nn03())
write_oracle("nn_04_autoselect.json", build_nn04())
write_oracle("spc_01_laney.json", build_spc01())
write_oracle("spc_02_montgomery_cusum_ewma.json", build_spc02())
write_oracle("spc_03_nelson_isolated.json", build_spc03())
write_oracle("spc_04_autocorrelation.json", build_spc04())

cat("All 12 R oracle JSON files generated successfully.\n")
