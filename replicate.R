# Day 14b: INDEPENDENT R replication of the Python engine's key numbers (Deliverable 4).
# Run from the project root:
#   python build_excel_workbook.py
#   Rscript replicate_updated.R
#   python build_excel_workbook.py
#
# Needs R >= 4.0 and packages: sandwich, lmtest
#
# Recomputes:
#   1. Fama-MacBeth regressions with Newey-West t-statistics
#   2. Out-of-sample rank IC, IC-IR, non-overlapping t-stat, hit rate
#   3. Equal-weight ensemble cross-check
#   4. Decile back-test
#   5. Calibration and conformal metrics
#   6. R-side rank IC and D10-D1 metrics for the exact Excel sample
#
# Outputs:
#   r_validation/cross_check_python_r.csv
#   r_validation/r_excel_sample.csv

suppressMessages({
  library(sandwich)
  library(lmtest)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args) >= 1) args[1] else "r_validation"
ref <- read.csv(file.path(dir, "python_reference.csv"), stringsAsFactors = FALSE)
res <- list()
add <- function(test, name, value) {
  res[[length(res) + 1]] <<- data.frame(
    test = test,
    name = name,
    r_value = as.numeric(value)
  )
}
H <- 21

## ---------- 1. Fama-MacBeth with Newey-West ----------
fm <- read.csv(file.path(dir, "fm_input.csv.gz"), stringsAsFactors = FALSE)
feat <- setdiff(names(fm), c("date", "symbol", "rel_ret"))
by_date <- split(fm, fm$date)
betas <- do.call(rbind, lapply(by_date, function(g) {
  if (nrow(g) < 30) return(NULL)
  X <- cbind(1, as.matrix(g[, feat]))
  lm.fit(X, g$rel_ret)$coefficients[-1]
}))
colnames(betas) <- feat

for (f in feat) {
  m <- lm(betas[, f] ~ 1)
  tt <- coeftest(
    m,
    vcov. = NeweyWest(m, lag = 20, prewhite = FALSE, adjust = FALSE)
  )[1, "t value"]
  add("fama_macbeth", paste0(f, "_mean_beta"), mean(betas[, f]))
  add("fama_macbeth", paste0(f, "_t_NW"), tt)
}

## ---------- 2. rank IC ----------
d <- read.csv(file.path(dir, "ic_input.csv.gz"), stringsAsFactors = FALSE)
d <- d[order(d$date, d$symbol), ]

ic_by_date <- function(score, ret, date, min_n = 30) {
  idx <- split(seq_along(score), date)
  vapply(idx, function(i) {
    if (length(i) < min_n) NA_real_ else
      suppressWarnings(cor(score[i], ret[i], method = "spearman"))
  }, numeric(1))
}

ic_stats <- function(ic) {
  ic <- ic[!is.na(ic)]
  no <- ic[seq(1, length(ic), by = H)]
  c(
    mean_ic = mean(ic),
    ic_ir = mean(ic) / (sd(ic) + 1e-12),
    t_nonoverlap = mean(no) / (sd(no) / sqrt(length(no))),
    hit = mean(ic > 0)
  )
}

for (sc in c("ens_equal", "lgb_lambdarank")) {
  s <- ic_stats(ic_by_date(d[[sc]], d$fwd_ret, d$date))
  for (k in names(s)) add("rank_ic", paste0(sc, "_", k), s[[k]])
}

## ---------- 3. ensemble cross-check ----------
learners <- intersect(
  c("logistic", "lgb_lambdarank", "lgb_xendcg", "lgb_pointwise",
    "random_forest", "xgb_pairwise"),
  names(d)
)
rk <- sapply(learners, function(l) {
  ave(
    d[[l]], d$date,
    FUN = function(x) rank(x, ties.method = "average") / length(x) - 0.5
  )
})
d$ens_r <- rowMeans(rk)
add(
  "ensemble_check",
  "max_abs_diff_vs_exported_ens_equal",
  max(abs(d$ens_r - d$ens_equal))
)
add("ensemble_check", "n_learners_averaged", length(learners))
s <- ic_stats(ic_by_date(d$ens_r, d$fwd_ret, d$date))
add("ensemble_check", "ic_of_R_rebuilt_ensemble", s[["mean_ic"]])

## ---------- 4. deciles ----------
qcut10 <- function(x) {
  r <- rank(x, ties.method = "first")
  cut(
    r,
    quantile(r, seq(0, 1, 0.1)),
    include.lowest = TRUE,
    labels = FALSE
  )
}

dates <- sort(unique(d$date))
reb <- dates[seq(1, length(dates), by = H)]
dec <- do.call(rbind, lapply(reb, function(dt) {
  g <- d[
    d$date == dt & !is.na(d$ens_equal) & !is.na(d$fwd_ret),
  ]
  if (nrow(g) < 50) return(NULL)
  tapply(g$fwd_ret, qcut10(g$ens_equal), mean)
}))
dm <- colMeans(dec)
for (i in 1:10) add("deciles", paste0("D", i), dm[i])
add("deciles", "LS_gross", mean(dec[, 10] - dec[, 1]))

## ---------- 5. calibration + conformal ----------
n <- length(dates)
a_end <- (n * 2) %/% 5
b_end <- (n * 3) %/% 5
A <- dates[1:a_end]
B <- dates[(a_end + H + 1):b_end]
C <- dates[(b_end + H + 1):n]

dA <- d[d$date %in% A, ]
dB <- d[d$date %in% B, ]
dC <- d[d$date %in% C, ]

fit <- glm(label ~ ens_equal, data = dA, family = binomial)
pB <- predict(fit, dB, type = "response")
pC <- predict(fit, dC, type = "response")
yB <- dB$label
yC <- dC$label

ece <- function(p, y, bins = 10) {
  b <- cut(
    rank(p, ties.method = "first"),
    quantile(rank(p, ties.method = "first"), seq(0, 1, 1 / bins)),
    include.lowest = TRUE,
    labels = FALSE
  )
  t <- data.frame(p = p, y = y, b = b)
  conf <- tapply(t$p, t$b, mean)
  acc <- tapply(t$y, t$b, mean)
  nn <- tapply(t$y, t$b, length)
  sum(nn / sum(nn) * abs(acc - conf))
}

add("calibration_conformal", "platt_slope", coef(fit)[["ens_equal"]])
add("calibration_conformal", "platt_intercept", coef(fit)[["(Intercept)"]])
add("calibration_conformal", "ece_C", ece(pC, yC))

conf_index <- function(n, alpha = 0.2) {
  min(n, ceiling((n + 1) * (1 - alpha) - 1e-12))
}
sB <- ifelse(yB == 1, 1 - pB, pB)
q_all <- sort(sB)[conf_index(length(sB))]
sets <- function(q_row) {
  admit <- (1 - pC) <= q_row + 1e-12
  l0 <- pC <= q_row + 1e-12
  list(
    cover = ifelse(yC == 1, admit, l0),
    admit = admit
  )
}

m1 <- sets(rep(q_all, length(pC)))
add("calibration_conformal", "marginal_coverage", mean(m1$cover))
add("calibration_conformal", "marginal_admit", mean(m1$admit))

qs <- sapply(unique(dC$sector), function(g) {
  m <- dB$sector == g
  if (sum(m) >= 30) sort(sB[m])[conf_index(sum(m))] else q_all
})
m2 <- sets(unname(qs[dC$sector]))
add("calibration_conformal", "mondrian_coverage", mean(m2$cover))
add("calibration_conformal", "mondrian_admit", mean(m2$admit))
add(
  "calibration_conformal",
  "mondrian_min_sector_cov",
  min(tapply(m2$cover, dC$sector, mean))
)

## ---------- 6. Excel sample metrics ----------
# The workbook builder must be run once BEFORE this script so that
# r_validation/excel_sample_scores.csv exists.
sample_file <- file.path(dir, "excel_sample_scores.csv")

if (file.exists(sample_file)) {
  excel_sample <- read.csv(sample_file, stringsAsFactors = FALSE)

  required_sample_cols <- c("date", "symbol")
  if (!all(required_sample_cols %in% names(excel_sample))) {
    stop("excel_sample_scores.csv must contain date and symbol columns.")
  }

  # Normalize keys and match the exact date/symbol sample against R input.
  d$date_key <- as.character(d$date)
  d$symbol_key <- as.character(d$symbol)
  excel_sample$date_key <- as.character(excel_sample$date)
  excel_sample$symbol_key <- as.character(excel_sample$symbol)

  d$key <- paste(d$date_key, d$symbol_key, sep = "|")
  excel_sample$key <- paste(
    excel_sample$date_key,
    excel_sample$symbol_key,
    sep = "|"
  )

  idx <- match(excel_sample$key, d$key)

  if (anyNA(idx)) {
    missing_keys <- excel_sample$key[is.na(idx)]
    stop(
      paste0(
        "Could not match ", length(missing_keys),
        " Excel sample date/symbol rows to ic_input.csv.gz. ",
        "First missing key: ", missing_keys[1]
      )
    )
  }

  excel_sample$r_score <- d$ens_equal[idx]
  excel_sample$r_ret <- d$fwd_ret[idx]

  r_sample_values <- list()

  for (dt in unique(excel_sample$date_key)) {
    g <- excel_sample[excel_sample$date_key == dt, ]

    valid <- is.finite(g$r_score) & is.finite(g$r_ret)
    g <- g[valid, ]

    if (nrow(g) < 10) {
      stop(paste("Too few valid R observations for Excel sample date", dt))
    }

    rank_ic <- suppressWarnings(
      cor(g$r_score, g$r_ret, method = "spearman")
    )

    # Use the same rank-based 10-group assignment as the workbook's
    # sample decile calculations: D10 is the highest score group.
    ranks <- rank(g$r_score, ties.method = "first")
    deciles <- pmin(10, ceiling(ranks * 10 / nrow(g)))

    if (!any(deciles == 1) || !any(deciles == 10)) {
      stop(paste("Could not form D1 and D10 for sample date", dt))
    }

    ls_return <- mean(g$r_ret[deciles == 10]) -
      mean(g$r_ret[deciles == 1])

    r_sample_values[[length(r_sample_values) + 1]] <- data.frame(
      name = paste0("rank_ic_", dt),
      r_value = rank_ic
    )
    r_sample_values[[length(r_sample_values) + 1]] <- data.frame(
      name = paste0("ls_", dt),
      r_value = ls_return
    )
  }

  write.csv(
    do.call(rbind, r_sample_values),
    file.path(dir, "r_excel_sample.csv"),
    row.names = FALSE
  )
  cat("\nR Excel sample metrics exported to r_excel_sample.csv\n")
} else {
  warning(
    "excel_sample_scores.csv not found. Run python build_excel_workbook.py first."
  )
}

## ---------- compare with Python ----------
r <- do.call(rbind, res)
cmp <- merge(ref, r, by = c("test", "name"), all = TRUE, sort = FALSE)
cmp$abs_diff <- abs(cmp$python_value - cmp$r_value)

tol <- c(
  fama_macbeth = 1e-3,
  rank_ic = 1e-6,
  ensemble_check = 1e-6,
  deciles = 1e-6,
  calibration_conformal = 2e-3
)
cmp$tolerance <- tol[cmp$test]
cmp$tolerance[grepl("_mean_beta$", cmp$name)] <- 1e-6

cmp$status <- ifelse(
  is.na(cmp$python_value),
  "R only (no Python counterpart)",
  ifelse(
    is.na(cmp$abs_diff),
    "MISSING IN R",
    ifelse(cmp$abs_diff <= cmp$tolerance, "PASS", "CHECK")
  )
)
cmp$status[
  cmp$name == "max_abs_diff_vs_exported_ens_equal"
] <- ifelse(
  cmp$r_value[cmp$name == "max_abs_diff_vs_exported_ens_equal"] < 1e-6,
  "PASS",
  "CHECK"
)

write.csv(
  cmp,
  file.path(dir, "cross_check_python_r.csv"),
  row.names = FALSE
)

options(width = 160, digits = 6)
print(
  cmp[, c("test", "name", "python_value", "r_value", "abs_diff", "status")],
  row.names = FALSE
)
cat(sprintf(
  "\n%d comparisons: %d PASS, %d CHECK, %d other\n",
  nrow(cmp),
  sum(cmp$status == "PASS"),
  sum(cmp$status == "CHECK"),
  sum(!cmp$status %in% c("PASS", "CHECK"))
))
