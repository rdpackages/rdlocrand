library(rdlocrand)

quiet <- function(expr) {
  value <- NULL
  invisible(capture.output(value <- suppressWarnings(force(expr))))
  value
}
equal <- function(actual, expected, tolerance = 1e-10) {
  stopifnot(isTRUE(all.equal(unname(actual), unname(expected),
                             tolerance = tolerance, check.attributes = FALSE)))
}

# Window boundaries must describe the observations used in the tests.
R <- c(-(1:40), (0:39) + 0.5)
set.seed(1)
X <- matrix(rnorm(80), 80, 1)
out <- quiet(rdwinselect(R, X, nwindows = 3, approx = TRUE))
equal(out$results[1, 4:7], c(10, 10, -10, 10))
for (wmin in list(10, c(-10, 10))) {
  out <- quiet(rdwinselect(R, X, wmin = wmin, wasymmetric = TRUE,
                           nwindows = 3, approx = TRUE))
  for (j in seq_len(nrow(out$results))) {
    lo <- out$results[j, 6]; hi <- out$results[j, 7]
    equal(out$results[j, 4:5], c(sum(R >= lo & R < 0), sum(R >= 0 & R <= hi)))
  }
}
R <- c(rep(-(1:10), each = 3), rep((0:9) + 0.5, each = 2))
set.seed(3)
X <- matrix(rnorm(50), 50, 1)
out <- quiet(rdwinselect(R, X, wmasspoints = TRUE, nwindows = 3, approx = TRUE))
equal(out$results[, 4:7], cbind(3*(1:3), 2*(1:3), -(1:3), (0:2)+0.5))
stopifnot(is.finite(out$results[1, 1]))

# KS must agree with the empirical CDF definition, including mixed and binary ties.
ks <- getFromNamespace('ksmirnov.statistic', 'rdlocrand')
cases <- list(list(c(0,0,0,1,1), c(0,0,0,1,1)),
              list(c(0,0,0,1), c(0,1,1,1)),
              list(c(-1,-1,0,2), c(-1,0,0,2,2)),
              list(c(-1.2,-.4,.1,.7,1.5), c(-1.1,-.8,.2,.4,1,1.7)))
set.seed(41)
for (i in 1:40) cases[[length(cases)+1]] <- list(sample(0:3, 7, TRUE), sample(0:3, 9, TRUE))
for (pair in cases) {
  ref <- suppressWarnings(ks.test(pair[[1]], pair[[2]])$statistic)
  equal(ks(pair[[1]], pair[[2]]), ref)
  equal(ks(pair[[2]], pair[[1]]), ref)
}
set.seed(5)
R <- runif(60, -1, 1)
Y <- rbinom(60, 1, .3 + .2*(R >= 0))
D <- as.numeric(R >= 0)
ref_stat <- function(y, d) suppressWarnings(unname(ks.test(y[d == 0], y[d == 1])$statistic))
for (seed in c(1, 3, 10)) {
  set.seed(seed)
  observed <- ref_stat(Y, D)
  simulated <- replicate(199, ref_stat(Y, sample(D)))
  expected <- mean(simulated >= observed)
  out <- quiet(rdrandinf(Y, R, wl = -1, wr = 1, statistic = 'ksmirnov', reps = 199, seed = seed))
  equal(out$p.value, expected)
  out <- quiet(rdrandinf(Y, R, wl = -1, wr = 1, statistic = 'all', reps = 199, seed = seed))
  equal(out$p.value[2], expected)
}

# Approximate polynomial balance tests agree with an independent full regression.
set.seed(9)
R <- runif(400, -5, 5)
X <- cbind(sample(1:3, 400, TRUE), rpois(400, 2), rpois(400, 1))
for (p in c(0, 1, 2)) for (kernel in c('uniform', 'triangular', 'epan')) {
  out <- quiet(rdwinselect(R, X, wmin = .5, wstep = .25, nwindows = 4,
                           approx = TRUE, p = p, kernel = kernel, vce = "HC2"))
  for (j in 1:4) {
    w <- out$results[j, 7]
    inside <- abs(R) <= w
    r <- R[inside]; d <- as.numeric(r >= 0)
    weights <- switch(kernel, uniform = rep(1, length(r)),
                      triangular = 1 - abs(r/w), epan = .75*(1-(r/w)^2))
    weights[weights == 0] <- .Machine$double.eps
    ref <- sapply(1:ncol(X), function(k) {
      y <- X[inside, k]
      if (p == 0) fit <- lm(y ~ d, weights = weights)
      else {
        powers <- outer(r, seq_len(p), '^')
        fit <- lm(y ~ d * powers, weights = weights)
      }
      se <- sqrt(sandwich::vcovHC(fit, type = 'HC2')['d','d'])
      2*pnorm(-abs(coef(fit)['d']/se))
    })
    equal(out$results[j, 1], min(ref))
  }
}

# The large-sample rank-sum p-value accounts for ties, alone and with statistic='all'.
R <- c(-(1:30), 0:29)
set.seed(1)
for (Y in list(rbinom(60, 1, ifelse(R >= 0, .35, .12)), sample(1:5, 60, TRUE), rnorm(60))) {
  expected <- wilcox.test(Y[R >= 0], Y[R < 0], exact = FALSE, correct = FALSE)$p.value
  one <- quiet(rdrandinf(Y, R, wl = -30, wr = 29, statistic = 'ranksum', reps = 20))
  all <- quiet(rdrandinf(Y, R, wl = -30, wr = 29, statistic = 'all', reps = 20))
  equal(one$asy.pvalue, expected)
  equal(all$asy.pvalue[3], expected)
}
constant <- quiet(rdrandinf(rep(1, 60), R, wl = -30, wr = 29, statistic = 'all', reps = 20))
equal(constant$p.value[3], 1)
equal(quiet(rdrandinf(rep(1, 60), R, wl = -30, wr = 29, statistic = 'ranksum', reps = 20))$p.value, 1)

# Nonzero sharp nulls use the same regression and HC2 variance as zero nulls.
set.seed(2)
R <- runif(80, -1, 1)
D <- as.numeric(R >= 0)
Y <- 2*D + rnorm(80)
for (p in c(1, 2)) for (kernel in c('uniform', 'triangular', 'epan')) {
  weights <- switch(kernel, uniform = rep(1, length(R)),
                    triangular = 1-abs(R), epan = .75*(1-R^2))
  powers <- outer(R, seq_len(p), '^')
  fit <- lm(Y ~ D * powers, weights = weights)
  se <- sqrt(sandwich::vcovHC(fit, type = 'HC2')['D','D'])
  for (tau in c(0, 2, unname(coef(fit)['D']))) {
    out <- quiet(rdrandinf(Y, R, wl = -1, wr = 1, p = p, kernel = kernel,
                          nulltau = tau, reps = 29, vce = "HC2"))
    equal(out$asy.pvalue, 2*pnorm(-abs((coef(fit)['D']-tau)/se)))
  }
}

# Units on the window ends have zero kernel weight, so keeping or dropping them gives
# the same large-sample inference. The explicit HC2 formula does not use sandwich.
R <- rep(seq(-10, 10), each = 6)/10
D <- as.numeric(R >= 0)
set.seed(4)
Tr <- as.numeric(runif(length(R)) < ifelse(D == 1, .8, .2))
Y <- 1 + R + Tr + rnorm(length(R))
inside <- abs(R) < .5
hc2 <- function(y, w) {
  u <- w*(y-sum(w*y)/sum(w))
  sum(u^2/(1-w/sum(w)))/sum(w)^2
}
for (kernel in c('triangular', 'epan')) {
  test <- function(keep, ...)
    quiet(rdrandinf(Y[keep], R[keep], wl = -.5, wr = .5, kernel = kernel, reps = 20, ...))
  w <- switch(kernel, triangular = 1-abs(R)/.5, epan = .75*(1-(R/.5)^2))
  treated <- inside & D == 1
  control <- inside & D == 0
  se <- sqrt(hc2(Y[treated], w[treated]) + hc2(Y[control], w[control]))
  estimate <- weighted.mean(Y[treated], w[treated]) - weighted.mean(Y[control], w[control])
  all <- test(TRUE)
  equal(all$obs.stat, estimate)
  equal(all$asy.pvalue, 2*pnorm(-abs(estimate/se)))

  # A nonzero null exercises the treatment adjustment in the AR test.
  ar <- test(TRUE, fuzzy = list(Tr, 'ar'), nulltau = .4)
  ar.drop <- test(inside, fuzzy = list(Tr[inside], 'ar'), nulltau = .4)
  equal(ar$obs.stat, ar.drop$obs.stat)
  equal(ar$asy.pvalue, ar.drop$asy.pvalue)

  # Request the interval explicitly and check its endpoints against the
  # just-identified IV variance, using only positive weights in the HC1 factor.
  iv <- test(TRUE, fuzzy = list(Tr, 'tsls'), ci = .05)
  iv.drop <- test(inside, fuzzy = list(Tr[inside], 'tsls'), ci = .05)
  equal(iv$obs.stat, iv.drop$obs.stat)
  equal(iv$asy.pvalue, iv.drop$asy.pvalue)
  equal(iv$ci, iv.drop$ci)
  z <- cbind(1, D[inside])
  x <- cbind(1, Tr[inside])
  bread <- solve(crossprod(z, w[inside]*x))
  beta <- bread %*% crossprod(z, w[inside]*Y[inside])
  scores <- z * (w[inside]*drop(Y[inside] - x %*% beta))
  V <- bread %*% crossprod(scores) %*% t(bread) * nrow(z)/(nrow(z)-2)
  equal(as.numeric(iv$ci), beta[2] + c(-1,1)*qnorm(.975)*sqrt(V[2,2]))
}

# Calls with fixed seeds remain reproducible and preserve the caller's RNG state.
set.seed(902)
before <- .Random.seed
one <- quiet(rdrandinf(Y, R, wl = -1, wr = 1, reps = 29, seed = 10))
stopifnot(identical(before, .Random.seed))
two <- quiet(rdrandinf(Y, R, wl = -1, wr = 1, reps = 29, seed = 10))
equal(one$p.value, two$p.value)

# Assignments with the same statistic must stay tied after rounding, so rescaling
# the outcome cannot change a randomization p-value. In integer units the sums are
# exact, which gives the reference value.
R <- c(-(1:8), 0:7)
D <- as.numeric(R >= 0)
for (seed in 1:10) {
  set.seed(seed)
  y.int <- sample(1:7, 16, TRUE)
  set.seed(666)
  gap <- replicate(300, {d <- sample(D); abs(sum(y.int[d == 1])-sum(y.int[d == 0]))})
  expected <- mean(gap >= abs(sum(y.int[D == 1])-sum(y.int[D == 0])))
  out <- quiet(rdrandinf(y.int/10, R, wl = -8, wr = 7, reps = 300))
  equal(out$p.value, expected)
}

# The same holds for the KS statistic: n0*n1*KS is an integer.
R <- c(-(1:15), 0:24)
D <- as.numeric(R >= 0)
for (seed in 1:10) {
  set.seed(seed)
  y <- rnorm(40)+.6*D
  ks.int <- function(d) round(15*25*ks(y[d == 0], y[d == 1]))
  set.seed(666)
  expected <- mean(replicate(300, ks.int(sample(D))) >= ks.int(D))
  out <- quiet(rdrandinf(y, R, wl = -15, wr = 24, statistic = 'ksmirnov', reps = 300))
  equal(out$p.value, expected)
}

# One extreme draw must not inflate the tolerance: 51 of 100 are >= 50.
equal(rdlocrand:::rdlocrand_randomization_pvalue(c(1:99, 1e32), 50), .51)

# Include singleton groups but exclude empty groups from the p-value and interval.
set.seed(2)
Y <- rnorm(8)
R <- -4:3
set.seed(666)
diffs <- replicate(2000, {
  d <- runif(8) <= .5
  if (any(d) && !all(d)) mean(Y[d])-mean(Y[!d]) else NA_real_
})
obs <- mean(Y[R>=0])-mean(Y[R<0])
out <- quiet(rdrandinf(Y, R, wl = -4, wr = 3, reps = 2000,
                       bernoulli = rep(.5, 8), interfci = .1))
equal(out$p.value, mean(abs(diffs) >= abs(obs)-1e-12, na.rm = TRUE))
equal(out$interf.ci, obs-quantile(diffs, c(.95, .05), na.rm = TRUE))
empty <- quiet(rdrandinf(Y, R, wl = -4, wr = 3, reps = 10,
                         bernoulli = rep(0, 8), interfci = .1))
stopifnot(is.na(empty$p.value), all(is.na(empty$interf.ci)))
ar <- quiet(rdrandinf(Y, R, wl = -4, wr = 3, reps = 2000,
                      bernoulli = rep(.5, 8), fuzzy = list(as.numeric(R>=0), 'ar')))
equal(ar$p.value, out$p.value)
fast <- getFromNamespace('rdrandinf.bernoulli.ranksum.pvalue', 'rdlocrand')
for (y in list(rep(1, 8), floor(R/2))) {
  direct <- quiet(rdrandinf(y, R, wl = -4, wr = 3, statistic = 'ranksum',
                           bernoulli = rep(.5, 8), reps = 100))
  equal(fast(y, R, rep(.5, 8), 100), direct$p.value)
}

# Capping permutations must give the same interval as requesting the cap directly.
R <- -3:2
at.cap <- quiet(rdrandinf(R, R, wl = -3, wr = 2, reps = 20, interfci = .1))
extra <- quiet(rdrandinf(R, R, wl = -3, wr = 2, reps = 1000, interfci = .1))
equal(extra$p.value, at.cap$p.value)
equal(extra$interf.ci, at.cap$interf.ci)

# The default grid of null effects follows the scale of the outcome and covers
# the confidence level.
set.seed(12)
R <- seq(-1, .99, .01)
D <- as.numeric(R >= 0)
Y <- D/2 + rnorm(200)
alphas <- c(.05, .01)
half <- sapply(alphas, function(alpha) {
  ref <- NULL
  for (unit in c(1, .01, .001, 1.3e-7)) {
    out <- quiet(rdsensitivity(Y*unit, R, wlist = 1, ci = c(-1, 1), ci_alpha = alpha,
                               reps = 200, nodraw = TRUE))
    fit <- summary(lm(I(Y*unit) ~ D))$coefficients[2, 1:2]
    z <- max(1.96,qnorm(1-alpha/2))
    expected <- fit[1]+seq(-1,1,length.out=11)*z*fit[2]
    equal(out$tlist/unit,expected/unit)
    stopifnot(all(is.finite(out$ci)))
    if (is.null(ref)) ref <- out$ci
    equal(out$ci/unit, ref)
  }
  diff(ref[1, ])
})
stopifnot(half[2] > half[1])
cat('Numerical regression checks passed.\n')
