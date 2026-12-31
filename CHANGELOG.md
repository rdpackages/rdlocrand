# Changelog

All notable changes to RDLOCRAND will be recorded here. This changelog starts
with the May 2026 modernization baseline.

## [3.1.1] - 2026-12-31

### Fixed

- In R, `rdrandinf()` now excludes zero-weight observations from robust
  variance calculations at `p = 0` with triangular and Epanechnikov kernels.
  This corrects large-sample inference for differences in means,
  Anderson–Rubin tests and 2SLS, including 2SLS confidence intervals.
  Randomization draws still use the full window.

Thanks to Bryce Wang (@brycewang-stanford) for the report, fix and
regression tests in [PR #19](https://github.com/rdpackages/rdlocrand/pull/19).

## [3.1.0] - 2026-12-29

### Changed

- `rdsensitivity` and `rdrandinf` use 11 unrounded null effects by default
  for randomization inference. The first window's conventional OLS or IV
  interval sets the range, with a minimum critical value of 1.96. Confidence
  sets that reach an endpoint trigger a warning. Supply an explicit grid
  when the default range is degenerate or the first stage vanishes.
- Stata now counts permutations with absolute statistics at least as extreme
  as the observed value, allowing for numerical ties at the scale of the
  draws. Fixed-margin p-values and recommended windows can change.
- `rdrbounds` reports the extrema of simulated two-sided p-values over
  the Bernoulli baseline and assignments favoring either end of the
  null-adjusted outcome ranking. The search uses each window's own sample
  size. This can change both bounds.

### Fixed

- Confidence sets use both endpoints of the same window, the estimation
  sample and the specified Bernoulli probabilities throughout inversion.
  Fuzzy Anderson–Rubin tests support inversion and kernel weights.
- `rdwinselect` accepts an initial pair of limits in original score units,
  uses the corresponding bandwidth on each side, includes exact-fit windows
  and stops recommendations before the first failed or undefined test.
  Single-covariate Hotelling tests in R and Python preserve matrix dimensions.
  Python aligns covariates by row position for filtered data frames.
- `rdrbounds` honors the requested seed and handles nonzero cutoffs, scalar
  or individual probabilities, missing observations and fuzzy treatments.
  Automatic widths use the right window limits for up to ten windows.
- Stata respects sample restrictions when choosing grids and inverting tests.
  It returns the numerical grid in `r(tlist)` and flags accepted endpoints
  in `r(ci_boundary)`.

Thanks to @tomo3141592653 for identifying the grid issue and contributing
the R and Python fix and regression tests in [PR #17](https://github.com/rdpackages/rdlocrand/pull/17).

## [3.0.1] - 2026-12-24

### Fixed

- Rank-sum tests now account for tied outcomes in Python and in R with
  `statistic="all"`. The Python fuzzy Anderson–Rubin test now uses sample
  variances in each group for the large-sample p-value at `p=0`.
- Randomization tests keep numerically equal statistics tied. Bernoulli
  tests exclude assignments with an empty group from p-values and
  interference intervals and retain valid single-observation groups.
  These corrections also apply to the rank-sum calculation in `rdrbounds`.
- Fixed Bernoulli Anderson–Rubin draws in R and Python, Bernoulli interference
  intervals in Stata, and unused Python simulation entries when a small
  window limits the number of permutations.

Thanks to Marc Shervin Ignacio (@Auxes1s) for reporting issue #13 and
contributing the R and Python fixes and tests in PRs #14 and #15.

## [3.0] - 2026-10-04

### Fixed

- Restored R initial-window and mass-point indexing broken in 1.1, including
  removal of a hard-coded observation index for supplied asymmetric windows.
- Corrected R KS randomization statistics with tied observations. Corrected
  Python KS rounding so equal observed and simulated statistics remain tied.
- Fixed R approximate polynomial balance tests and weighted balance tests by
  using a numeric treatment indicator.
- Fixed Python supplied asymmetric windows and polynomial balance tests,
  including design dimensions, overwritten covariates, and integer truncation.
- Made R and Python asymptotic sharp-design polynomial tests honor `nulltau`.
- Fixed the documented R list input for fuzzy treatment variables and statistics.
- Corrected nonzero-null TSLS tests and confidence-interval levels and centering
  at `p=0`, retaining the existing variance defaults.

### Changed

- Polynomial mean-contrast inference now uses HC1, HC2, or HC3 standard errors
  (HC3 by default), with large-sample normal tests and confidence intervals in
  R, Python, and Stata. This includes fuzzy Anderson-Rubin and TSLS/Wald tests.
- Polynomial window selection and sensitivity analysis use these large-sample
  p-values. Polynomial permutation p-values are no longer reported.
- Unsupported polynomial requests (KS, rank sum, all statistics, Hotelling,
  interference intervals, and Rosenbaum bounds) use `p=0` with a final warning.
- Corrected singleton and disconnected confidence-set inversion in Python and
  Stata. Added independent numerical tests for HC inference and fallbacks.

## [2.0] - 2026-05-14

Modernization release prepared across May 13-15, 2026.

### Added

- Added fixed-seed numerical regression coverage and local validation scripts
  across the R, Python, and Stata implementations.
- Added repository release hardening, including metadata checks, GitHub Actions
  workflows, Dependabot and security configuration, Python build validation, and
  PyPI trusted publishing support.
- Added Stata runtime, numerical, package, and profiling checks for local
  validation with StataNow 19.

### Changed

- Bumped the R, Python, and Stata packages to version 2.0.
- Modernized package metadata with canonical website and repository URLs,
  GPL-3.0 licensing metadata, current author emails, and alphabetical author
  ordering by last name.
- Refreshed README content, R documentation, Python package documentation,
  Stata help files and PDFs, and the R, Python, and Stata illustration scripts.
- Improved performance-sensitive internals with numerical preservation intended;
  the R KS tie regression subsequently identified is corrected above. This work
  included rank-sum and Kolmogorov-Smirnov helpers, default `rdrbounds()` fast
  paths, `rdwinselect()` balance-loop setup, and Stata temporary-file handling.
- Prepared the repository for the default branch migration from `master` to
  `main` and tightened ignore rules for local-only/generated artifacts.

### Fixed

- Restored documented Python behavior under current dependencies, including lazy
  plotting imports, scoped NumPy RNG restoration, documented return keys,
  default window extraction, Hotelling permutation sampling, and weighted HC2
  covariance access.
- Corrected Python `rdrbounds()` row selection when `fmpval = False` so the
  returned p-value row matches the R implementation.
- Corrected Stata help-file metadata, companion-command links, saved-results
  documentation, package manifest metadata, and package-level website/repository
  entries.

### Validated

- Verified R tests and replication checks, Python syntax/tests/build checks and
  wheel-install smoke checks, and Stata package/runtime/numerical checks.
