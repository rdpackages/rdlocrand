# rdlocrand 3.1.1

* With `p = 0` and a triangular or Epanechnikov kernel, `rdrandinf()`
  now excludes zero-weight observations at the window endpoints when
  computing robust standard errors. This corrects large-sample p-values
  for differences in means, Anderson–Rubin tests and 2SLS, as well as
  2SLS confidence intervals. Randomization p-values are unchanged.

Thanks to Bryce Wang (@brycewang-stanford) for reporting the issue and
contributing the fix and regression tests.

# rdlocrand 3.1.0

* Confidence sets from `rdsensitivity()` and `rdrandinf()` now use an
  unrounded default grid of 11 null effects. The grid respects the first
  window's two endpoints and expands for higher confidence levels.
  An accepted endpoint triggers a warning to consider a wider grid.
* Test inversion retains Bernoulli assignment probabilities and supports
  fuzzy Anderson–Rubin tests with kernel weights. Confidence sets use the
  requested pair of window endpoints.
* `rdwinselect()` interprets paired initial limits in original score units,
  includes feasible final windows and stops before the first failed or
  undefined balance test. Hotelling tests handle one covariate.
* `rdrbounds()` includes the Bernoulli baseline and searches both ends of
  the null-adjusted outcome ranking. It honors the simulation seed and
  aligns probabilities and fuzzy treatments with each window's observations.
  These changes can affect both bounds.

Thanks to @tomo3141592653 for the default-grid report and regression tests.

# rdlocrand 3.0.1

* Improved rank-sum and randomization inference with tied outcomes.
  Bernoulli tests retain valid singleton groups and exclude empty groups
  from p-values and interference intervals.
* Corrected the treatment adjustment in Bernoulli Anderson–Rubin draws.
