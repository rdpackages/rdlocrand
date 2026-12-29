"""Independent numerical checks for the window, KS, and sharp-null corrections."""
import contextlib
import io
import unittest
import warnings

import numpy as np
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.stats import ks_2samp, mannwhitneyu, norm, ttest_ind

from rdlocrand import rdrandinf, rdsensitivity, rdwinselect
from rdlocrand.rdlocrand_fun import (
    ksmirnov_statistic, rdlocrand_randomization_pvalue, rdrandinf_bernoulli_ranksum_pvalue,
)


def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return func(*args, **kwargs)


class NumericalRegression(unittest.TestCase):
    def test_window_membership(self):
        r = np.r_[-np.arange(1, 41), np.arange(40) + .5]
        x = np.random.default_rng(1).normal(size=(80, 1))
        out = quiet(rdwinselect, r, x, nwindows=3, approx=True)
        assert_allclose(np.asarray(out['results'])[0, 3:7], [10, 10, -10, 10])
        for wmin in (10, [-10, 10]):
            out = quiet(rdwinselect, r, x, wmin=wmin, wasymmetric=True,
                        nwindows=3, approx=True)
            for row in np.asarray(out['results']):
                lo, hi = row[5:7]
                assert_allclose(row[3:5], [np.sum((r >= lo) & (r < 0)),
                                           np.sum((r >= 0) & (r <= hi))])

    def test_large_sample_ranksum_with_ties(self):
        # The rank-sum variance accounts for ties, alone and with statistic='all'.
        r = np.arange(-30, 30).astype(float)
        rng = np.random.default_rng(1)
        for y in (rng.binomial(1, .3, 60), rng.integers(1, 6, 60), rng.normal(size=60)):
            y = y.astype(float)
            expected = mannwhitneyu(y[r >= 0], y[r < 0], use_continuity=False,
                                    method='asymptotic').pvalue
            one = quiet(rdrandinf, y, r, wl=-30, wr=29, statistic='ranksum', reps=20)
            together = quiet(rdrandinf, y, r, wl=-30, wr=29, statistic='all', reps=20)
            assert_allclose(one['asy.pvalue'], expected)
            assert_allclose(together['asy.pvalue'][2], expected)
        constant = quiet(rdrandinf, np.ones(60), r, wl=-30, wr=29, statistic='ranksum', reps=20)
        assert_allclose(constant['p.value'], 1)

    def test_large_sample_anderson_rubin(self):
        # Unequal-variance t statistic with n-1 variances and a normal reference.
        r = np.arange(-10, 10).astype(float)
        rng = np.random.default_rng(1)
        y = rng.normal(size=20) + .9*(r >= 0)
        treated = (r >= 0).astype(float)
        treated[[2, 14]] = [1, 0]
        tstat = ttest_ind(y[r >= 0], y[r < 0], equal_var=False).statistic
        out = quiet(rdrandinf, y, r, wl=-10, wr=9, fuzzy=[treated, 'ar'], reps=20)
        assert_allclose(out['asy.pvalue'], 2*norm.cdf(-abs(tstat)))

    def test_masspoint_windows(self):
        r = np.r_[np.repeat(-np.arange(1, 11), 3), np.repeat(np.arange(10)+.5, 2)]
        x = np.random.default_rng(3).normal(size=(50, 1))
        out = quiet(rdwinselect, r, x, wmasspoints=True, nwindows=3, approx=True)
        expected = np.column_stack((3*np.arange(1, 4), 2*np.arange(1, 4),
                                    -np.arange(1, 4), np.arange(3)+.5))
        assert_allclose(np.asarray(out['results'])[:, 3:7], expected)

    def test_randomization_ties(self):
        # Rescaling the outcome cannot change a randomization p-value. In integer
        # units the sums are exact, which gives the reference value.
        r = np.r_[-np.arange(1, 9), np.arange(8)].astype(float)
        d = (r >= 0).astype(int)
        for seed in range(10):
            y = np.random.default_rng(seed).integers(1, 8, 16)
            rng = np.random.RandomState(666)
            gap = []
            for _ in range(300):
                ds = rng.choice(d, size=len(d), replace=False)
                gap.append(abs(y[ds == 1].sum()-y[ds == 0].sum()))
            expected = np.mean(np.asarray(gap) >= abs(y[d == 1].sum()-y[d == 0].sum()))
            out = quiet(rdrandinf, y/10, r, wl=-8, wr=7, reps=300, seed=666)
            assert_allclose(out['p.value'], expected)

    def test_extreme_draw(self):
        # One extreme draw must not inflate the tolerance: 51 of 100 are >= 50.
        draws = np.r_[np.arange(1, 100), 1e32]
        assert_allclose(rdlocrand_randomization_pvalue(draws, 50), .51)

    def test_degenerate_bernoulli_draws(self):
        # Draws with no treated or no controls are ignored for every statistic.
        r = np.arange(-4, 4).astype(float)
        y = np.random.default_rng(1).normal(size=8)
        rng = np.random.RandomState(666)
        draws = [rng.uniform(0, 1, 8) <= .5 for _ in range(2000)]
        gap = [abs(y[d].mean()-y[~d].mean()) for d in draws if 0 < d.sum() < 8]
        expected = np.mean(np.asarray(gap) >= abs(y[4:].mean()-y[:4].mean())-1e-12)
        opts = dict(wl=-4, wr=3, bernoulli=np.repeat(.5, 8), reps=2000, seed=666)
        single = quiet(rdrandinf, y, r, statistic='diffmeans', interfci=.1, **opts)
        together = quiet(rdrandinf, y, r, statistic='all', **opts)
        assert_allclose(single['p.value'], expected)
        assert_allclose(together['p.value'][0], expected)
        diffs = [y[d].mean()-y[~d].mean() for d in draws if 0 < d.sum() < 8]
        assert_allclose(single['interf.ci'], y[4:].mean()-y[:4].mean()-np.quantile(diffs, [.95, .05]))

    def test_capped_permutations(self):
        # There are only 20 distinct assignments. Unused slots must never be read.
        r = np.arange(-3., 3.)
        for stat in ('diffmeans', 'all'):
            opts = dict(wl=-3, wr=2, statistic=stat, seed=666)
            if stat == 'diffmeans':
                opts['interfci'] = .1
            capped = quiet(rdrandinf, r, r, reps=20, **opts)
            extra = quiet(rdrandinf, r, r, reps=1000, **opts)
            assert_allclose(extra['p.value'], capped['p.value'])
            if stat == 'diffmeans':
                assert_allclose(extra['p.value'], .15)
                assert_allclose(extra['interf.ci'], capped['interf.ci'])

    def test_bernoulli_special_cases(self):
        r = np.arange(-4., 4.)
        opts = dict(wl=-4, wr=3, reps=100, seed=666)
        zero = quiet(rdrandinf, r, r, bernoulli=np.zeros(8), interfci=.1, **opts)
        self.assertTrue(np.isnan(zero['p.value']))
        self.assertTrue(np.isnan(zero['interf.ci']).all())
        prob = np.full(8, .5)
        for y in (np.ones(8), np.floor(r/2)):
            direct = quiet(rdrandinf, y, r, bernoulli=prob, statistic='ranksum', **opts)
            fast = rdrandinf_bernoulli_ranksum_pvalue(y, r, prob, 100, seed=666)
            assert_allclose(fast, direct['p.value'])
        # At a zero null, Bernoulli AR uses the same statistic as a sharp test.
        sharp = quiet(rdrandinf, r, r, bernoulli=prob, **opts)
        ar = quiet(rdrandinf, r, r, bernoulli=prob, fuzzy=[(r >= 0).astype(float), 'ar'], **opts)
        assert_allclose(ar['p.value'], sharp['p.value'])

    def test_ks_ties(self):
        rng = np.random.default_rng(41)
        cases = [(np.array([0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1]))]
        cases += [(rng.integers(0, 4, 7), rng.integers(0, 4, 9)) for _ in range(40)]
        for x, y in cases:
            assert_allclose(ksmirnov_statistic(x, y), ks_2samp(x, y).statistic, atol=1e-14)
        r = rng.uniform(-1, 1, 60)
        y = rng.binomial(1, .3+.2*(r >= 0)).astype(float)
        d = (r >= 0).astype(int)
        observed = ks_2samp(y[d == 0], y[d == 1]).statistic
        for seed in (1, 3, 10):
            np.random.seed(seed)
            simulated = []
            for _ in range(199):
                ds = np.random.choice(d, size=len(d), replace=False)
                simulated.append(ks_2samp(y[ds == 0], y[ds == 1]).statistic)
            expected = np.mean(np.asarray(simulated) >= observed)
            out = quiet(rdrandinf, y, r, wl=-1, wr=1, statistic='ksmirnov', reps=199, seed=seed)
            assert_allclose(out['p.value'], expected)

    def test_polynomial_balance(self):
        rng = np.random.default_rng(9)
        r = rng.uniform(-5, 5, 400)
        x = np.column_stack((rng.integers(1, 4, 400), rng.poisson(2, 400), rng.poisson(1, 400)))
        for p in (0, 1, 2):
            for kernel in ('uniform', 'triangular', 'epan'):
                out = quiet(rdwinselect, r, x, wmin=.5, wstep=.25, nwindows=4,
                            approx=True, p=p, kernel=kernel, vce="HC2")
                for row in np.asarray(out['results']):
                    w = row[6]
                    inside = np.abs(r) <= w
                    rw = r[inside]; d = (rw >= 0).astype(float)
                    weights = {'uniform': np.ones(len(rw)), 'triangular': 1-np.abs(rw/w),
                               'epan': .75*(1-(rw/w)**2)}[kernel]
                    weights[weights == 0] = np.finfo(float).eps
                    design = np.column_stack([np.ones(len(rw)), d] +
                                             [rw**j for j in range(1, p+1)] +
                                             [d*rw**j for j in range(1, p+1)])
                    reference = []
                    for k in range(x.shape[1]):
                        fit = sm.WLS(x[inside, k], design, weights=weights).fit(cov_type='HC2')
                        reference.append(2*norm.cdf(-abs(fit.params[1]/fit.bse[1])))
                    assert_allclose(row[0], min(reference), rtol=1e-9, atol=1e-12)

    def test_multiple_adjusted_covariates(self):
        rng = np.random.default_rng(109)
        r = rng.uniform(-1, 1, 80)
        x = rng.normal(size=(80, 3)) + np.column_stack((r, 2*r, -r))
        opts = dict(wmin=1, wstep=.1, nwindows=1, p=1, reps=99, seed=20)
        out = quiet(rdwinselect, r, x, **opts)
        separate = [np.asarray(quiet(rdwinselect, r, x[:, [k]], **opts)['results'])[0, 0]
                    for k in range(x.shape[1])]
        assert_allclose(np.asarray(out['results'])[0, 0], min(separate))

    def test_nonzero_null(self):
        rng = np.random.default_rng(2)
        r = rng.uniform(-1, 1, 80)
        d = (r >= 0).astype(float)
        y = 2*d + rng.normal(size=80)
        for p in (1, 2):
            for kernel in ('uniform', 'triangular', 'epan'):
                weights = {'uniform': np.ones(len(r)), 'triangular': 1-np.abs(r),
                           'epan': .75*(1-r**2)}[kernel]
                design = np.column_stack([np.ones(len(r)), d] +
                                         [r**j for j in range(1, p+1)] +
                                         [d*r**j for j in range(1, p+1)])
                fit = sm.WLS(y, design, weights=weights).fit(cov_type='HC2')
                for tau in (0, 2, fit.params[1]):
                    out = quiet(rdrandinf, y, r, wl=-1, wr=1, p=p, kernel=kernel,
                                nulltau=tau, reps=29, vce="HC2")
                    expected = 2*norm.cdf(-abs((fit.params[1]-tau)/fit.bse[1]))
                    assert_allclose(out['asy.pvalue'], expected, rtol=1e-9, atol=1e-12)

    def test_default_null_grid(self):
        # The default grid follows the scale of the outcome and the confidence level.
        r = np.arange(-100, 100) / 100
        d = (r >= 0).astype(float)
        y = d/2 + np.random.default_rng(12).normal(size=200)
        for alpha in (.05, .01):
            ref = None
            for unit in (1, .01, .001):
                out = quiet(rdsensitivity, y*unit, r, wlist=[1], ci=[-1, 1], ci_alpha=alpha,
                            reps=200, nodraw=True)
                fit = sm.OLS(y*unit, sm.add_constant(d)).fit()
                half = norm.ppf(1-alpha/2)*fit.bse[1]
                grid = np.asarray(out['tlist'])
                step = grid[1]-grid[0]
                self.assertLess(abs(grid[0]-(fit.params[1]-half)), step/5)
                self.assertGreater(grid[-1], fit.params[1]+half-step/5)
                self.assertIn(len(grid), range(9, 14))
                ci = np.asarray(out['ci'], dtype=float)/unit
                ref = ci if ref is None else ref
                assert_allclose(ci, ref, rtol=.1)

    def test_rng_preservation(self):
        r = np.linspace(-1, 1, 80)
        y = np.sin(7*r)
        np.random.seed(902)
        before = np.random.get_state()
        one = quiet(rdrandinf, y, r, wl=-1, wr=1, reps=29, seed=10)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        two = quiet(rdrandinf, y, r, wl=-1, wr=1, reps=29, seed=10)
        assert_allclose(one['p.value'], two['p.value'])


if __name__ == '__main__':
    unittest.main()
