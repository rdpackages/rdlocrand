#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import warnings
from functools import wraps
from inspect import signature
from scipy.stats import norm, ks_2samp, rankdata, f
import statsmodels.api as sm

_rng_depth = 0
_rng_state = None


def rdlocrand_seed_scope(seed):
    global _rng_depth, _rng_state

    try:
        valid_seed = (seed > 0) or (seed == -1)
    except TypeError as exc:
        raise ValueError('Seed has to be a positive integer or -1 for system seed') from exc
    if not valid_seed:
        raise ValueError('Seed has to be a positive integer or -1 for system seed')

    outermost = _rng_depth == 0
    if outermost:
        _rng_state = np.random.get_state()
    _rng_depth += 1

    if seed > 0:
        np.random.seed(seed)

    restored = False

    def restore():
        nonlocal restored
        global _rng_depth, _rng_state
        if restored:
            return
        restored = True
        _rng_depth = max(0, _rng_depth - 1)
        if outermost and _rng_state is not None:
            np.random.set_state(_rng_state)
            _rng_state = None

    return restore


def rdlocrand_preserve_rng(func):
    func_signature = signature(func)
    default_seed = func_signature.parameters['seed'].default

    @wraps(func)
    def wrapper(*args, **kwargs):
        bound = func_signature.bind_partial(*args, **kwargs)
        seed = bound.arguments.get('seed', default_seed)
        outermost = _rng_depth == 0
        if outermost:
            _inference_warnings.clear()
        restore_rng = rdlocrand_seed_scope(seed)
        try:
            return func(*args, **kwargs)
        finally:
            restore_rng()
            if outermost:
                messages = list(dict.fromkeys(_inference_warnings))
                _inference_warnings.clear()
                for message in messages:
                    warnings.warn(message, UserWarning, stacklevel=2)

    return wrapper


def ksmirnov_statistic(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    values = np.sort(np.unique(np.concatenate((x, y))))
    count_x = np.searchsorted(np.sort(x), values, side='right')
    count_y = np.searchsorted(np.sort(y), values, side='right')
    # Compare integer CDF counts before dividing so equal KS values remain tied.
    common = np.gcd(len(x), len(y))
    nx = len(x) // common
    ny = len(y) // common
    return np.max(np.abs(count_x * ny - count_y * nx)) / (len(x) * ny)


def ranksum_statistic(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    n0 = len(x)
    n1 = len(y)
    n = n0 + n1
    if not n0 or not n1:
        return np.nan
    ranks = rankdata(np.concatenate((x, y)))
    t_stat = np.sum(ranks[:n0])
    expected = n0 * (n + 1) / 2
    # The variance of the midranks accounts for ties, as in R and Stata.
    variance = n0 * n1 * np.var(ranks, ddof=1) / n
    if variance == 0:
        return 0.0
    return (t_stat - expected) / np.sqrt(variance)


#################################################################
# rdrandinf observed statistics and asymptotic p-values
#################################################################

def rdlocrand_randomization_pvalue(draws, observed):
    """Share of simulated statistics at least as extreme as the observed one, by column.

    Two assignments with the same statistic can differ in the last bits, because
    the sums are accumulated in a different order. The tolerance keeps those ties
    tied. It is scaled by the upper quartile, so that a few extreme draws cannot
    inflate it. Undefined simulated statistics (no treated or no controls) are
    ignored.
    """
    observed = np.abs(np.atleast_1d(np.asarray(observed, dtype=float))).ravel()
    draws = np.abs(np.asarray(draws, dtype=float)).reshape(-1, len(observed))
    pvalue = np.full(len(observed), np.nan)
    for k in range(len(observed)):
        valid = draws[np.isfinite(draws[:, k]), k]
        if not np.isfinite(observed[k]) or len(valid) == 0:
            continue
        tolerance = np.sqrt(np.finfo(float).eps) * np.quantile(valid, 0.75)
        pvalue[k] = np.mean(valid >= observed[k] - tolerance)
    return pvalue


def rdrandinf_model(Y, D, statistic, pvalue=False, kweights=None, endogtr=None, delta=None):
    
    try: n = len(D)
    except: n = 1
    n1 = np.sum(D)
    n0 = n - n1

    try: lenY = len(Y)
    except: lenY = 1
    Y = np.array(Y).reshape(lenY,-1)
   
    if statistic == 'ttest' or statistic == 'diffmeans':
        if np.all(kweights == 1):
            Y1 = Y[D == 1]
            Y0 = Y[D == 0]
            M1 = np.mean(Y1, axis=0)
            M0 = np.mean(Y0, axis=0)
            stat = M1 - M0
            if pvalue:
                V1 = np.mean((Y1 - np.mean(Y1, axis=0)) ** 2, axis=0) / (n1 - 1)
                V0 = np.mean((Y0 - np.mean(Y0, axis=0)) ** 2, axis=0) / (n0 - 1)
                se = np.sqrt(V1 + V0)
                t_stat = (M1 - M0) / se
                asy_pval = 2 * norm.cdf(-np.abs(t_stat))
                if delta is not None:
                    asy_power = 1 - norm.cdf(1.96 - delta / se) + norm.cdf(-1.96 - delta / se)
                else:
                    asy_power = np.nan
        else:
            stat = np.zeros(Y.shape[1])
            asy_pval = np.zeros(Y.shape[1])
            for k in range(Y.shape[1]):
                lm_aux = sm.WLS(Y[:, k], sm.add_constant(D), weights=kweights).fit()
                stat[k] = lm_aux.params[1]
                if pvalue:
                    se = np.sqrt(lm_aux.cov_HC2[1, 1])
                    t_stat = stat[k] / se
                    asy_pval[k] = 2 * norm.cdf(-np.abs(t_stat))
                    if delta is not None:
                        asy_power = 1 - norm.cdf(1.96 - delta / se) + norm.cdf(-1.96 - delta / se)
                    else:
                        asy_power = np.nan

    elif statistic == 'ksmirnov':
        stat = np.zeros(Y.shape[1])
        asy_pval = np.zeros(Y.shape[1])
        for k in range(Y.shape[1]):
            if pvalue:
                aux_ks = ks_2samp(Y[D == 0, k], Y[D == 1, k])
                stat[k] = ksmirnov_statistic(Y[D == 0, k], Y[D == 1, k])
                asy_pval[k] = aux_ks.pvalue
                asy_power = np.nan
            else:
                stat[k] = ksmirnov_statistic(Y[D == 0, k], Y[D == 1, k])

    elif statistic == 'ranksum':
        stat = np.zeros(Y.shape[1])
        asy_pval = np.zeros(Y.shape[1])
        for k in range(Y.shape[1]):
            stat[k] = ranksum_statistic(Y[D == 0, k], Y[D == 1, k])
        if pvalue:
            asy_pval = 2 * norm.cdf(-np.abs(stat))
            sigma = np.std(Y, axis=0, ddof = 1)
            if delta is not None:
                asy_power = norm.cdf(np.sqrt(3 * n0 * n1 / ((n0 + n1 + 1) * np.pi)) * delta / sigma - 1.96)
            else:
                asy_power = np.nan

    elif statistic == 'all':
        stat1 = np.mean(Y[D == 1,0]) - np.mean(Y[D == 0,0])
        if pvalue:
            aux_ks = ks_2samp(Y[D == 0,0], Y[D == 1,0])
            stat2 = ksmirnov_statistic(Y[D == 0,0], Y[D == 1,0])
        else:
            stat2 = ksmirnov_statistic(Y[D == 0,0], Y[D == 1,0])
        stat3 = ranksum_statistic(Y[D == 0,0], Y[D == 1,0])
        stat = np.array([stat1, stat2, stat3])
        if pvalue:
            Y1 = Y[D == 1,0]
            Y0 = Y[D == 0,0]
            V1 = np.mean((Y1 - np.mean(Y1, axis=0)) ** 2, axis=0) / (n1 - 1)
            V0 = np.mean((Y0 - np.mean(Y0, axis=0)) ** 2, axis=0) / (n0 - 1)
            se1 = np.sqrt(V1 + V0)
            t_stat = stat1 / se1
            asy_pval1 = 2 * norm.cdf(-np.abs(t_stat))
            asy_pval2 = aux_ks.pvalue
            asy_pval3 = 2 * norm.cdf(-np.abs(stat3))
            asy_pval = np.array([asy_pval1, asy_pval2, asy_pval3])
            if delta is not None:
                asy_power1 = 1 - norm.cdf(1.96 - delta / se1) + norm.cdf(-1.96 - delta / se1)
                asy_power2 = np.nan
                sigma = np.std(Y[:,0], axis=0, ddof = 1)
                asy_power3 = norm.cdf(np.sqrt(3 * n0 * n1 / ((n0 + n1 + 1) * np.pi)) * delta / sigma - 1.96)
                asy_power = np.array([asy_power1, asy_power2, asy_power3])
            else:
                asy_power = np.array([np.nan, np.nan, np.nan])
    
    elif statistic == 'ar':
        stat = np.mean(Y[D == 1], axis=0) - np.mean(Y[D == 0], axis=0)
        if pvalue:
            se = np.sqrt(np.var(Y[D == 1], axis=0, ddof=1) / n1 + np.var(Y[D == 0], axis=0, ddof=1) / n0)
            t_stat = stat / se
            asy_pval = 2 * norm.cdf(-np.abs(t_stat))
            if delta is not None:
                asy_power = 1 - norm.cdf(1.96 - delta / se) + norm.cdf(-1.96 - delta / se)
            else:
                asy_power = np.nan
    
    elif statistic == 'wald':
        fs = sm.OLS(endogtr, sm.add_constant(D)).fit()
        rf = sm.OLS(Y, sm.add_constant(D)).fit()
        stat = rf.params[1] / fs.params[1]
        if pvalue:
            ehat = Y - np.mean(Y) - stat * (endogtr - np.mean(endogtr))
            ehat2 = ehat ** 2
            se = np.sqrt((np.mean(ehat2) * np.var(D)) / (n * np.cov(D, endogtr) ** 2))
            t_stat = stat / se
            asy_pval = 2 * norm.cdf(-np.abs(t_stat))
            if delta is not None:
                asy_power = 1 - norm.cdf(1.96 - delta / se) + norm.cdf(-1.96 - delta / se)
            else:
                asy_power = np.nan

    if pvalue:
        output = {'statistic': stat, 'p_value': asy_pval, 'asy_power': asy_power}
    else:
        output = {'statistic': stat}

    return output


@rdlocrand_preserve_rng
def rdrandinf_bernoulli_ranksum_pvalue(Y, R, prob, reps, nulltau=0, seed=666):
    D = np.asarray(R) >= 0
    Y_adj_null = np.asarray(Y) - nulltau * D
    ranks = rankdata(Y_adj_null)
    n = len(D)
    rank_var = np.var(ranks, ddof=1)

    def statistic_from_assignment(D_sample):
        n1 = np.sum(D_sample)
        n0 = n - n1
        if not n0 or not n1:
            return np.nan
        if rank_var == 0:
            return 0.0
        t_stat = np.sum(ranks[D_sample == 0])
        expected = n0 * (n + 1) / 2
        variance = n0 * n1 * rank_var / n
        return (t_stat - expected) / np.sqrt(variance)

    obs_stat = statistic_from_assignment(D)
    stats_distr = np.full(reps, np.nan)

    for i in range(reps):
        D_sample = np.random.uniform(0, 1, n) <= prob
        if (np.mean(D_sample) != 1) and (np.mean(D_sample) != 0):
            stats_distr[i] = statistic_from_assignment(D_sample)

    return rdlocrand_randomization_pvalue(stats_distr, obs_stat)[0]

#################################################################
# Hotelling's T2 statistic
#################################################################

def hotelT2(X, D):
    n = len(D)
    n1 = np.sum(D)
    n0 = n - n1
    p = X.shape[1]

    X1 = X[D == 1, :]
    X0 = X[D == 0, :]
    X1bar = np.mean(X1, axis=0)
    X0bar = np.mean(X0, axis=0)
    S1 = np.cov(X1.T)
    S0 = np.cov(X0.T)
    Spool = (S1 * (n1 - 1) + S0 * (n0 - 1)) / (n - 2)
    SpoolInv = np.linalg.inv(Spool)

    T2 = (n0 * n1 / n) * np.dot(np.dot((X1bar - X0bar).T, SpoolInv), (X1bar - X0bar))
    Fstat = ((n - p - 1) / ((n - 2) * p)) * T2
    pval = 1 - f.cdf(Fstat, p, n - 1 - p)

    output = {'statistic': float(T2), 'Fstat': float(Fstat), 'p.value': float(pval)}

    return output

#################################################################
# Find window increments
#################################################################

def findwobs(wobs, nwin, posl, posr, R, dups):
    N = len(R)
    Nc = np.sum(R < 0)
    Nt = np.sum(R >= 0)
    mpoints_l = len(np.unique(R[:Nc]))
    mpoints_r = len(np.unique(R[Nc:N]))
    mpoints_max = max(mpoints_l, mpoints_r)
    nwin_mp = min(nwin, mpoints_max)
    poslold = posl
    posrold = posr

    win = 1
    wlist_left = []
    poslist_left = []
    wlist_right = []
    poslist_right = []

    while (win <= nwin_mp) and (wobs < max(posl, Nt - (posr - Nc - 1))):

        poslold = posl
        posrold = posr

        while (dups[posl-1] < wobs) and (np.sum(R[posl-1] <= R[(posl-1):poslold]) < wobs) and (posl > 1):
            posl = max(posl - dups[posl-1], 1)

        while (dups[posr-1] < wobs) and (np.sum(R[(posrold-1):posr] <= R[posr-1]) < wobs) and (posr < N):
            posr = min(posr + dups[posr-1], N)

        wlength_left = R[posl-1]
        wlength_right = R[posr-1]

        wlist_left.append(wlength_left)
        poslist_left.append(posl)
        wlist_right.append(wlength_right)
        poslist_right.append(posr)

        posl = max(posl - dups[posl-1], 1)
        posr = min(posr + dups[posr-1], N)

        win += 1

    output = {
        'posl': posl,
        'posr': posr,
        'wlength_left': wlength_left,
        'wlength_right': wlength_right,
        'wlist_left': wlist_left,
        'wlist_right': wlist_right,
        'poslist_left': poslist_left,
        'poslist_right': poslist_right,
    }

    return output

#################################################################
# Find symmetric window increments
#################################################################

def findwobs_sym(wobs, nwin, posl, posr, R, dups):
    N = len(R)
    Nc = np.sum(R < 0)
    Nt = np.sum(R >= 0)
    poslold = posl
    posrold = posr
    wlist = []
    win = 1

    while (win <= nwin) and (wobs < min(posl, Nt - (posr - Nc - 1))):

        poslold = posl
        posrold = posr

        while (dups[posl-1] < wobs) and (np.sum(R[posl-1] <= R[(posl-1):poslold]) < wobs):
            posl = max(posl - dups[posl-1], 1)

        while (dups[posr-1] < wobs) and (np.sum(R[(posrold-1):posr] <= R[posr-1]) < wobs):
            posr = min(posr + dups[posr-1], N)

        if abs(R[posl-1]) < R[posr-1]:
            posl = Nc + 1 - np.sum(-R[posr-1] <= R[:Nc])

        if abs(R[posl-1]) > R[posr-1]:
            posr = np.sum(R[Nc:N] <= abs(R[posl-1])) + Nc

        wlength = max(-R[posl-1], R[posr-1])
        wlist.append(wlength)

        posl = max(posl - dups[posl-1], 1)
        posr = min(posr + dups[posr-1], N)
        win += 1

    return np.array(wlist)

#################################################################
# Find CI
#################################################################

def find_CI(pvals, alpha, tlist):
    pvals, tlist = np.asarray(pvals), np.asarray(tlist)
    accepted = np.flatnonzero(pvals >= alpha)
    if len(accepted) == 0:
        return np.full((1, 2), np.nan)
    groups = np.split(accepted, np.flatnonzero(np.diff(accepted) != 1)+1)
    return np.array([[tlist[g[0]], tlist[g[-1]]] for g in groups])


#################################################################
# Find window length - DEPRECATED: for backward compatibility
#################################################################

def wlength(R, D, num):
    X1 = np.sort(np.abs(R[D == 1]))
    X0 = np.sort(np.abs(R[D == 0]))
    m = min(len(X1), len(X0))
    if num > m:
        num = m
    xt = X1[num - 1]
    xc = X0[num - 1]
    minw = max(xc, xt)
    return minw

#################################################################
# Find default step - DEPRECATED: for backward compatibility
#################################################################

def findstep(R, D, obsmin, obsstep, times):
    S = []
    for i in range(1, times + 1):
        U = wlength(R, D, obsmin + obsstep * i)
        L = wlength(R, D, obsmin + obsstep * (i - 1))
        Snext = U - L
        S.append(Snext)
    step = max(S)
    return step


_inference_warnings = []


def rdlocrand_inference(p, statistic, vce='HC3', unavailable=None, context=None):
    if not np.isscalar(p) or not np.isfinite(p) or p < 0 or p != int(p):
        raise ValueError('p must be a nonnegative integer')
    if not isinstance(vce, str) or vce.upper() not in ('HC1', 'HC2', 'HC3'):
        raise ValueError('vce must be HC1, HC2, or HC3')
    requested = int(p)
    if unavailable is None and statistic in ('ksmirnov', 'ranksum', 'all', 'hotelling'):
        unavailable = 'statistic=' + statistic
    if p > 0 and unavailable is not None:
        _inference_warnings.append(
            ('' if context is None else context+': ') + f'Polynomial adjustment is unavailable for {unavailable}. Requested p={p}; '
            'results were computed with p=0, without polynomial adjustment.')
        p = 0
    return {'p.requested': requested, 'p': int(p), 'vce': vce.upper() if p > 0 else None}


def rdlocrand_hc_fit(y, d, powers, weights, vce, treatment=None):
    """Weighted OLS/IV sandwich; IV uses structural residuals and projected leverage."""
    use = np.asarray(weights) > 0
    y = np.asarray(y)[use]
    d = np.asarray(d)[use]
    powers = np.asarray(powers)[use]
    weights = np.asarray(weights)[use]
    z = np.column_stack((np.ones(len(y)), d, powers, d[:, None]*powers))
    x = z.copy()
    if treatment is not None:
        x[:, 1] = np.asarray(treatment)[use]
    zw = z * np.sqrt(weights[:, None])
    if len(y) <= z.shape[1] or np.linalg.matrix_rank(zw) < z.shape[1]:
        raise ValueError('Polynomial regression needs more observations and distinct scores than fitted coefficients.')
    projected = x if treatment is None else z @ np.linalg.lstsq(zw, x*np.sqrt(weights[:, None]), rcond=None)[0]
    xw = projected*np.sqrt(weights[:, None])
    if np.linalg.matrix_rank(xw) < xw.shape[1]:
        raise ValueError('TSLS polynomial regression is not identified.')
    fit = sm.WLS(y, projected, weights=weights).fit()
    bread = fit.normalized_cov_params
    leverage = np.sum((xw @ bread)*xw, axis=1)
    if vce != 'HC1' and np.any(1-leverage <= 1e-10):
        raise ValueError('HC2/HC3 is undefined for a polynomial fit with unit leverage.')
    residual = y-x @ fit.params
    if vce == 'HC1':
        scale = np.sqrt(len(y)/(len(y)-x.shape[1]))
    elif vce == 'HC2':
        scale = 1/np.sqrt(1-leverage)
    else:
        scale = 1/(1-leverage)
    influence = (projected @ bread[:, 1])*weights*residual*scale
    return {'estimate': float(fit.params[1]), 'se': float(np.linalg.norm(influence)),
            'coefficients': fit.params}
