#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from rdlocrand.rdlocrand_fun import rdlocrand_inference
from rdlocrand.rdwinselect import rdwinselect
from rdlocrand.rdrandinf import rdrandinf
from rdlocrand.rdlocrand_fun import (
    rdrandinf_bernoulli_ranksum_pvalue,
    rdlocrand_preserve_rng,
)

@rdlocrand_preserve_rng
def rdrbounds(Y, R, cutoff=0, wlist=None, gamma=None, expgamma=None,
              bound='both', statistic='ranksum', p=0, evalat='cutoff',
              kernel='uniform', fuzzy=None, nulltau=0, prob=None,
              fmpval=False, reps=1000, seed=666):

    """
    Rosenbaum bounds for RD designs under local randomization

    rdrbounds calculates lower and upper bounds for the randomization p-value under different degrees of departure from a local randomized experiment, as suggested by Rosenbaum (2002).

    Authors:
    Matias D. Cattaneo, Princeton University. Email: matias.d.cattaneo@gmail.com
    Ricardo Masini, UC Davis. Email: ricardo.masini@gmail.com
    Rocio Titiunik, Princeton University. Email: rocio.titiunik@gmail.com
    Gonzalo Vazquez-Bare, UC Santa Barbara. Email: gvazquezbare@gmail.com

    References:
    Cattaneo, M.D., B. Frandsen, and R. Titiunik. (2015).
    Randomization Inference in the Regression Discontinuity Design:
    An Application to Party Advantages in the U.S. Senate.
    Journal of Causal Inference 3(1): 1-24.
    URL: https://rdpackages.github.io/references/Cattaneo-Frandsen-Titiunik_2015_JCI.pdf

    Cattaneo, M.D., R. Titiunik, and G. Vazquez-Bare. (2016).
    Inference in Regression Discontinuity Designs under Local Randomization.
    Stata Journal 16(2): 331-367.
    URL: https://rdpackages.github.io/references/Cattaneo-Titiunik-VazquezBare_2016_Stata.pdf

    Cattaneo, M.D., R. Titiunik, and G. Vazquez-Bare. (2017).
    Comparing Inference Approaches for RD Designs:
    A Reexamination of the Effect of Head Start on Child Mortality.
    Journal of Policy Analysis and Management 36(3): 643-681.
    URL: https://rdpackages.github.io/references/Cattaneo-Titiunik-VazquezBare_2017_JPAM.pdf

    Rosenbaum, P. (2002). Observational Studies. Springer.

    Notes:
    Polynomial adjustment is unavailable for Rosenbaum bounds. A positive p is
    replaced by p = 0 and a warning is issued at the end. The bounds are computed
    without polynomial adjustment.

    Parameters:
    -----------
    Y : array-like
        A vector containing the values of the outcome variable.
    R : array-like
        A vector containing the values of the running variable.
    cutoff : float, optional
        The RD cutoff (default is 0).
    wlist : array-like, optional
        The list of window lengths to be evaluated. By default, the program
        constructs 10 windows around the cutoff, the first one including 10
        treated and control observations and adding 5 observations to each group
        in subsequent windows.
    gamma : array-like, optional
        The list of values of gamma to be evaluated.
    expgamma : array-like, optional
        The list of values of exp(gamma) to be evaluated. Default is
        [1.5, 2, 2.5, 3].
    bound : str, optional
        Specifies which bounds the command calculates. Options are 'upper',
        'lower', and 'both'. Default is 'both'.
    statistic : str, optional
        The randomization test statistic to be used. Allowed options are
        'diffmeans' (difference in means statistic), 'ksmirnov'
        (Kolmogorov-Smirnov statistic), and 'ranksum'
        (Wilcoxon-Mann-Whitney standardized statistic). Default option is
        'ranksum'. The statistic 'ttest' is equivalent to 'diffmeans' and
        included for backward compatibility.
    p : int, optional
        The order of the polynomial for the outcome adjustment model. Default is
        0.
    evalat : str, optional
        Specifies the point at which the adjusted variable is evaluated. Allowed
        options are 'cutoff' and 'means'. Default is 'cutoff'.
    kernel : str, optional
        Specifies the type of kernel to use as a weighting scheme. Allowed
        kernel types are 'uniform' (uniform kernel), 'triangular' (triangular
        kernel), and 'epan' (Epanechnikov kernel). Default is 'uniform'.
    fuzzy : None or array-like, optional
        Indicates that the RD design is fuzzy. ``fuzzy`` should contain the
        endogenous treatment values. This option uses an Anderson-Rubin/
        intention-to-treat statistic.
    nulltau : float, optional
        The value of the treatment effect under the null hypothesis. Default is
        0.
    prob : array-like, optional
        The probabilities of treatment for each unit when the assignment
        mechanism is a Bernoulli trial. Supply a scalar or one probability
        per observation. Each window's bounds include this baseline and
        the simulated two-sided p-values for high probabilities assigned
        to either end of the null-adjusted outcome ranking. Ties follow
        input order. These are extrema over the evaluated assignments.
    fmpval : bool, optional
        Reports the p-value under fixed margins randomization, in addition to
        the p-value under Bernoulli trials.
    reps : int, optional
        The number of replications. Default is 1000.
    seed : int, optional
        The seed to be used for the randomization tests.

    Returns:
    --------
    dict
        Dictionary containing:

        - ``gamma``: vector of gamma values.
        - ``expgamma``: vector of exp(gamma) values.
        - ``wlist``: window grid.
        - ``p.values``: p-values for each window under gamma = 0. When
          ``fmpval=True``, this includes Bernoulli and fixed-margins p-values.
        - ``lower.bound``: lower-bound p-values for each gamma-window pair;
          included when ``bound='lower'`` or ``bound='both'``.
        - ``upper.bound``: upper-bound p-values for each gamma-window pair;
          included when ``bound='upper'`` or ``bound='both'``.
        - ``p.requested``, ``p``: requested and effective polynomial degrees.

    Examples:
    ---------
    # Toy dataset
    import numpy as np
    from rdlocrand import rdrbounds

    np.random.seed(123)
    R = np.random.uniform(-1, 1, size=100)
    Y = 1 + R - 0.5 * R**2 + 0.3 * R**3 + (R >= 0) + np.random.normal(size=100)

    # Rosenbaum bounds
    # Note: low number of replications and windows to speed up the process.
    # The user should increase these values.
    tmp = rdrbounds(Y, R, expgamma=[1.5, 2], wlist=[0.3], reps=100)

    """

    ###############################################################################
    # Parameters and error checking
    ###############################################################################

    if not np.isscalar(reps) or not np.isfinite(reps) or int(reps) != reps or reps < 1:
        raise ValueError('reps must be a positive integer')
    reps = int(reps)
    inference = rdlocrand_inference(p, statistic, unavailable='rdrbounds')
    p = inference['p']
    if cutoff <= np.nanmin(R) or cutoff >= np.nanmax(R):
        raise ValueError('Cutoff must be within the range of the running variable')

    if bound != 'both' and bound != 'upper' and bound != 'lower':
        raise ValueError('bound option incorrectly specified')

    if statistic not in ('diffmeans', 'ttest', 'ranksum', 'ksmirnov'):
        raise ValueError('Invalid statistic')
    if evalat not in ('cutoff', 'means') or kernel not in ('uniform', 'triangular', 'epan'):
        raise ValueError('Invalid evaluation point or kernel')
    if prob is not None and np.ndim(prob) == 0:
        prob = np.full(len(R), prob)
    data = np.column_stack([v for v in (Y, R, fuzzy, prob) if v is not None]).astype(float)
    data = data[~np.isnan(data).any(axis=1)]
    Y, Rc = data[:, 0], data[:, 1] - cutoff
    if fuzzy is not None:
        fuzzy = data[:, 2]
    if prob is not None:
        prob = data[:, -1]
        if np.any((prob < 0) | (prob > 1)):
            raise ValueError('prob must be in [0,1]')
    if gamma is not None and expgamma is not None:
        raise ValueError('gamma and expgamma cannot be specified simultaneously')
    if gamma is not None:
        expgamma = np.exp(gamma)
    gammalist = np.atleast_1d([1.5, 2, 2.5, 3] if expgamma is None else expgamma).astype(float)
    if not len(gammalist) or not np.all(np.isfinite(gammalist) & (gammalist >= 1)):
        raise ValueError('expgamma must contain finite values of at least 1')
    if wlist is None:
        windows = rdwinselect(Rc, wobs=5, nwindows=10, quietly=True)
        wlist = windows['results']['w_right'].to_numpy()
    wlist = np.atleast_1d(wlist).astype(float)
    if not len(wlist) or not np.all(np.isfinite(wlist) & (wlist > 0)):
        raise ValueError('Window widths must be finite and positive')

    fast_ranksum = statistic == 'ranksum' and kernel == 'uniform' and fuzzy is None
    P = np.empty((2 if fmpval else 1, len(wlist)))
    lower = np.empty((len(gammalist), len(wlist)))
    upper = np.empty_like(lower)
    print('Running sensitivity analysis...')
    for j, w in enumerate(wlist):
        ww = np.round(np.abs(Rc), 8) <= np.round(w, 8)
        y, r = Y[ww], Rc[ww]
        d = r >= 0
        if not d.any() or d.all():
            raise ValueError('Window must contain observations on both sides of the cutoff')
        tr = None if fuzzy is None else fuzzy[ww]
        evall, evalr = (r[~d].mean(), r[d].mean()) if evalat == 'means' else (0, 0)

        def pvalue(q):
            if fast_ranksum and q is not None:
                return rdrandinf_bernoulli_ranksum_pvalue(y, r, q, reps, nulltau, seed)
            return rdrandinf(y, r, wl=-w, wr=w, bernoulli=q, reps=reps, seed=seed,
                             nulltau=nulltau, statistic=statistic, evall=evall, evalr=evalr,
                             kernel=kernel, fuzzy=tr, quietly=True)['p.value']

        baseline = np.full(len(y), d.mean()) if prob is None else prob[ww]
        P[0, j] = pvalue(baseline)
        print(f'Bernoulli p-value (w = {w}) = {P[0, j]:.3f}')
        if fmpval:
            P[1, j] = pvalue(None)
            print(f'Fixed margins p-value (w = {w}) = {P[1, j]:.3f}')

        # Vary assignment probabilities, keeping sample order and random draws fixed.
        adjusted = y - nulltau*(d if tr is None else tr)
        ranks = np.argsort(np.argsort(adjusted, kind='stable'))
        for i, G in enumerate(gammalist):
            lo, hi = 1/(1+G), G/(1+G)
            values = [P[0, j]]
            for k in range(len(y)+1):
                values.append(pvalue(np.where(ranks < k, hi, lo)))
                if G == 1:
                    break
                if 0 < k < len(y):
                    values.append(pvalue(np.where(ranks >= len(y)-k, hi, lo)))
            if not np.isfinite(values).all():
                raise ValueError('Undefined randomization p-value. Check probabilities or increase reps.')
            lower[i, j], upper[i, j] = min(values), max(values)

    print('Sensitivity analysis complete.')
    output = {'gamma': np.log(gammalist), 'expgamma': gammalist, 'wlist': wlist, 'p.values': P}
    if bound != 'upper':
        output['lower.bound'] = lower
    if bound != 'lower':
        output['upper.bound'] = upper

    output.update(inference)
    return output
