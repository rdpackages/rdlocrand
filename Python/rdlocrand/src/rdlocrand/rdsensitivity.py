#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from rdlocrand.rdlocrand_fun import rdlocrand_inference
import warnings
from scipy.stats import norm
from rdlocrand.rdwinselect import rdwinselect
from rdlocrand.rdrandinf import rdrandinf
from rdlocrand.rdlocrand_fun import find_CI, rdlocrand_preserve_rng

@rdlocrand_preserve_rng
def rdsensitivity(Y, R, cutoff=0, wlist=None, wlist_left=None,
                   tlist=None, statistic='diffmeans', p=0,
                    evalat='cutoff', kernel='uniform', fuzzy=None,
                    ci=None, ci_alpha=0.05, reps=1000, seed=666, 
                    nodraw=False, quietly=False, vce='HC3', bernoulli=None):
    
    """
    Sensitivity analysis for RD designs under local randomization

    rdsensitivity analyzes the sensitivity of randomization p-values
    and confidence intervals to different window lengths.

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

    Notes:
    With p > 0, the grid contains large-sample normal p-values for mean contrasts
    or fuzzy Anderson-Rubin tests, with HC3 standard errors by default. Supply tlist
    explicitly; confidence sets invert these tests over the supplied grid.
    For ksmirnov or ranksum, a positive p is replaced by p = 0 and a warning
    is issued at the end. Inference with p = 0 is unchanged.

    Parameters:
    -----------
    Y : array-like
        A vector containing the values of the outcome variable.
    R : array-like
        A vector containing the values of the running variable.
    cutoff : float, optional
        The RD cutoff (default is 0).
    wlist : array-like, optional
        The list of windows to the right of the cutoff. By default, the program
        starts with at least 10 observations per side and adds at least 5
        per side at each step, for up to 10 windows.
    wlist_left : array-like, optional
        The list of windows to the left of the cutoff. If not specified, the
        windows are constructed symmetrically around the cutoff based on
        ``wlist``.
    tlist : array-like, optional
        By default, 11 unrounded values span the first window's OLS or
        two-stage least squares estimate plus or minus the conventional
        standard error times the larger of 1.96 and the requested normal
        critical value. Supply a wider grid if an endpoint is accepted.
    bernoulli : array-like, optional
        Individual assignment probabilities for Bernoulli randomization.
        Without these, randomization uses fixed treatment counts.
    statistic : str, optional
        The randomization test statistic to be used. Allowed options are
        'diffmeans' (difference in means statistic), 'ksmirnov'
        (Kolmogorov-Smirnov statistic), and 'ranksum'
        (Wilcoxon-Mann-Whitney standardized statistic). Default option is
        'diffmeans'. The statistic 'ttest' is equivalent to 'diffmeans' and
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
    ci : array-like, optional
        Returns the confidence interval corresponding to the indicated window
        length. ``ci`` must contain the left and right limits of the window.
    ci_alpha : float, optional
        Alpha level for the confidence interval. Default is 0.05.
    reps : int, optional
        The number of replications. Default is 1000.
    seed : int, optional
        The seed to be used for the randomization tests.
    nodraw : bool, optional
        Suppresses contour plot.
    quietly : bool, optional
        Suppresses the output table.

    vce : str, optional
        Variance estimator for p > 0: 'HC1', 'HC2', or 'HC3' (default).
        Ignored when p = 0.

    Returns:
    --------
    dict
        Dictionary containing:

        - ``tlist``: treatment-effect grid.
        - ``wlist``: right endpoints of the window grid.
        - ``wlist_left``: left endpoints of the window grid.
        - ``results``: p-values for each treatment-effect and window pair.
        - ``ci``: confidence interval; included only when ``ci`` is specified.
        - ``p.requested``, ``p``: requested and effective polynomial degrees.
        - ``vce``: HC estimator, or None when p = 0.
        - ``inference``: inference method used.

    Examples:
    ---------
    import numpy as np
    from rdlocrand import rdsensitivity

    np.random.seed(123)
    R = np.random.uniform(-1, 1, size=100)
    Y = 1 + R - 0.5 * R**2 + 0.3 * R**3 + (R >= 0) + np.random.normal(size=100)

    # Sensitivity analysis
    # Note: low number of replications to speed up the process.
    # The user should increase the number of replications.
    tmp = rdsensitivity(
        Y, R,
        wlist=np.arange(0.75, 2.25, 0.25),
        tlist=np.arange(0, 5.5, 1),
        reps=500, nodraw=True, quietly=True,
    )
    """
    
    ###############################################################################
    # Parameters and error checking
    ###############################################################################
    
    Y, R = np.asarray(Y, dtype=float), np.asarray(R, dtype=float)
    inference = rdlocrand_inference(p, statistic, vce)
    p = inference['p']
    if p > 0:
        vce = inference['vce']
        if tlist is None:
            raise ValueError('Specify tlist when p>0.')
    if wlist is not None:
        wlist = np.atleast_1d(wlist).astype(float)
    if wlist_left is not None:
        wlist_left = np.atleast_1d(wlist_left).astype(float)
    if tlist is not None:
        tlist = np.unique(np.atleast_1d(tlist).astype(float))
    if cutoff < np.min(R) or cutoff > np.max(R):
        raise ValueError('Cutoff must be within the range of the running variable')
    if statistic not in ['diffmeans', 'ttest', 'ksmirnov', 'ranksum']:
        raise ValueError(statistic + ' not a valid statistic')
    if evalat not in ['cutoff', 'means']:
        raise ValueError('evalat only admits means or cutoff')
    if wlist_left is not None:
        if wlist is None:
            raise ValueError('Need to specify wlist when wlist_left is specified')
        if len(wlist) != len(wlist_left):
            raise ValueError('Lengths of wlist and wlist_left need to coincide')
    if ci is not None and len(ci) != 2:
        raise ValueError('Need to specify wleft and wright in CI option')

    if not np.isscalar(ci_alpha) or not 0 < ci_alpha < 1:
        raise ValueError('ci_alpha must be strictly between 0 and 1')
    if tlist is not None and (not tlist.size or not np.isfinite(tlist).all()):
        raise ValueError('tlist must contain finite values')
    if bernoulli is not None and np.ndim(bernoulli) == 0:
        bernoulli = np.full(len(R), bernoulli)
    data = np.column_stack([v for v in (Y, R, fuzzy, bernoulli) if v is not None])
    data = data[~np.isnan(data).any(axis=1)]
    Y, R = data[:, 0], data[:, 1]
    if fuzzy is not None:
        fuzzy = data[:, 2]
    if bernoulli is not None:
        bernoulli = data[:, -1]

    Rc = R - cutoff
    D = (Rc >= 0).astype(float)

    ###############################################################################
    # Default window list
    ###############################################################################

    if wlist is None:
        aux = rdwinselect(Rc, wobs=5, quietly=True)
        results = aux['results'].to_numpy()
        wlist = results[:, 6]
        wlist_left = results[:, 5]
        wlist_orig = wlist + cutoff
        wlist_left_orig = wlist_left + cutoff
    else:
        wlist_orig = wlist
        wlist = wlist - cutoff
        if wlist_left is None:
            wlist_left = -wlist
            wlist_left_orig = wlist_left+cutoff
        else:
            wlist_left_orig = wlist_left
            wlist_left = wlist_left - cutoff

    wnum = len(wlist)
    if not wnum or not np.isfinite([wlist, wlist_left]).all():
        raise ValueError('Window endpoints must be finite')
    if ci is not None:
        matches = np.flatnonzero(
            np.isclose(wlist_left, ci[0]-cutoff, rtol=1e-12, atol=1e-12) &
            np.isclose(wlist, ci[1]-cutoff, rtol=1e-12, atol=1e-12))
        if not matches.size:
            raise ValueError('Window specified in ci not in wlist')
        col = matches[0]

    ###############################################################################
    # Default tau list
    ###############################################################################

    if tlist is None:
        first = ((np.round(Rc, 8) >= np.round(wlist_left[0], 8)) &
                 (np.round(Rc, 8) <= np.round(wlist[0], 8)))
        y, d = Y[first], D[first].astype(bool)
        n1, n0 = d.sum(), (~d).sum()
        if not n0 or not n1 or len(y) <= 2:
            raise ValueError('Too few observations to construct the default grid. Supply tlist.')
        # With one binary instrument the IV slope is a ratio of mean differences.
        treatment = d.astype(float) if fuzzy is None else fuzzy[first]
        stage = treatment[d].mean() - treatment[~d].mean()
        if not np.isfinite(stage) or stage == 0:
            raise ValueError('No first-stage difference. Supply tlist for Anderson-Rubin tests.')
        center = (y[d].mean() - y[~d].mean()) / stage
        se = np.std(y - center*treatment, ddof=2) * np.sqrt(1/n0 + 1/n1) / abs(stage)
        radius = max(1.96, norm.isf(ci_alpha / 2)) * se
        tlist = center + radius * (np.arange(-5, 6) / 5)
        if not np.isfinite(tlist).all() or np.any(np.diff(tlist) <= 0):
            raise ValueError('Cannot construct a nondegenerate grid. Supply tlist explicitly.')

    ###############################################################################
    # Sensitivity analysis
    ###############################################################################

    results = np.empty((len(tlist), len(wlist)))
    if not quietly:
        print('')
        print('Running sensitivity analysis...', end="")

    for row, t in enumerate(tlist):
        for w in range(wnum):
            wright = wlist[w]
            wleft = wlist_left[w]
            if evalat == 'means':
                ww = (np.round(Rc, 8) >= np.round(wleft, 8)) & (np.round(Rc, 8) <= np.round(wright, 8))
                Rw = Rc[ww]
                Dw = D[ww]
                evall = np.mean(Rw[Dw == 0])
                evalr = np.mean(Rw[Dw == 1])
            else:
                evall = None
                evalr = None

            aux = rdrandinf(Y, Rc, wl=wleft, wr=wright, p=p, reps=reps, nulltau=t,
                               statistic=statistic, kernel=kernel, evall=evall, evalr=evalr,
                               fuzzy=fuzzy, vce=vce, seed=seed, quietly=True, bernoulli=bernoulli)
            results[row, w] = aux['asy.pvalue' if p > 0 else 'p.value']

    if not quietly:
        print('Sensitivity analysis complete.\n')

    ###############################################################################
    # Confidence interval
    ###############################################################################

    conf_int = None
    if ci is not None:
        conf_int = find_CI(results[:, col], ci_alpha, tlist)

    ###############################################################################
    # Output
    ###############################################################################

    output = {'tlist': tlist, 'wlist': wlist_orig, 'wlist_left': wlist_left_orig, 'results': results}
    if conf_int is not None:
        output['ci'] = conf_int

    ###############################################################################
    # Plot
    ###############################################################################

    if not nodraw:
        if results.shape[1] == 1:
            print('Need a window grid to draw plot')
        elif results.shape[0] == 1:
            print('Need a tau grid to draw plot')
        elif np.any(np.diff(wlist_orig) <= 0):
            warnings.warn('Plot requires increasing right endpoints. Returning results without a plot.')
        else:
            import matplotlib.pyplot as plt

            X, Y = np.meshgrid(wlist_orig, tlist)
            plt.contourf(X, Y, results, levels=np.arange(0, 1.01, 0.01), cmap='gray')
            plt.xlabel('window')
            plt.ylabel('treatment effect')
            plt.colorbar(label='p-value')
            plt.title('Sensitivity Analysis')
            plt.show()

    output.update(inference)
    output['inference'] = 'large-sample' if p > 0 else 'randomization'
    if p > 0 and not quietly:
        print(f'Large-sample inference, {vce}')
    return output
