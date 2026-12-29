###############################################################################
# rdrbounds: Rosenbaum bounds for randomization inference in RD
# !version 3.1.0 29-Dec-2026
# Authors: Matias Cattaneo, Rocio Titiunik, Gonzalo Vazquez-Bare
###############################################################################

#' Rosenbaum bounds for RD designs under local randomization
#'
#' \code{rdrbounds} calculates lower and upper bounds for the
#'  randomization p-value under different degrees of departure from a
#'  local randomized experiment, as suggested by Rosenbaum (2002).
#'
#' @author
#' Matias D. Cattaneo, Princeton University. \email{matias.d.cattaneo@gmail.com}
#'
#' Rocio Titiunik, Princeton University. \email{rocio.titiunik@gmail.com}
#'
#' Gonzalo Vazquez-Bare, UC Santa Barbara. \email{gvazquezbare@gmail.com}
#'
#' @references
#'
#' Cattaneo, M.D., B. Frandsen and R. Titiunik. (2015). \href{https://rdpackages.github.io/references/Cattaneo-Frandsen-Titiunik_2015_JCI.pdf}{Randomization Inference in the Regression Discontinuity Design: An Application to Party Advantages in the U.S. Senate}. \emph{Journal of Causal Inference} 3(1): 1-24.
#'
#' Cattaneo, M.D., R. Titiunik and G. Vazquez-Bare. (2016). \href{https://rdpackages.github.io/references/Cattaneo-Titiunik-VazquezBare_2016_Stata.pdf}{Inference in Regression Discontinuity Designs under Local Randomization}. \emph{Stata Journal} 16(2): 331-367.
#'
#' Cattaneo, M.D., R. Titiunik and G. Vazquez-Bare. (2017). \href{https://rdpackages.github.io/references/Cattaneo-Titiunik-VazquezBare_2017_JPAM.pdf}{Comparing Inference Approaches for RD Designs: A Reexamination of the Effect of Head Start on Child Mortality}. \emph{Journal of Policy Analysis and Management} 36(3): 643-681.
#'
#' Rosenbaum, P. (2002). Observational Studies. Springer.
#'
#' @param Y a vector containing the values of the outcome variable.
#' @param R a vector containing the values of the running variable.
#' @param cutoff the RD cutoff (default is 0).
#' @param wlist the list of window lengths to be evaluated. By default the program constructs 10 windows around the cutoff, the first one including 10 treated and control observations and adding 5 observations to each group in subsequent windows.
#' @param gamma the list of values of gamma to be evaluated.
#' @param expgamma the list of values of exp(gamma) to be evaluated. Default is \code{c(1.5,2,2.5,3)}.
#' @param bound specifies which bounds the command calculates. Options are \code{upper} for upper bound, \code{lower} for lower bound, and \code{both} for both upper and lower bounds. Default is \code{both}.
#' @param statistic the randomization test statistic to be used. Allowed options are \code{diffmeans} (difference in means statistic), \code{ksmirnov} (Kolmogorov-Smirnov statistic), and \code{ranksum} (Wilcoxon-Mann-Whitney standardized statistic). Default option is \code{ranksum}. The statistic \code{ttest} is equivalent to \code{diffmeans} and included for backward compatibility.
#' @param p the order of the polynomial for the outcome adjustment model. Default is 0.
#' @param evalat specifies the point at which the adjusted variable is evaluated. Allowed options are \code{cutoff} and \code{means}. Default is \code{cutoff}.
#' @param kernel specifies the type of kernel to use as a weighting scheme. Allowed kernel types are \code{uniform} (uniform kernel), \code{triangular} (triangular kernel), and \code{epan} (Epanechnikov kernel). Default is \code{uniform}.
#' @param fuzzy indicates that the RD design is fuzzy. \code{fuzzy} should be specified as a vector containing the values of the endogenous treatment variable. This option uses an Anderson-Rubin/intention-to-treat statistic.
#' @param nulltau the value of the treatment effect under the null hypothesis. Default is 0.
#' @param prob the probabilities of treatment for each unit when the assignment mechanism is a Bernoulli trial. Supply a scalar or one probability per observation.
#' @param fmpval reports the p-value under fixed margins randomization, in addition to the p-value under Bernoulli trials.
#' @param reps the number of replications. Default is 1000.
#' @param seed the seed to be used for the randomization tests.
#'
#' @details
#' Each window's bounds include the baseline and the simulated two-sided p-values
#' for high probabilities assigned to either end of the null-adjusted outcome
#' ranking. Ties follow input order. These are extrema over the evaluated assignments.
#'
#' Polynomial adjustment is unavailable for Rosenbaum bounds. A positive p is
#' replaced by \code{p = 0} and a warning is issued at the end. The bounds are computed
#' without polynomial adjustment.
#'
#' @return
#' A list containing:
#' \item{gamma}{vector of gamma values.}
#' \item{expgamma}{vector of exp(gamma) values.}
#' \item{wlist}{window grid.}
#' \item{p.values}{p-values for each window under gamma = 0. When
#' \code{fmpval = TRUE}, this includes Bernoulli and fixed-margins p-values.}
#' \item{lower.bound}{matrix of lower-bound p-values for each gamma-window pair;
#' included when \code{bound = "lower"} or \code{bound = "both"}.}
#' \item{upper.bound}{matrix of upper-bound p-values for each gamma-window pair;
#' included when \code{bound = "upper"} or \code{bound = "both"}.}
#'
#' \item{p.requested, p}{requested and effective polynomial degrees.}
#'
#' @examples
#' # Toy dataset
#' set.seed(123)
#' R <- runif(100,-1,1)
#' Y <- 1 + R -.5*R^2 + .3*R^3 + (R>=0) + rnorm(100)
#' # Rosenbaum bounds
#' # Note: low number of replications and windows to speed up process.
#' # The user should increase these values.
#' rdrbounds(Y,R,expgamma=c(1.5,2),wlist=c(.3),reps=100)
#'
#'
#' @export


rdrbounds = function(Y,R,
                     cutoff = 0,
                     wlist,
                     gamma,
                     expgamma,
                     bound = 'both',
                     statistic = 'ranksum',
                     p = 0,
                     evalat = 'cutoff',
                     kernel = 'uniform',
                     fuzzy = NULL,
                     nulltau = 0,
                     prob,
                     fmpval = FALSE,
                     reps = 1000,
                     seed = 666){


  ###############################################################################
  # Parameters and error checking
  ###############################################################################

  finish_inference <- rdlocrand_inference_scope()
  on.exit(finish_inference(), add = TRUE)
  inference <- rdlocrand_inference(p, statistic, unavailable='rdrbounds')
  p <- inference$p

  if (cutoff<=min(R,na.rm=TRUE) | cutoff>=max(R,na.rm=TRUE)) stop('Cutoff must be within the range of the running variable')
  rdlocrand_validate_choice(bound, c('both','upper','lower'), 'bound option incorrectly specified')
  rdlocrand_validate_choice(
    statistic,
    c('diffmeans','ttest','ksmirnov','ranksum'),
    paste(paste(statistic, collapse = ', '),'not a valid statistic')
  )
  rdlocrand_validate_choice(evalat, c('cutoff','means'), 'evalat only admits means or cutoff')
  rdlocrand_validate_choice(
    kernel,
    c('uniform','triangular','epan'),
    paste(paste(kernel, collapse = ', '),'not a valid kernel')
  )

  if (length(reps)!=1L || !is.finite(reps) || reps<1 || floor(reps)!=reps)
    stop('reps must be a positive integer')
  if (missing(prob)) prob <- NULL
  if (length(prob)==1L) prob <- rep(prob,length(R))
  if (length(Y)!=length(R) || (!is.null(fuzzy) && length(fuzzy)!=length(R)) ||
      (!is.null(prob) && length(prob)!=length(R))) stop('Input lengths must agree')
  data <- cbind(Y,R,fuzzy,prob)
  data <- data[complete.cases(data),,drop=FALSE]
  Y <- data[,1]
  Rc <- data[,2]-cutoff
  if (!is.null(fuzzy)) fuzzy <- data[,3]
  if (!is.null(prob)){
    prob <- data[,ncol(data)]
    if (any(prob<0 | prob>1)) stop('prob must be in [0,1]')
  }
  if (!missing(gamma) && !missing(expgamma))
    stop('gamma and expgamma cannot be specified simultaneously')
  gammalist <- if (!missing(gamma)) exp(gamma) else if (!missing(expgamma)) expgamma else c(1.5,2,2.5,3)
  if (!length(gammalist) || any(!is.finite(gammalist) | gammalist<1))
    stop('expgamma must contain finite values of at least 1')
  if (missing(wlist)){
    windows <- rdwinselect(Rc,wobs=5,nwindows=10,quietly=TRUE)
    wlist <- windows$results[,'w_right']
  }
  if (!length(wlist) || any(!is.finite(wlist) | wlist<=0))
    stop('Window widths must be finite and positive')

  restore_rng <- rdlocrand_seed_scope(seed)
  on.exit(restore_rng(), add = TRUE)
  fast.ranksum <- statistic=='ranksum' && kernel=='uniform' && is.null(fuzzy)
  P <- matrix(NA_real_,2,length(wlist))
  lower <- upper <- matrix(NA_real_,length(gammalist),length(wlist))
  cat('Running sensitivity analysis...\n')
  for (j in seq_along(wlist)){
    w <- wlist[j]
    ww <- round(abs(Rc),8)<=round(w,8)
    y <- Y[ww]
    r <- Rc[ww]
    d <- r>=0
    if (!any(d) || all(d)) stop('Window must contain observations on both sides of the cutoff')
    tr <- if (is.null(fuzzy)) NULL else fuzzy[ww]
    evall <- if (evalat=='means') mean(r[!d]) else 0
    evalr <- if (evalat=='means') mean(r[d]) else 0

    pvalue <- function(q){
      if (fast.ranksum && !is.null(q))
        return(rdrandinf.bernoulli.ranksum.pvalue(y,r,q,reps,nulltau,seed))
      rdrandinf(y,r,wl=-w,wr=w,bernoulli=q,reps=reps,seed=seed,
                nulltau=nulltau,statistic=statistic,evall=evall,evalr=evalr,
                kernel=kernel,fuzzy=tr,quietly=TRUE)$p.value
    }

    baseline <- if (is.null(prob)) rep(mean(d),length(y)) else prob[ww]
    P[1,j] <- pvalue(baseline)
    cat(sprintf('Bernoulli p-value (w = %g) = %.3f\n',w,P[1,j]))
    if (fmpval){
      P[2,j] <- pvalue(NULL)
      cat(sprintf('Fixed margins p-value (w = %g) = %.3f\n',w,P[2,j]))
    }

    # Vary assignment probabilities, keeping sample order and random draws fixed.
    adjusted <- y-nulltau*(if (is.null(tr)) d else tr)
    ranks <- rank(adjusted,ties.method='first')
    n <- length(y)
    for (i in seq_along(gammalist)){
      G <- gammalist[i]
      lo <- 1/(1+G)
      hi <- G/(1+G)
      values <- P[1,j]
      for (k in 0:n){
        values <- c(values,pvalue(ifelse(ranks<=k,hi,lo)))
        if (G==1) break
        if (k>0 && k<n) values <- c(values,pvalue(ifelse(ranks>n-k,hi,lo)))
      }
      if (any(!is.finite(values)))
        stop('Undefined randomization p-value. Check probabilities or increase reps.')
      lower[i,j] <- min(values)
      upper[i,j] <- max(values)
    }
  }

  cat('Sensitivity analysis complete.\n')
  output <- list(gamma=log(gammalist),expgamma=gammalist,wlist=wlist,
                 p.values=if (fmpval) P else P[1,])
  if (bound!='upper') output$lower.bound <- lower
  if (bound!='lower') output$upper.bound <- upper

  output$p.requested <- inference$p.requested
  output$p <- p
  return(output)

}
