###############################################################################
# rdrandinf: randomization inference in RD window
# !version 3.1.1 31-Dec-2026
# Authors: Matias Cattaneo, Rocio Titiunik, Gonzalo Vazquez-Bare
###############################################################################

#' Randomization Inference for RD Designs under Local Randomization
#'
#' \code{rdrandinf} implements randomization inference and related methods for RD designs,
#' using observations in a specified or data-driven selected window around the cutoff where
#' local randomization is assumed to hold.
#'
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
#' @param Y a vector containing the values of the outcome variable.
#' @param R a vector containing the values of the running variable.
#' @param cutoff the RD cutoff (default is 0).
#' @param wl the left limit of the window. The default takes the minimum of the running variable.
#' @param wr the right limit of the window. The default takes the maximum of the running variable.
#' @param statistic the randomization test statistic to be used. Allowed options are \code{diffmeans} (difference in means statistic), \code{ksmirnov} (Kolmogorov-Smirnov statistic), \code{ranksum} (Wilcoxon-Mann-Whitney standardized statistic), and \code{all}. Default option is \code{diffmeans}. The statistic \code{ttest} is equivalent to \code{diffmeans} and included for backward compatibility.
#' @param p the order of the polynomial for the outcome adjustment model (default is 0).
#' @param evall the point to the left of the cutoff at which the adjusted outcome is evaluated. Default is the cutoff value.
#' @param evalr the point to the right of the cutoff at which the adjusted outcome is evaluated. Default is the cutoff value.
#' @param kernel specifies the type of kernel to use as a weighting scheme. Allowed kernel types are \code{uniform} (uniform kernel), \code{triangular} (triangular kernel), and \code{epan} (Epanechnikov kernel). Default is \code{uniform}.
#' @param fuzzy indicates that the RD design is fuzzy. \code{fuzzy} can be specified as a vector containing the values of the endogenous treatment variable, or as a list where the first element is the vector of endogenous treatment values and the second element is a string containing the statistic to be used. Allowed statistics are \code{ar} or \code{itt} (Anderson-Rubin/intention-to-treat statistic) and \code{tsls} (2SLS statistic). Default statistic is \code{ar}. The \code{tsls} statistic relies on a large-sample approximation.
#' @param nulltau the value of the treatment effect under the null hypothesis (default is 0).
#' @param d the effect size for asymptotic power calculation. Default is 0.5 times the standard deviation of the outcome variable for the control group.
#' @param dscale the fraction of the standard deviation of the outcome variable for the control group used as the alternative hypothesis for asymptotic power calculation. Default is 0.5.
#' @param ci calculates a confidence interval for the treatment effect. The first element specifies alpha (typically 0.05 or 0.01); remaining elements specify a treatment-effect grid. TSLS uses normal intervals. Polynomial sharp-design mean contrasts use normal intervals unless a grid is supplied. Other cases invert tests over a grid; polynomial fuzzy Anderson-Rubin requires an explicit grid. At \code{p = 0}, test inversion uses \code{rdsensitivity}. Inversion uses the same Bernoulli probabilities when supplied. The default grid has 11 unrounded points. Widen it if an endpoint is accepted.
#' @param interfci the level for Rosenbaum's confidence interval under arbitrary interference between units.
#' @param bernoulli the probabilities of treatment for each unit when assignment mechanism is a Bernoulli trial. This option should be specified as a vector of length equal to the length of the outcome and running variables.
#' @param reps the number of replications (default is 1000).
#' @param seed the seed to be used for the randomization test.
#' @param quietly suppresses the output table.
#' @param covariates the covariates used by \code{rdwinselect} to choose the window when \code{wl} and \code{wr} are not specified. This should be a matrix of size n x k where n is the total sample size and k is the number of covariates.
#' @param obsmin the minimum number of observations above and below the cutoff in the smallest window used by the companion command \code{rdwinselect}. Default is 10.
#' @param wmin a symmetric half-width or two initial limits in original score units to be used (if \code{obsmin} is not specified) by the companion command \code{rdwinselect}. Specifying both \code{wmin} and \code{obsmin} returns an error.
#' @param wobs the number of observations to be added on each side of the cutoff at each step.
#' @param wstep the increment in window length (if \code{obsstep} is not specified) by the companion command \code{rdwinselect}. Specifying both \code{obsstep} and \code{wstep} returns an error.
#' @param wasymmetric allows for asymmetric windows around the cutoff when \code{wobs} is specified.
#' @param wmasspoints specifies that the running variable is discrete and each masspoint should be used as a window.
#' @param nwindows the number of windows to be used by the companion command \code{rdwinselect}. Default is 10.
#' @param dropmissing drop rows with missing values in covariates when calculating windows.
#' @param rdwstat the statistic to be used by the companion command \code{rdwinselect} (see the corresponding help file for options). Default option is \code{diffmeans}.
#' @param approx forces the companion command \code{rdwinselect} to conduct the covariate balance tests using a large-sample approximation instead of finite-sample exact randomization inference methods.
#' @param rdwreps the number of replications to be used by the companion command \code{rdwinselect}. Default is 1000.
#' @param level the minimum accepted value of the p-value from the covariate balance tests to be used by the companion command \code{rdwinselect}. Default is .15.
#' @param plot draws a scatter plot of the minimum p-value from the covariate balance test against window length implemented by the companion command \code{rdwinselect}.
#' @param firststage reports the results from the first step when using tsls.
#' @param obsstep the minimum number of observations to be added on each side of the cutoff for the sequence of fixed-increment nested windows. Default is 2. This option is deprecated and only included for backward compatibility.
#'
#' @param vce heteroskedasticity-consistent variance estimator for \code{p > 0}: \code{HC1}, \code{HC2}, or \code{HC3} (default). Ignored when \code{p = 0}.
#'
#' @details
#' With \code{p > 0}, mean contrasts, fuzzy Anderson-Rubin tests, and fuzzy TSLS/Wald
#' use large-sample normal inference from the full polynomial regression, with
#' HC3 standard errors by default; no randomization p-value is computed.
#' HC3 does not guarantee finite-sample size control; TSLS/Wald also requires a sufficiently strong first stage.
#' TSLS uses structural residuals and leverage from projected second-stage regressors.
#' Fuzzy Anderson-Rubin confidence sets require an explicit treatment-effect grid in ci.
#' For ksmirnov, ranksum, all, or interfci, a positive p is replaced by \code{p = 0}
#' and a warning is issued at the end.
#'
#' With \code{p = 0}, the triangular and Epanechnikov kernels assign zero weight
#' to observations at the window endpoints. Large-sample inference uses only
#' positive weights, with HC2 for weighted mean differences and Anderson-Rubin
#' tests and HC1 for TSLS. Randomization draws still use the full window.
#' TSLS tests honor \code{nulltau} and the requested confidence level.
#'
#' @return
#' A list containing:
#' \item{sumstats}{matrix of full-sample and window-specific summary statistics.}
#' \item{obs.stat}{observed statistic or statistics.}
#' \item{p.value}{randomization p-value or p-values; \code{NA} when \code{p > 0}.}
#' \item{asy.pvalue}{asymptotic p-value or p-values.}
#' \item{window}{chosen window endpoints.}
#' \item{ci}{confidence interval; included only when \code{ci} is specified.}
#' \item{interf.ci}{confidence interval under interference; included only when
#' \code{interfci} is specified.}
#'
#' \item{p.requested, p}{requested and effective polynomial degrees.}
#' \item{vce}{HC variance estimator; \code{NA} when \code{p = 0}.}
#' \item{inference}{inference method used.}
#' \item{se}{standard error; included when the effective \code{p > 0}.}
#'
#' @examples
#' # Toy dataset
#' set.seed(123)
#' X <- array(rnorm(200),dim=c(100,2))
#' R <- X[,1] + X[,2] + rnorm(100)
#' Y <- 1 + R -.5*R^2 + .3*R^3 + (R>=0) + rnorm(100)
#' # Randomization inference in window (-.75,.75)
#' tmp <- rdrandinf(Y,R,wl=-.75,wr=.75,quietly=TRUE)
#' # Randomization inference in window (-.75,.75), all statistics
#' tmp <- rdrandinf(Y,R,wl=-.75,wr=.75,statistic='all',quietly=TRUE)
#' # Randomization inference with window selection
#' # Note: low number of replications to speed up process.
#' # The user should increase the number of replications.
#' tmp <- rdrandinf(Y,R,statistic='all',covariates=X,wmin=.5,wstep=.125,
#'                  rdwreps=500,level=0,quietly=TRUE)
#'
#'
#'
#' @export


rdrandinf <- function(Y,R,
                      cutoff = 0,
                      wl = NULL,
                      wr = NULL,
                      statistic = 'diffmeans',
                      p = 0,
                      evall = NULL,
                      evalr = NULL,
                      kernel = 'uniform',
                      fuzzy = NULL,
                      nulltau = 0,
                      d = NULL,
                      dscale = NULL,
                      ci,
                      interfci = NULL,
                      bernoulli = NULL,
                      reps = 1000,
                      seed = 666,
                      quietly = FALSE,
                      covariates,
                      obsmin = NULL,
                      wmin = NULL,
                      wobs = NULL,
                      wstep = NULL,
                      wasymmetric = FALSE,
                      wmasspoints = FALSE,
                      nwindows = 10,
                      dropmissing = FALSE,
                      rdwstat = 'diffmeans',
                      approx = FALSE,
                      rdwreps = 1000,
                      level = .15,
                      plot = FALSE,
                      firststage = FALSE,
                      obsstep = NULL, vce = "HC3"){


  ###############################################################################
  # Parameters and error checking
  ###############################################################################

  finish_inference <- rdlocrand_inference_scope()
  on.exit(finish_inference(), add = TRUE)

  randmech <- 'fixed margins'

  if (length(reps)!=1L || !is.finite(reps) || reps<1 || floor(reps)!=reps)
    stop('reps must be a positive integer')
  if (length(bernoulli)==1L) bernoulli <- rep(bernoulli,length(R))
  R.long <- R

  if (!is.null(fuzzy)){
    statistic <- ''
    if (is.numeric(fuzzy)==TRUE){
      fuzzy.stat <- 'ar'
      fuzzy.tr <- fuzzy
    } else {
      if (is.list(fuzzy) && length(fuzzy) == 2L) {
        fuzzy.tr <- as.numeric(fuzzy[[1]])
        fuzzy.method <- as.character(fuzzy[[2]])
      } else {
        fuzzy.tr <- as.numeric(fuzzy[-length(fuzzy)])
        fuzzy.method <- as.character(fuzzy[length(fuzzy)])
      }
      if (length(fuzzy.method) != 1L || is.na(fuzzy.method)) stop('fuzzy statistic not valid')
      if (fuzzy.method %in% c('ar', 'itt')) fuzzy.stat <- 'ar'
      else if (fuzzy.method == 'tsls') fuzzy.stat <- 'wald'
      else stop('fuzzy statistic not valid')
    }
  }
  else{fuzzy.stat  <- ''}
  inference <- rdlocrand_inference(p, statistic, vce,
                                   if (!is.null(interfci)) 'interfci' else NULL)
  p <- inference$p
  if (p > 0) vce <- inference$vce

  if (length(Y)!=length(R) || (!is.null(fuzzy) && length(fuzzy.tr)!=length(R)) ||
      (!is.null(bernoulli) && length(bernoulli)!=length(R))) stop('Input lengths must agree')
  keep <- complete.cases(Y,R)
  if (!is.null(fuzzy)) keep <- keep & !is.na(fuzzy.tr)
  if (!is.null(bernoulli)) keep <- keep & !is.na(bernoulli)
  if (!any(keep)) stop('No complete observations')
  Y <- Y[keep]
  R <- R[keep]
  if (!is.null(fuzzy)) fuzzy.tr <- fuzzy.tr[keep]
  if (!is.null(bernoulli)) bernoulli <- bernoulli[keep]

  if (cutoff<min(R,na.rm=TRUE) | cutoff>max(R,na.rm=TRUE)) stop('Cutoff must be within the range of the running variable')
  if (p<0) stop('p must be a positive integer')

  if (is.null(fuzzy)){
    rdlocrand_validate_choice(
      statistic,
      c('diffmeans','ttest','ksmirnov','ranksum','all'),
      paste(paste(statistic, collapse = ', '),'not a valid statistic')
    )
  }

  rdlocrand_validate_choice(
    kernel,
    c('uniform','triangular','epan'),
    paste(paste(kernel, collapse = ', '),'not a valid kernel')
  )
  if (kernel!='uniform' & !is.null(evall) & !is.null(evalr)){
    if (evall!=cutoff | evalr!=cutoff) stop('kernel only allowed when evall=evalr=cutoff')
  }
  if (kernel!='uniform' & statistic!='ttest' & statistic!='diffmeans' & is.null(fuzzy)) stop('kernel only allowed for diffmeans')
  if (!missing(ci)){
    if (!length(ci) || any(!is.finite(ci)) || ci[1]<=0 || ci[1]>=1)
      stop('ci requires a significance level strictly between 0 and 1 and finite grid values')
    if (statistic=='all') stop('Select one test statistic for confidence interval inversion')
  }
  if (!is.null(interfci)){
    if (interfci>1 | interfci<0) stop('interfci must be in [0,1]')
    if (statistic!='diffmeans' & statistic!='ttest' & statistic!='ksmirnov' & statistic!='ranksum') stop('interfci only allowed with ttest, ksmirnov or ranksum')
  }
  if (!is.null(bernoulli)){
    randmech <- 'Bernoulli'
    if (max(bernoulli,na.rm=TRUE)>1 | min(bernoulli,na.rm=TRUE)<0) stop('bernoulli probabilities must be in [0,1]')
    if (length(bernoulli)!=length(R)) stop('bernoulli should have the same length as the running variable')
  }
  if (!is.null(wl) & !is.null(wr)){
    wselect <- 'set by user'
    if (wl>=wr) stop('wl has to be smaller than wr')
    if (wl>cutoff | wr<cutoff) stop('window does not include cutoff')
  }
  if (is.null(wl) & !is.null(wr)) stop('wl not specified')
  if (!is.null(wl) & is.null(wr)) stop('wr not specified')
  if (!is.null(evall) & is.null(evalr)) stop('evalr not specified')
  if (is.null(evall) & !is.null(evalr)) stop('evall not specified')
  if (!is.null(d) & !is.null(dscale)) stop('cannot specify both d and dscale')

  Rc <- R - cutoff
  D <- as.numeric(Rc >= 0)

  n <- length(D)
  n1 <- sum(D)
  n0 <- n - n1

  restore_rng <- rdlocrand_seed_scope(seed)
  on.exit(restore_rng(), add = TRUE)

  ###############################################################################
  # Window selection
  ###############################################################################

  if (is.null(wl) & is.null(wr)){
    if (missing(covariates)){
      wl <- min(R,na.rm=TRUE)
      wr <- max(R,na.rm=TRUE)
      wselect <- 'run. var. range'
    } else {
      wselect <- 'rdwinselect'
      if (quietly==FALSE) cat('\nRunning rdwinselect...\n')
      rdwlength <- rdwinselect(R.long,covariates,cutoff=cutoff,obsmin=obsmin,obsstep=obsstep,wmin=wmin,wstep=wstep,wobs=wobs,
                               wasymmetric=wasymmetric,wmasspoints=wmasspoints,dropmissing=dropmissing,nwindows=nwindows,
                               statistic=rdwstat,p=p,vce=vce,approx=approx,reps=rdwreps,plot=plot,level=level,seed=seed,quietly=TRUE)
      if (seed>0) set.seed(seed) # match a direct test and its inversion in the selected window
      wl <- rdwlength$w_left
      wr <- rdwlength$w_right
      if (!is.finite(wl) || !is.finite(wr)) stop('No window passed the covariate balance tests')
      if (quietly==FALSE) cat('\nrdwinselect complete.\n')
    }
  }
  if (quietly==FALSE) cat(paste0('\nSelected window = [',round(wl,3),';',round(wr,3),'] \n'))


  if (!is.null(evall)&!is.null(evalr)){if (evall<wl | evalr>wr){stop('evall and evalr need to be inside window')}}

  ww <-  (round(R,8) >= round(wl,8)) & (round(R,8) <= round(wr,8))

  Yw <- Y[ww]
  Rw <- Rc[ww]
  Dw <- D[ww]

  if (!is.null(fuzzy)){
    Tw <- fuzzy.tr[ww]
  }

  if (!is.null(bernoulli)) Bew <- bernoulli[ww]
  if (!any(Dw==0) || !any(Dw==1)) stop('Window must contain observations on both sides of the cutoff')

  n.w <- length(Dw)
  n1.w <- sum(Dw)
  n0.w <- n.w - n1.w


  ###############################################################################
  # Summary statistics
  ###############################################################################

  sumstats <- array(NA,dim=c(5,2))
  sumstats[1,] <- c(n0,n1)
  sumstats[2,] <- c(n0.w,n1.w)
  mean0 <- mean(Yw[Dw==0],na.rm=TRUE)
  mean1 <- mean(Yw[Dw==1],na.rm=TRUE)
  sd0 <- sd(Yw[Dw==0],na.rm=TRUE)
  sd1 <- sd(Yw[Dw==1],na.rm=TRUE)
  sumstats[3,] <- c(mean0,mean1)
  sumstats[4,] <- c(sd0,sd1)
  sumstats[5,] <- c(wl,wr)

  if (is.null(d) & is.null(dscale)){
    delta <- .5*sd0
  }
  if (!is.null(d) & is.null(dscale)){
    delta <- d
  }
  if (is.null(d) & !is.null(dscale)){
    delta <- dscale*sd0
  }

  ###############################################################################
  # Weights
  ###############################################################################

  kweights <- rep(1,n.w)

  if (kernel!='uniform' && (wr==cutoff || wl==cutoff))
    stop('Nonuniform kernels require positive bandwidths on both sides')
  if (kernel=='triangular'){
    bwt <- wr - cutoff
    bwc <- wl - cutoff
    kweights[Dw==1] <- (1-abs(Rw[Dw==1]/bwt))*(abs(Rw[Dw==1]/bwt)<1)
    kweights[Dw==0] <- (1-abs(Rw[Dw==0]/bwc))*(abs(Rw[Dw==0]/bwc)<1)
  }
  if (kernel=='epan'){
    bwt <- wr - cutoff
    bwc <- wl - cutoff
    kweights[Dw==1] <- .75*(1-(Rw[Dw==1]/bwt)^2)*(abs(Rw[Dw==1]/bwt)<1)
    kweights[Dw==0] <- .75*(1-(Rw[Dw==0]/bwc)^2)*(abs(Rw[Dw==0]/bwc)<1)
  }


  ###############################################################################
  # Outcome adjustment: model and null hypothesis
  ###############################################################################

  if (!any(kweights[Dw==1]>0) || !any(kweights[Dw==0]>0))
    stop('Window must have positive weight on both sides of the cutoff')
  Y.adj <- Yw

  if (p>0){
    if (is.null(evall) & is.null(evalr)){
      evall <- cutoff
      evalr <- cutoff
    }
    R.adj <- Rw + cutoff - Dw*evalr - (1-Dw)*evall
    Rpoly <- poly(R.adj,order=p,raw=TRUE)

  }

  if (is.null(fuzzy)){
    Y.adj.null <- Y.adj - nulltau*Dw
  } else{
    Y.adj.null <- Y.adj - nulltau*Tw
  }


  ###############################################################################
  # Observed statistics and asymptotic p-values
  ###############################################################################


  if (p==0){
    if (is.null(fuzzy)){
      results <- rdrandinf.model(Y.adj.null,Dw,statistic=statistic,pvalue=TRUE,kweights=kweights,delta=delta)
    } else {
      results <- rdrandinf.model(Y.adj.null,Dw,statistic=fuzzy.stat,endogtr=Tw,pvalue=TRUE,kweights=kweights,delta=delta)
    }

    obs.stat <- as.numeric(results$statistic)

    if (fuzzy.stat=='wald'){
      firststagereg <- lm(Tw ~ Dw)
      # As in rdrandinf.model(), zero-weight units must not enter the robust variance.
      positive <- kweights > 0
      aux <- AER::ivreg(Yw ~ Tw | Dw,weights=kweights,subset=positive)
      obs.stat <- aux$coefficients["Tw"]
      se <- sqrt(diag(sandwich::vcovHC(aux,type='HC1'))['Tw'])
      critical <- if (missing(ci)) 1.96 else stats::qnorm(1-ci[1]/2)
      ci.lb <- obs.stat - critical*se
      ci.ub <- obs.stat + critical*se
      tstat <- (obs.stat-nulltau)/se
      asy.pval <- as.numeric(2*pnorm(-abs(tstat)))
      asy.power <- as.numeric(1-pnorm(1.96-delta/se)+pnorm(-1.96-delta/se))
    } else {
      asy.pval <- as.numeric(results$p.value)
      asy.power <- as.numeric(results$asy.power)
    }

  } else {
    if (fuzzy.stat == 'wald'){
      hc <- rdlocrand_hc_fit(Yw, Dw, Rpoly, kweights, vce, Tw)
      obs.stat <- hc$estimate
      tstat <- (obs.stat-nulltau)/hc$se
      firststagereg <- lm(Tw ~ Dw * Rpoly, weights=kweights)
    } else {
      Y.null <- Yw-nulltau*if (is.null(fuzzy)) Dw else Tw
      hc <- rdlocrand_hc_fit(Y.null, Dw, Rpoly, kweights, vce)
      obs.stat <- hc$estimate
      tstat <- obs.stat/hc$se
    }
    se <- hc$se
    asy.pval <- as.numeric(2*pnorm(-abs(tstat)))
    asy.power <- as.numeric(1-pnorm(1.96-delta/se)+pnorm(-1.96-delta/se))
  }


  ###############################################################################
  # Randomization-based inference
  ###############################################################################


  if (p==0 && fuzzy.stat!='wald'){
    if (!quietly) cat('\nRunning randomization-based test...\n')

    if (is.null(bernoulli)){
      max.reps <- choose(n.w,n1.w)
      if (reps > max.reps){
        reps <- max.reps
        if (!quietly) cat('Chosen no. of reps > total no. of permutations.\nreps set to ',reps,'.\n',sep='')
      }
    }
    stats.distr <- matrix(NA_real_, nrow = reps, ncol = if (statistic=='all') 3L else 1L)
    draw.stat <- if (is.null(fuzzy)) statistic else fuzzy.stat
    for (i in seq_len(reps)){
      if (is.null(bernoulli)){
        D.sample <- sample(Dw,replace=FALSE)
      } else {
        D.sample <- as.numeric(runif(n.w)<=Bew)
        if (all(D.sample==1) || all(D.sample==0)) next
      }
      if (kernel!='uniform' && (!any(kweights[D.sample==1]>0) || !any(kweights[D.sample==0]>0))) next
      stats.distr[i,] <- rdrandinf.model(Y.adj.null,D.sample,draw.stat,
                                       kweights=kweights,delta=delta)$statistic
    }

    if(quietly==FALSE) cat('Randomization-based test complete. \n')

    p.value <- rdlocrand_randomization_pvalue(stats.distr,obs.stat)
  } else {
    p.value <- NA
  }

  ###############################################################################
  # Confidence interval
  ###############################################################################

  if (!missing(ci)){
    ci.alpha <- ci[1]
    if (p > 0){
      if (length(ci) > 1 && fuzzy.stat != 'wald'){
        grid <- sort(unique(ci[-1]))
        pv <- vapply(grid, function(tau){
          yy <- Yw-tau*if (is.null(fuzzy)) Dw else Tw
          fit <- rdlocrand_hc_fit(yy, Dw, Rpoly, kweights, vce)
          2*pnorm(-abs(fit$estimate/fit$se))
        }, numeric(1))
        conf.int <- find_CI(pv, ci.alpha, grid)
      } else if (fuzzy.stat == 'ar'){
        stop('For fuzzy Anderson-Rubin confidence sets, supply the treatment-effect grid in ci.', call. = FALSE)
      } else {
        estimate <- obs.stat + if (fuzzy.stat == 'wald') 0 else nulltau
        conf.int <- matrix(estimate + c(-1,1)*stats::qnorm(1-ci.alpha/2)*se, nrow=1)
      }
      ci.lb <- conf.int[1,1]; ci.ub <- conf.int[1,2]
    } else if (fuzzy.stat!='wald'){

      wr_c <- wr - cutoff
      wl_c <- wl - cutoff

      opts <- list(Y=Y,R=Rc,p=p,wlist=wr_c,wlist_left=wl_c,ci=c(wl_c,wr_c),ci_alpha=ci.alpha,
                   statistic=if (is.null(fuzzy)) statistic else 'diffmeans',
                   fuzzy=if (is.null(fuzzy)) NULL else fuzzy.tr,bernoulli=bernoulli,
                   kernel=kernel,vce=vce,reps=reps,quietly=quietly,seed=seed,nodraw=TRUE)
      if (length(ci)>1) opts$tlist <- ci[-1]
      aux <- do.call(rdsensitivity,opts)
      conf.int <- aux$ci
    }
    else {
      conf.int <- c(ci.lb,ci.ub)
    }
    if (is.na(conf.int[1]) | is.na(conf.int[2])){
      warning('Consider a larger tlist in ci() option.')
    }
  }


  ###############################################################################
  # Confidence interval under interference
  ###############################################################################

  if (!is.null(interfci)){
    p.low <- interfci/2
    p.high <- 1-interfci/2
    qq <- quantile(stats.distr[is.finite(stats.distr)],probs=c(p.low,p.high))
    interf.ci <- c(obs.stat-as.numeric(qq[2]),obs.stat-as.numeric(qq[1]))
  }


  ###############################################################################
  # Output and display results
  ###############################################################################


  if (missing(ci) & is.null(interfci)){
    output <- list(sumstats = sumstats,
                   obs.stat = obs.stat,
                   p.value = p.value,
                   asy.pvalue = asy.pval,
                   window = c(wl,wr))
  }
  if (!missing(ci) & is.null(interfci)){
    output <- list(sumstats = sumstats,
                   obs.stat = obs.stat,
                   p.value = p.value,
                   asy.pvalue = asy.pval,
                   window = c(wl,wr),
                   ci = conf.int)
  }
  if (missing(ci) & !is.null(interfci)){
    output <- list(sumstats = sumstats,
                   obs.stat = obs.stat,
                   p.value = p.value,
                   asy.pvalue = asy.pval,
                   window = c(wl,wr),
                   interf.ci = interf.ci)
  }
  if (!missing(ci) & !is.null(interfci)){
    output <- list(sumstats = sumstats,
                   obs.stat = obs.stat,
                   p.value = p.value,
                   asy.pvalue = asy.pval,
                   window = c(wl,wr),
                   ci = conf.int,
                   interf.ci = interf.ci)
  }


  if (quietly==FALSE){
    if (statistic=='diffmeans'|statistic=='ttest'){statdisp = 'Diff. in means'}
    if (statistic=='ksmirnov'){statdisp = 'Kolmogorov-Smirnov'}
    if (statistic=='ranksum'){statdisp = 'Rank sum z-stat'}
    if (fuzzy.stat=='ar'){
      statdisp <- 'ITT'
    }
    if (fuzzy.stat=='wald'){statdisp = 'TSLS'}

    cat('\n\n')
    cat(format('Number of obs     =',    width = 18))
    cat(format(sprintf('%6.0f',n),       width = 14, justify='right')); cat("\n")
    cat(format('Order of poly     =',    width = 18))
    cat(format(sprintf('%6.0f',p),       width = 14, justify='right')); cat("\n")
    cat(format('Kernel type       =',    width = 18))
    cat(format(kernel,                   width = 14, justify='right')); cat("\n")
    if (p == 0){
    cat(format('Reps              =',    width = 18))
    cat(format(sprintf('%6.0f',reps),    width = 14, justify='right')); cat("\n")
    }
    cat(format('Window            =',    width = 18))
    cat(format(wselect,                  width = 14, justify='right')); cat("\n")
    cat(format('H0:          tau  =',    width = 18))
    cat(format(sprintf('%4.3f',nulltau), width = 14, justify='right')); cat("\n")
    if (p == 0){
    cat(format('Randomization     =',    width = 18))
    cat(format(randmech,                 width = 14, justify='right'))
    }
    cat('\n\n')

    cat(format("Cutoff c = ",           width = 10))
    cat(format(sprintf('%4.3f',cutoff), width = 8, justify='right'))
    cat(format("Left of c",             width = 12,justify='right'))
    cat(format("Right of c",            width = 12,justify='right')); cat("\n")

    cat(format("Number of obs",         width = 19,justify='right'))
    cat(format(sprintf('%6.0f',n0),     width = 12,justify='right'))
    cat(format(sprintf('%6.0f',n1),     width = 12,justify='right')); cat("\n")

    cat(format("Eff. number of obs",    width = 19,justify='right'))
    cat(format(sprintf('%6.0f',n0.w),   width = 12,justify='right'))
    cat(format(sprintf('%6.0f',n1.w),   width = 12,justify='right')); cat("\n")

    cat(format("Mean of outcome",       width = 19,justify='right'))
    cat(format(sprintf('%4.3f',mean0),  width = 12,justify='right'))
    cat(format(sprintf('%4.3f',mean1),  width = 12,justify='right')); cat("\n")

    cat(format("S.d. of outcome",       width = 19,justify='right'))
    cat(format(sprintf('%4.3f',sd0),    width = 12,justify='right'))
    cat(format(sprintf('%4.3f',sd1),    width = 12,justify='right')); cat("\n")

    cat(format("Window",                width = 19,justify='right'))
    cat(format(sprintf('%4.3f',wl),     width = 12,justify='right'))
    cat(format(sprintf('%4.3f',wr),     width = 12,justify='right')); cat("\n")
    cat('\n')

    cat(paste0(rep('=',80),collapse='')); cat('\n')

    if (firststage==TRUE & fuzzy.stat=='wald'){
      cat("First stage regression"); cat('\n')
      print(summary(firststagereg))
      cat(paste0(rep('=',80),collapse='')); cat('\n')
    }

    if (p > 0){
      cat(paste0('Large-sample inference, ', vce, '\n'))
      cat(sprintf('%19s %11s %12s %12s\n', 'Statistic', 'T', 'P>|T|', 'Std. error'))
      cat(sprintf('%19s %11.3f %12.3f %12.3f\n', statdisp, obs.stat, asy.pval, se))
    } else {
    cat(format('',              width = 31))
    cat(format('Finite sample', width = 20,justify='centre'))
    cat(format('Large sample',  width = 29,justify='centre'));cat('\n')

    cat(format('', width = 31))
    cat(paste0(rep('-',18),collapse=''))
    cat(format('', width = 2))
    cat(paste0(rep('-',29),collapse='')); cat('\n')

    cat(format('Statistic',            width = 19,justify='right'))
    cat(format('T',                    width = 11,justify='right'))
    cat(format('P>|T|',                width = 21,justify='centre'))
    cat(format('P>|T|',                width = 9,justify='left'))
    cat(format('Power vs d = ',        width = 13,justify='right'))
    cat(format(sprintf('%4.3f',delta), width = 7,justify='right')); cat('\n')

    cat(paste0(rep('=',80),collapse='')); cat('\n')


    if (statistic!='all'){

      cat(format(statdisp,                   width = 19, justify='right'))
      cat(format(sprintf('%4.3f',obs.stat),  width = 11, justify='right'))
      cat(format(sprintf('%1.3f',p.value),   width = 21, justify='centre'))
      cat(format(sprintf('%1.3f',asy.pval),  width = 9,  justify='left'))
      cat(format(sprintf('%1.3f',asy.power), width = 20, justify='right')); cat('\n')

    }

    if (statistic=='all'){

      cat(format('Diff. in means',              width = 19, justify='right'))
      cat(format(sprintf('%4.3f',obs.stat[1]),  width = 11, justify='right'))
      cat(format(sprintf('%1.3f',p.value[1]),   width = 21, justify='centre'))
      cat(format(sprintf('%1.3f',asy.pval[1]),  width = 9,  justify='left'))
      cat(format(sprintf('%1.3f',asy.power[1]), width = 20, justify='right')); cat('\n')

      cat(format('Kolmogorov-Smirnov',          width = 19, justify='right'))
      cat(format(sprintf('%4.3f',obs.stat[2]),  width = 11, justify='right'))
      cat(format(sprintf('%1.3f',p.value[2]),   width = 21, justify='centre'))
      cat(format(sprintf('%1.3f',asy.pval[2]),  width = 9,  justify='left'))
      cat(format(sprintf('%1.3f',asy.power[2]), width = 20, justify='right')); cat('\n')

      cat(format('Rank sum z-stat',             width = 19, justify='right'))
      cat(format(sprintf('%4.3f',obs.stat[3]),  width = 11, justify='right'))
      cat(format(sprintf('%1.3f',p.value[3]),   width = 21, justify='centre'))
      cat(format(sprintf('%1.3f',asy.pval[3]), width = 9,  justify='left'))
      cat(format(sprintf('%1.3f',asy.power[3]), width = 20, justify='right')); cat('\n')

    }

    }
    cat(paste0(rep('=',80),collapse='')); cat('\n')


    if (!missing(ci)){
      cat('\n')
      if (fuzzy.stat!='wald'){
        if(nrow(conf.int)==1){
          cat(paste0((1-ci.alpha)*100,'% confidence interval: [',signif(conf.int[1],7),', ',signif(conf.int[2],7),']\n'))
        } else{
          cat(paste0((1-ci.alpha)*100,'% confidence interval:'))
          cat('\n')
          print(signif(conf.int,7))
          cat('\n')
          cat('Note: CI is disconnected - each row is a subset of the CI')
        }
      } else {
        cat(paste0((1-ci.alpha)*100,'% confidence interval: [',signif(ci.lb,7),', ',signif(ci.ub,7),']\n'))
        cat('CI based on asymptotic approximation')
      }


    }

    if (!is.null(interfci)){
      cat('\n')
      cat(paste0((1-interfci)*100,'% confidence interval under interference: [',round(interf.ci[1],3),';',round(interf.ci[2],3),']')); cat('\n')
    }
  }
  output$p.requested <- inference$p.requested
  output$p <- p
  output$vce <- inference$vce
  output$inference <- if (p > 0) 'large-sample' else if (fuzzy.stat == 'wald') 'large-sample' else 'randomization'
  if (p > 0) output$se <- se
  return(output)
}
