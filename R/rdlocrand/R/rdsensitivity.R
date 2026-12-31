###############################################################################
# rdsensitivity: sensitivity analysis for randomization inference in RD
# !version 3.1.1 31-Dec-2026
# Authors: Matias Cattaneo, Rocio Titiunik, Gonzalo Vazquez-Bare
###############################################################################

#' Sensitivity analysis for RD designs under local randomization
#'
#' \code{rdsensitivity} analyzes the sensitivity of randomization p-values
#' and confidence intervals to different window lengths.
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
#' @param wlist the list of windows to the right of the cutoff. By default the first window has at least 10 observations per side. Each step adds at least 5 per side, for up to 10 windows.
#' @param wlist_left the list of windows to the left of the cutoff. If not specified, the windows are constructed symmetrically around the cutoff based on the values in wlist.
#' @param tlist treatment effects under the null. By default, 11 unrounded values span the first window's OLS or two-stage least squares estimate plus or minus the conventional standard error times the larger of 1.96 and the requested normal critical value. Supply a wider grid if an endpoint is accepted.
#' @param bernoulli individual assignment probabilities for Bernoulli randomization. By default the number treated is fixed.
#' @param statistic the randomization test statistic to be used. Allowed options are \code{diffmeans} (difference in means statistic), \code{ksmirnov} (Kolmogorov-Smirnov statistic), and \code{ranksum} (Wilcoxon-Mann-Whitney standardized statistic). Default option is \code{diffmeans}. The statistic \code{ttest} is equivalent to \code{diffmeans} and included for backward compatibility.
#' @param p the order of the polynomial for the outcome adjustment model. Default is 0.
#' @param evalat specifies the point at which the adjusted variable is evaluated. Allowed options are \code{cutoff} and \code{means}. Default is \code{cutoff}.
#' @param kernel specifies the type of kernel to use as a weighting scheme. Allowed kernel types are \code{uniform} (uniform kernel), \code{triangular} (triangular kernel), and \code{epan} (Epanechnikov kernel). Default is \code{uniform}.
#' @param fuzzy indicates that the RD design is fuzzy. \code{fuzzy} should be specified as a vector containing the values of the endogenous treatment variable. This option uses an Anderson-Rubin/intention-to-treat statistic.
#' @param ci returns the confidence interval corresponding to the indicated window length. \code{ci} must be a two-element vector containing the left and right limits of the window. Default alpha is .05 (95\% level CI).
#' @param ci_alpha specifies the value of alpha for the confidence interval. Default alpha is .05 (95\% level CI).
#' @param reps the number of replications. Default is 1000.
#' @param seed the seed to be used for the randomization tests.
#' @param nodraw suppresses contour plot.
#' @param quietly suppresses the output table.
#'
#' @param vce heteroskedasticity-consistent variance estimator for \code{p > 0}: \code{HC1}, \code{HC2}, or \code{HC3} (default). Ignored when \code{p = 0}.
#'
#' @details
#' With \code{p > 0}, the grid contains large-sample normal p-values for mean contrasts
#' or fuzzy Anderson-Rubin tests, with HC3 standard errors by default. Supply tlist
#' explicitly; confidence sets invert these tests over the supplied grid.
#' For ksmirnov or ranksum, a positive p is replaced by \code{p = 0} and a warning
#' is issued at the end. Inference with \code{p = 0} is unchanged.
#'
#' @return
#' A list containing:
#' \item{tlist}{treatment-effect grid.}
#' \item{wlist}{right endpoints of the window grid.}
#' \item{wlist_left}{left endpoints of the window grid.}
#' \item{results}{matrix of p-values for each treatment-effect and window pair.}
#' \item{ci}{confidence interval; included only when \code{ci} is specified.}
#'
#' \item{p.requested, p}{requested and effective polynomial degrees.}
#' \item{vce}{HC variance estimator; \code{NA} when \code{p = 0}.}
#' \item{inference}{inference method used.}
#'
#' @examples
#' # Toy dataset
#' set.seed(123)
#' R <- runif(100,-1,1)
#' Y <- 1 + R -.5*R^2 + .3*R^3 + (R>=0) + rnorm(100)
#' # Sensitivity analysis
#' # Note: low number of replications to speed up process.
#' # The user should increase the number of replications.
#' tmp <- rdsensitivity(Y,R,wlist=seq(.75,2,by=.25),tlist=seq(0,5,by=1),
#'                      reps=500,nodraw=TRUE,quietly=TRUE)
#'
#'
#' @export


rdsensitivity <- function(Y,R,
                          cutoff = 0,
                          wlist,
                          wlist_left,
                          tlist,
                          statistic = 'diffmeans',
                          p = 0,
                          evalat = 'cutoff',
                          kernel = 'uniform',
                          fuzzy = NULL,
                          ci = NULL,
                          ci_alpha = 0.05,
                          reps = 1000,
                          seed = 666,
                          nodraw = FALSE,
                          quietly = FALSE, vce = "HC3", bernoulli = NULL){


  ###############################################################################
  # Parameters and error checking
  ###############################################################################

  finish_inference <- rdlocrand_inference_scope()
  on.exit(finish_inference(), add = TRUE)

  if (cutoff<min(R,na.rm=TRUE) | cutoff>max(R,na.rm=TRUE)) stop('Cutoff must be within the range of the running variable')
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
  inference <- rdlocrand_inference(p, statistic, vce)
  p <- inference$p
  if (p > 0) vce <- inference$vce
  if (missing(tlist) & p!=0) stop('need to specify tlist when p>0')
  if (!missing(wlist_left)){
    if (missing(wlist)) stop('Need to specify wlist when wlist_left is specified')
    if (length(wlist)!=length(wlist_left)) stop('Lengths of wlist and wlist_left need to coincide')
  }
  if(!is.null(ci) & length(ci)!=2) stop('Need to specify wleft and wright in CI option')

  restore_rng <- rdlocrand_seed_scope(seed)
  on.exit(restore_rng(), add = TRUE)

  if (length(ci_alpha)!=1L || !is.finite(ci_alpha) || ci_alpha<=0 || ci_alpha>=1)
    stop('ci_alpha must be strictly between 0 and 1')
  if (!missing(tlist)){
    if (!length(tlist) || any(!is.finite(tlist))) stop('tlist must contain finite values')
    tlist <- sort(unique(tlist))
  }
  if (length(bernoulli)==1L) bernoulli <- rep(bernoulli,length(R))
  if (length(Y)!=length(R) || (!is.null(fuzzy) && length(fuzzy)!=length(R)) ||
      (!is.null(bernoulli) && length(bernoulli)!=length(R))) stop('Input lengths must agree')
  data <- cbind(Y,R,fuzzy,bernoulli)
  data <- data[complete.cases(data),,drop=FALSE]
  if (!is.null(fuzzy)) fuzzy <- data[,3]
  if (!is.null(bernoulli)) bernoulli <- data[,ncol(data)]
  Y <- data[,1]
  R <- data[,2]

  Rc <- R - cutoff
  D <- as.numeric(Rc >= 0)


  ###############################################################################
  # Default window list
  ###############################################################################

  if (missing(wlist)){
    aux <- rdwinselect(Rc,wobs=5,quietly=TRUE)
    wlist <- aux$results[,7]
    wlist_left <- aux$results[,6]
    wlist_orig <- wlist + cutoff
    wlist_left_orig <- wlist_left + cutoff
  } else{
    wlist_orig <- wlist
    wlist <- wlist - cutoff
    if(missing(wlist_left)){
      wlist_left <- -wlist
      wlist_left_orig <- wlist_left + cutoff
    } else{
      wlist_left_orig <- wlist_left
      wlist_left <- wlist_left - cutoff
    }
  }

  wnum <- length(wlist)
  if (!wnum || any(!is.finite(c(wlist,wlist_left)))) stop('Window endpoints must be finite')
  if (!is.null(ci)){
    matches <- which(abs(wlist_left-(ci[1]-cutoff)) <= 1e-12*(1+abs(ci[1]-cutoff)) &
                     abs(wlist-(ci[2]-cutoff)) <= 1e-12*(1+abs(ci[2]-cutoff)))
    if (!length(matches)) stop('window specified in ci not in wlist')
    col <- matches[1]
  }

  ###############################################################################
  # Default tau list
  ###############################################################################

  if (missing(tlist)){
    first <- round(Rc,8) >= round(wlist_left[1],8) & round(Rc,8) <= round(wlist[1],8)
    y <- Y[first]
    d <- D[first]==1
    n1 <- sum(d)
    n0 <- sum(!d)
    if (!n0 || !n1 || length(y)<=2)
      stop('Too few observations to construct the default grid. Supply tlist.')
    # With one binary instrument the IV slope is a ratio of mean differences.
    treatment <- if (is.null(fuzzy)) as.numeric(d) else fuzzy[first]
    stage <- mean(treatment[d])-mean(treatment[!d])
    if (!is.finite(stage) || stage==0)
      stop('No first-stage difference. Supply tlist for Anderson-Rubin tests.')
    center <- (mean(y[d])-mean(y[!d]))/stage
    residual <- y-center*treatment
    se <- sqrt(sum((residual-mean(residual))^2)/(length(y)-2)*(1/n0+1/n1))/abs(stage)
    radius <- max(1.96,stats::qnorm(ci_alpha/2, lower.tail=FALSE))*se
    tlist <- center + radius*((-5:5)/5)
    if (any(!is.finite(tlist)) || any(diff(tlist)<=0))
      stop('Cannot construct a nondegenerate grid. Supply tlist explicitly.')
  }

  ###############################################################################
  # Sensitivity analysis
  ###############################################################################

  results <- array(NA,dim=c(length(tlist),length(wlist)))
  if (quietly==FALSE) {cat('\nRunning sensitivity analysis...\n')}

  row <- 1
  for (t in tlist){
    for (w in 1:wnum){
      wright <- wlist[w]
      wleft <- wlist_left[w]
      if (evalat=='means'){
        ww <- (round(Rc,8) >= round(wleft,8)) & (round(Rc,8) <= round(wright,8))
        Rw <- Rc[ww]
        Dw <- D[ww]
        evall <- mean(Rw[Dw==0])
        evalr <- mean(Rw[Dw==1])
      } else{
        evall <- NULL
        evalr <- NULL
      }

      aux <- rdrandinf(Y,Rc,wl=wleft,wr=wright,p=p,reps=reps,nulltau=t,
                       statistic=statistic,kernel=kernel,evall=evall,evalr=evalr,
                       fuzzy=fuzzy,vce=vce,seed=seed,quietly=TRUE,bernoulli=bernoulli)
      results[row,w] <- if (p > 0) aux$asy.pvalue else aux$p.value
    }
    row <- row + 1
  }
  if (quietly==FALSE) cat('Sensitivity analysis complete.\n')


  ###############################################################################
  # Confidence interval
  ###############################################################################

  if (!is.null(ci)){
    conf.int <- find_CI(results[,col],ci_alpha,tlist)
    rownames(conf.int) <- NULL
  }

  ###############################################################################
  # Output
  ###############################################################################

  if (is.null(ci)){
    output <- list(tlist = tlist, wlist = wlist_orig, wlist_left = wlist_left_orig, results = results)
  } else {
    output <- list(tlist = tlist, wlist = wlist_orig, wlist_left = wlist_left_orig, results = results, ci = conf.int)
  }


  ###############################################################################
  # Plot
  ###############################################################################

  if (nodraw==FALSE){
    if (dim(results)[2]==1){
      warning('need a window grid to draw plot')
    } else if (dim(results)[1]==1){
      warning('need a tau grid to draw plot')
    } else if (any(diff(wlist_orig)<=0)){
      warning('Plot requires increasing right endpoints. Returning results without a plot.')
    } else {
      filled.contour(wlist_orig,tlist,t(results),
                     xlab='window',ylab='treatment effect',
                     key.title=title(main = 'p-value',cex.main=.8),
                     levels=seq(0,1,by=.01),col=gray.colors(100,1,0))

    }
  }

  output$p.requested <- inference$p.requested
  output$p <- p
  output$vce <- inference$vce
  output$inference <- if (p > 0) 'large-sample' else 'randomization'
  if (p > 0 && !quietly) cat(paste0('Large-sample inference, ', vce, '\n'))
  return(output)

}
