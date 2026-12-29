*! version 3.1.0 2026-12-29
*! Internal randomization p-values and interference quantiles
program define rdlocrand_randp, rclass
    version 13
    // draws is a Mata matrix, observed is a Stata row vector.
    syntax [using/], observed(name) [draws(name) INTERFci(real 0)]
    // permute stores its simulated statistics in column order.
    if "`using'"!="" {
        preserve
        quietly use "`using'", clear
        tempname draws
        mata: `draws' = st_data(., 1..cols(st_matrix("`observed'")))
        restore
    }
    tempname pv quantiles
    mata: rdlocrand_draw_summary(`draws', st_matrix("`observed'"), `interfci', "`pv'", "`quantiles'")
    if "`using'"!="" mata: mata drop `draws'
    return matrix p = `pv'

    if `interfci'>0 return matrix quantiles = `quantiles'
end

mata:
// Linear interpolation on sorted valid draws, as in R and Python.
real scalar rdlocrand_quantile(real colvector x, real scalar p)
{
    real scalar pos, lo
    if (!rows(x)) return(.)
    pos = 1 + (rows(x)-1)*p
    lo = floor(pos)
    return(x[lo] + (pos-lo)*(x[ceil(pos)]-x[lo]))
}

real scalar rdlocrand_randp(real colvector draws, real scalar obs)
{
    real colvector valid
    real scalar tol
    valid = sort(abs(select(draws, draws :< .)), 1)
    if (obs >= . | !rows(valid)) return(.)
    // Keep ties despite rounding, without scaling by the most extreme draw.
    tol = sqrt(epsilon(1))*rdlocrand_quantile(valid, .75)
    return(mean(valid :>= abs(obs)-tol))
}

void rdlocrand_draw_summary(real matrix draws, real rowvector obs,
                            real scalar alpha, string scalar pv, string scalar q)
{
    real rowvector p
    real colvector valid
    real scalar j
    p = J(1, cols(draws), .)
    for (j=1; j<=cols(draws); j++) {
        p[j] = rdlocrand_randp(draws[.,j], obs[j])
    }
    st_matrix(pv, p)
    if (alpha > 0) {
        valid = sort(select(draws, draws :< .), 1)
        st_matrix(q, (rdlocrand_quantile(valid, alpha/2), rdlocrand_quantile(valid, 1-alpha/2)))
    }
}
end
