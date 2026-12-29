********************************************************************************
* RDSENSITIVITY: sensitivity analysis for randomization inference in RD designs
* Authors: Matias Cattaneo, Rocio Titiunik, Gonzalo Vazquez-Bare
********************************************************************************
* !version 3.1.0 2026-12-29

version 13

capture program drop rdsensitivity
program define rdsensitivity, rclass sortpreserve
	
	syntax varlist (min=2 max=2 numeric) [if] [in] [, Cutoff(real 0)              ///
	                                                  wlist(numlist)              ///
													  wlist_left(numlist)         ///
													  tlist(numlist min=1)        ///
													  STATistic(string)           ///
													  VCE(string)                ///
													 p(integer 0)                ///
													  evalat(string)              ///
													  kernel(string)              ///
													  fuzzy(varname numeric)       ///
                                                      bernoulli(varname numeric)   ///
													  ci(numlist min=1 max=2)     ///
													  ci_alpha(real 0.05)         ///
													  reps(integer 1000)          ///
													  seed(integer 666)           ///
													  saving(string)              ///
													  noDOTS                      ///
													  noDRAW                      ///
													  verbose ]
    local poly_unavailable ""
    rdlocrand_inference, p(`p') statistic(`statistic') vce(`vce') `poly_unavailable'
    local p_requested = r(p_requested)
    local p = r(p)
    local vce "`r(vce)'"
    local poly_warning "`r(warning)'"


	tokenize `varlist'
	local outvar "`1'"
	local runv_aux "`2'"
	marksample touse
    if "`fuzzy'`bernoulli'"!="" markout `touse' `fuzzy' `bernoulli'
    if "`bernoulli'"!="" local be_opt "bernoulli(`bernoulli')"
    if `ci_alpha'<=0 | `ci_alpha'>=1 {
        di as error "ci_alpha must be strictly between 0 and 1"
        exit 198
    }

	quietly summarize `runv_aux' if `touse'
	if(`cutoff' <= r(min) | `cutoff' >= r(max)) {
		display as error "cutoff must be within the range of running variable"
		exit 125
	}
	
	tempvar runvar treated
	qui gen double `runvar' = `runv_aux' - `cutoff'
	qui gen double `treated' = `runvar'>=0
	
	if "`statistic'"==""|"`statistic'"=="diffmeans"|"`statistic'"=="ttest"{
		local statdisp "Diff. in means"
	}
	else if "`statistic'"=="ksmirnov" {
		local statdisp "Kolmogorov-Smirnov"
	}
	else if "`statistic'"=="ranksum"{
		local statdisp "Rank sum z-stat"
	}
	else {
		di "`statistic' not a valid statistic"
		exit 198
	}
	
	local stat_opt "stat(`statistic')"
	
	if "`evalat'"!=""&"`evalat'"!="means"&"`evalat'"!="cutoff"{
		di as error "evalat only admits means or cutoff"
		exit 198
	}

	if "`kernel'"!=""{
		local kernel_opt "kernel(`kernel')"
	}
	
	if "`fuzzy'"!=""{
		local fuzzy_opt "fuzzy(`fuzzy')"
        local stat_opt ""
		local statdisp "Anderson-Rubin"
	}
	
	if "`tlist'"=="" & `p'!=0{
		di as error "need to specify tlist when p>0"
		exit 198
	}
	
	if "`wlist_left'"!=""{
		if "`wlist'"==""{
			di as error "need to specify wlist when wlist_left is specified"
			exit 198
		}
		else{
			numlist "`wlist'"
			local nw: word count `r(numlist)'
			numlist "`wlist_left'"
			local nw_left: word count `r(numlist)'
			if `nw'!=`nw_left'{
				di as error "lengths of wlist and wlist_left need to coincide"
				exit 198
			}
		}
	}
	
	if "`ci'"!=""{
		local ci_count: word count `ci'
		if `ci_count'!=2{
			di as error "need to specify wl and wr in ci option"
			exit 198
		}
	}
	
	if "`evalat'"=="cutoff"{
		local evalr = 0
		local evall = 0
		local eval_opt "evall(`evall') evalr(`evalr')"
	}

	
********************************************************************************
** Default wlist
********************************************************************************
	
	if "`wlist'"==""{
		qui rdwinselect `runvar' if `touse', wobs(5)
		local nw = r(nwindows)
		mat Waux = r(results)
		mat wlist_mat = (Waux[1...,5]' \ Waux[1...,6]')
	}
	else{
		numlist "`wlist'"
		local nw: word count `r(numlist)'
		local wlist_expanded "`r(numlist)'"
		if "`wlist_left'"!=""{
			numlist "`wlist_left'"
			local wlist_left_expanded "`r(numlist)'"
		}
		mat wlist_mat = J(2,`nw',.)
		forvalues w = 1/`nw'{
			local w_right: word `w' of `wlist_expanded'
			mat wlist_mat[2,`w'] = `w_right' - `cutoff'
			if "`wlist_left'"==""{
				mat wlist_mat[1,`w'] = -wlist_mat[2,`w']
			}
			else{
				local w_left: word `w' of `wlist_left_expanded'
				mat wlist_mat[1,`w'] = `w_left' - `cutoff'
			}
		}
	}


********************************************************************************
** Default tlist
********************************************************************************

    if "`tlist'"=="" {
        tempvar first
        qui gen byte `first' = `touse' & inrange(float(`runvar'),float(wlist_mat[1,1]),float(wlist_mat[2,1]))
        qui sum `treated' if `first', meanonly
        if r(N)<=2 | r(min)==r(max) {
            di as error "Too few observations to construct the default grid. Supply tlist()."
            exit 198
        }
        local target "`treated'"
        if "`fuzzy'"=="" {
            qui reg `outvar' `treated' if `first'
        }
        else {
            local target "`fuzzy'"
            capture quietly ivregress 2sls `outvar' (`fuzzy'=`treated') if `first', small
            if _rc {
                di as error "Cannot estimate the first-window IV model. Supply tlist()."
                exit 198
            }
        }
        tempname center radius
        scalar `center' = _b[`target']
        scalar `radius' = max(1.96,-invnormal(`ci_alpha'/2))*_se[`target']
        forvalues j=-5/5 {
            local value : display %24.17g (`center' + `radius'*(`j'/5))
            if missing(`value') | (`j'>-5 & `value'<=`center'+`radius'*((`j'-1)/5)) {
                di as error "Cannot construct a nondegenerate grid. Supply tlist() explicitly."
                exit 198
            }
            local tlist "`tlist' `value'"
        }
    }
    else {
        numlist "`tlist'", sort
        local tlist "`r(numlist)'"
        local tlist : list uniq tlist
    }
    local nt: word count `tlist'

    if "`ci'"!="" {
        tokenize `ci'
        local ci_l = `1' - `cutoff'
        local ci_r = `2' - `cutoff'
        local pos = 0
        forvalues w = 1/`nw' {
            if abs(wlist_mat[1,`w']-`ci_l')<=1e-12*(1+abs(`ci_l')) & ///
               abs(wlist_mat[2,`w']-`ci_r')<=1e-12*(1+abs(`ci_r')) {
                local pos = `w'
                continue, break
            }
        }
        if !`pos' {
            di as error "window specified in ci not in wlist"
            exit 198
        }
    }

********************************************************************************
** Results
********************************************************************************

	mat Res = J(`nt',`nw',.)
	mat Rows = J(`nt',1,.)
	mat Cols = J(`nw',1,.)
	mat tlist_vec = J(1,`nt',.)
	local matrows ""
	local matcols ""

	if `p'==0 di _newline as text "Running randomization-based test..."
    else di _newline as text "Running large-sample tests, " upper("`vce'")
	
	local count = 1	
	forvalues w = 1/`nw'{
		
		local w_left = wlist_mat[1,`w']
		local w_right = wlist_mat[2,`w']
		
		mat Cols[`w',1] = `w_right' + `cutoff'
		local wname = round(`w_right'+`cutoff',.001)
		local matcols " `matcols' `""`wname'""'"	
		
		if "`dots'"==""{
			di as text "w = [" as res %9.3f `w_left'+`cutoff' _c as text " , " as res %9.3f `w_right'+`cutoff' as text "]" _newline
		}
		
		if "`evalat'"=="means"{
			qui sum `runv_aux' if `treated'==1 & `runvar'<=`w_right' & `runvar'>=`w_left' & `touse'
			local evalr = r(mean)-`cutoff'
			qui sum `runv_aux' if `treated'==0 & `runvar'<=`w_right' & `runvar'>=`w_left' & `touse'
			local evall = r(mean)-`cutoff'
			local eval_opt "evall(`evall') evalr(`evalr')"
		}
		
		local row = 1		
		foreach t of local tlist{
			mat tlist_vec[1,`row'] = `t'
			qui rdrandinf `outvar' `runvar' if `touse', wl(`w_left') wr(`w_right') p(`p') reps(`reps') nulltau(`t') ///
				`stat_opt' `eval_opt' `kernel_opt' `fuzzy_opt' `be_opt' vce(`vce') seed(`seed')
			if `p'==0 mat Res[`row',`w'] = r(randpval)
            else mat Res[`row',`w'] = r(asy_pval)
			
			if "`dots'"==""{
				*if mod(`count',`nt')!=0{
				if mod(`count',50)!=0{
					di as text "." _cont
				}
				else{
					di as text ". `count'"
				}
			}
			
			local ++row
			local ++count
		}

	}
	
	di _newline as text "Sensitivity analysis complete."

	local row = 1
	foreach t of local tlist{
		mat Rows[`row',1]=`t'
		local matrows " `matrows' `""`t'""'"
		local ++row
	}

	mat colnames Res = `matcols'
	mat rownames Res = `matrows'

	if "`verbose'"!=""{
		if colsof(Res)>=10{
			matlist Res[1...,1..10]
		}
		else {
			matlist Res
		}
	}
	
	
********************************************************************************
** Confidence interval
********************************************************************************

	if "`ci'"!=""{
		mat pvals = Res[1...,`pos']'
		mata: pvals = st_matrix("pvals")
		mata: tlist_vec = st_matrix("tlist_vec")
		mata: rdlocrand_confint(pvals,`ci_alpha',tlist_vec)
		local waux_left = wlist_mat[1,`pos']+`cutoff'
		local waux_right = wlist_mat[2,`pos']+`cutoff'

		di as text _newline "Confidence interval for w = [" as res %9.3f `waux_left' _c as text " , " as res %9.3f `waux_right' as text "]" _newline
		di as text "{hline 18}{c TT}{hline 23}"
		di as text "{ralign 18:Statistic}{c |}" 		_col(16) "   [" (1-`ci_alpha')*100 "% Conf. Interval]"
		di as text "{hline 18}{c +}{hline 23}"
		di as text "{ralign 18:`statdisp'}{c |}" 		_col(22) as res %11.6g CI[1,1] _col(34) as res %11.6g CI[1,2]
		if rowsof(CI)>1{
			local jmax = rowsof(CI)
			forvalues j = 2/`jmax'{
				di as text _col(19) "{c |}" _col(22) as res %11.6g CI[`j',1] _col(34) as res %11.6g CI[`j',2]
			}
		}
		di as text "{hline 18}{c BT}{hline 23}"
		
        local edge = inrange(pvals[1,1],`ci_alpha',1) | inrange(pvals[1,`nt'],`ci_alpha',1)
        if `edge' di as error "Warning: confidence set reaches a grid endpoint. Consider a wider grid."
        return scalar ci_boundary = `edge'
		return matrix CI = CI
	}
	
********************************************************************************
** Plot
********************************************************************************
	
    if "`draw'"=="" | "`saving'"!="" {
	preserve
	clear
	qui {
		svmat double Rows, name(T)
		expand `nw'
		sort T1, stable
		svmat double Cols, name(W)
		replace W1 = W1[_n-`nw'] if W1 == .

		gen double pvalue = .

		local n = 1

		forv r=1/`nt'{
			forv c=1/`nw'{
				qui replace pvalue = Res[`r',`c'] in `n'
				local ++n
			}
		}

		rename W1 w
		rename T1 t
		
		if "`draw'"==""{
            local unique_w = 1
            forvalues j = 2/`nw' {
                if Cols[`j',1]<=Cols[`j'-1,1] local unique_w = 0
            }
            if `nw'>1 & `nt'>1 & `unique_w' {
                twoway contour pvalue t w, ccuts(0(0.05)1)
            }
            else noisily di as text "Plot requires increasing right endpoints and at least two treatment effects."
		}
		
		if "`saving'"!=""{
			save "`saving'", replace
		}
	}
	restore
    }
	
	
********************************************************************************
** Return values
********************************************************************************
	
    return matrix tlist = tlist_vec
	return matrix results = Res

    return scalar p_requested = `p_requested'
    return scalar p = `p'
    return local p_warning "`poly_warning'"
    if `p'>0 return local vce "`vce'"
    if "`poly_warning'"!="" di as error "Warning: `poly_warning'"

end
