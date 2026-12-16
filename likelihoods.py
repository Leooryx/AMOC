import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2

from constants import *
from utils import *



penalty = True



# 1. Ornstein-Uhlenbeck likelihood on stationary data. 

def OU_negloglik(pars):
    data = statio_data
    
    alpha0 = max(pars[0], 0.001)
    mu0    = pars[1]
    sigma2 = max(0, pars[2]) 
    n      = len(data)
    
    Xupp   = data[1:]
    Xlow   = data[:-1]
    
    gamma2 = sigma2 / (2 * alpha0)
    rho   = np.exp(-alpha0 * delta_t)
    
    Xupp   = data[1:]
    Xlow   = data[:-1]
    
    
    m_part = Xupp - Xlow * rho - mu0 * (1 - rho) #observation minus the mean of transition distribution
    v_part = gamma2 * (1 - rho**2) # variance of transition distribution
    
    loglik = (- n * np.log(v_part) - np.sum(m_part**2 / v_part)) #* (bounds["a"][0] <= a <= bounds["a"][1] and bounds["tau"][0] <= tau <= bounds["tau"][1])
    return -loglik


# 2. Pseudo-likelihood (Strang splitting) on non-stationary data

# unlike the article's code, here we use the pseudo likelihood to estimate all params
def pseudo_negloglik(pars):
    
    data = nonstatio_data

    # these 3 params were pre-computed via plug-in (cf. article)
    alpha = pars[0]
    mu    = pars[1]
    sigma2 = pars[2]
    
    tau = pars[3]
    a = pars[4]

    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)

    n = len(data)

    
    
    Xupp    = data[1:]
    Xlow    = data[:-1]
    
    time_seq = delta_t * np.arange(1, n)
    lam_seq    = lambda0 * (1 - time_seq / tau)
    alpha_seq  = 2 * np.sqrt(-a * lam_seq)
    gamma2_seq = sigma2 / (2 * alpha_seq)
    rho_seq    = np.exp(-alpha_seq * delta_t)
    mu_seq     = m + np.sqrt(-lam_seq / a)
    
    fh_half_tmp    = a * delta_t * (Xlow - mu_seq) / 2
    fh_half_tmpupp = a * delta_t * (Xupp - mu_seq) / 2
    
    fh_half     = (mu_seq * fh_half_tmp + Xlow) / (fh_half_tmp + 1)
    fh_half_inv = (mu_seq * fh_half_tmpupp - Xupp) / (fh_half_tmpupp - 1)
    
    mu_h        = fh_half * rho_seq + mu_seq * (1 - rho_seq)
    m_part      = fh_half_inv - mu_h
    var_part    = gamma2_seq * (1 - rho_seq**2)
    
    det_Dfh_half_inv = 1 / (a * delta_t * (Xupp - mu_seq) / 2 - 1)**2
    

    pen=0.004
    pen_term = pen * n * (1/a - 1) if a < 1 else 0
    
    loglik = - np.sum(np.log(var_part)) - np.sum(m_part**2 / var_part) + \
              2 * np.sum(np.log(det_Dfh_half_inv)) - pen_term
              
    return -loglik


def joint(pars): 
    alpha, mu, sigma2, tau, a = pars
    
    # stationary likelihood
    Xupp_s, Xlow_s = statio_data[1:], statio_data[:-1]
    n_s = len(statio_data) - 1 # number of transition = number of points - 1 or 2
    
    gamma2 = sigma2 / (2 * alpha)
    rho = np.exp(-alpha * delta_t)
    
    m_part_s = Xupp_s - Xlow_s * rho - mu * (1 - rho)
    v_part_s = gamma2 * (1 - rho**2)
    
    ll_ou = 0.5 * (- n_s * np.log(v_part_s) - np.sum(m_part_s**2 / v_part_s))
    
    # Non-stationary distribution
    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)
    
    Xupp_ns, Xlow_ns = nonstatio_data[1:], nonstatio_data[:-1]
    n_ns = len(nonstatio_data) - 1
    time_seq = delta_t * np.arange(0, n_ns) # from the corrected version of the article: we need t_{i-1} not t_i
    
    # Évolution de lambda(t)
    lam_seq = lambda0 * (1 - time_seq / tau)
        
    alpha_seq  = 2 * np.sqrt(-a * lam_seq)
    gamma2_seq = sigma2 / (2 * alpha_seq)
    rho_seq    = np.exp(-alpha_seq * delta_t)
    mu_seq     = m + np.sqrt(-lam_seq / a)
    
    fh_half_tmp    = a * delta_t * (Xlow_ns - mu_seq) / 2
    fh_half_tmpupp = a * delta_t * (Xupp_ns - mu_seq) / 2
    
    fh_half     = (mu_seq * fh_half_tmp + Xlow_ns) / (fh_half_tmp + 1)
    fh_half_inv = (mu_seq * fh_half_tmpupp - Xupp_ns) / (fh_half_tmpupp - 1)
    
    mu_h     = fh_half * rho_seq + mu_seq * (1 - rho_seq)
    m_part_ns= fh_half_inv - mu_h
    var_part_ns = gamma2_seq * (1 - rho_seq**2)
    
    det_Dfh = 1 / (a * delta_t * (Xupp_ns - mu_seq) / 2 - 1)**2
    
    # removed penalty
    pen_term = (0.004 * n_ns * (1/a - 1) if a < 1 else 0) if penalty else 0
    
    ll_ns = - 0.5 * np.sum(np.log(var_part_ns)) - 0.5 * np.sum(m_part_ns**2 / var_part_ns) + \
             np.sum(np.log(det_Dfh)) - pen_term
             
    joint_ll = ll_ou + ll_ns
    return -joint_ll  

def approx_chi2(pars): 
    max_loglik_global = 2682.973216054774 if penalty else 2683.733594608748
    logR = -joint(pars) - max_loglik_global
    return -chi2.logsf(-2*logR, df=5) #-np.log(1 - chi2.cdf(-2*logR, df=5)) # or use the log of the survival function for better accuracy

