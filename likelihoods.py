import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2

from constants import *
from utils import *


# TODO: bien revérifier les maths derrière les likelihoods
# TODO: est-ce que je devrai pas changer les paramètres 
# pour se fixer aux paramètres réellement estimés ?
# params=(mu_0, rho, gamma^2, A, tau_r) ???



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
    
    # ---------------------------------------------------------
    # PHASE 1 : Stationnaire (Ornstein-Uhlenbeck) pour t < t0
    # ---------------------------------------------------------
    Xupp_s, Xlow_s = statio_data[1:], statio_data[:-1]
    n_s = len(statio_data)
    
    gamma2 = sigma2 / (2 * alpha)
    rho = np.exp(-alpha * delta_t)
    
    m_part_s = Xupp_s - Xlow_s * rho - mu * (1 - rho)
    v_part_s = gamma2 * (1 - rho**2)
    
    # Log-vraisemblance OU (à une constante près)
    ll_ou = - n_s * np.log(v_part_s) - np.sum(m_part_s**2 / v_part_s)
    
    # ---------------------------------------------------------
    # PHASE 2 : Non-Stationnaire (Strang Splitting) pour t >= t0
    # ---------------------------------------------------------
    # Relations déterministes exactes du modèle
    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)
    
    Xupp_ns, Xlow_ns = nonstatio_data[1:], nonstatio_data[:-1]
    n_ns = len(nonstatio_data)
    time_seq = delta_t * np.arange(1, n_ns)
    
    # Évolution de lambda(t)
    lam_seq = lambda0 * (1 - time_seq / tau)
    
    """# Sécurité numérique : si les paramètres proposés par l'optimiseur
    # font basculer lambda en positif avant la fin des données, on rejette.
    if np.any(-a * lam_seq <= 0) or np.any(-lam_seq / a <= 0):
        return 1e10"""
        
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
    pen_term = 0 #0.004 * n_ns * (1/a - 1) if a < 1 else 0
    
    ll_ns = - np.sum(np.log(var_part_ns)) - np.sum(m_part_ns**2 / var_part_ns) + \
             2 * np.sum(np.log(det_Dfh)) - pen_term
             
    joint_ll = ll_ou + ll_ns
    return -joint_ll  



####

import os
import json
from contextlib import contextmanager
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed


# =============================================================================
# 3. VALIDIFIED POSTERIOR POSSIBILITY  (experiments "valid_chi" and "valid_MC")
#
# Raw posterior possibility (baseline):
#     f(theta | w) = exp(-(joint(theta) - min joint))
# Validified possibility (Martin & Liu 2013, Martin 2026):
#     pi_w(theta) = P_theta( f(theta | W) <= f(theta | w) )
#                 = P_theta( D(W; theta) >= D(w; theta) ),
# with D(w; theta) = -2 log likelihood ratio = deviance of theta on data w.
#
# Two approximations, one experiment each:
#
#   valid_chi   Wilks: D ~ chi2(WILKS_DF), so pi_w(theta) = 1 - F_chi2(D(w; theta)).
#
#   valid_MC    Monte Carlo at EACH theta: every evaluation of pi_w(theta)
#               simulates N_MC new datasets W_j from the model at theta (X_traj,
#               same length and starting value as the data), re-maximises joint
#               on each, computes D_j = D(W_j; theta), then discards the data:
#                   pi_w(theta) ~ (1/N_MC) sum_j 1{ D_j >= D(w; theta) }
#               i.e. 1{ R(W_j, theta) <= R(w, theta) } with R the relative likelihood.
#               Cost: N_MC simulations + N_MC refits per evaluation of theta.
#
# Hook into poss_nec_freeze: `valid_chi(theta)` / `valid_MC(theta)` return
# -log pi_w(theta), and prepare_validified() seeds the MLE file of the experiment
# with max_loglik_global = 0 and the raw MLE (pi_w = 1 exactly there). The
# unchanged code then computes
#     exp(-valid_xxx(theta) - 0) = pi_w(theta)
# everywhere it used the raw posterior (marginal profiles, possibility, necessity).
#
# Each experiment folder <exp>/ also holds:
#     <exp>_raw_mle.json        MLE of the raw likelihood `joint`
#     <exp>_settings.json       settings the results were computed with
# =============================================================================

VALID_CHI = "valid_chi"
VALID_MC = "valid_MC"
VALIDIFIED_EXPERIMENTS = {VALID_CHI: True, VALID_MC: False}  # name -> uses Wilks

# Order of theta, as unpacked in `joint`
_THETA = ["alpha", "mu", "sigma2", "tau", "a"]

# pi_w is a possibility on the full theta (the possibility / necessity searches
# take a supremum over all 5 parameters), hence 5 degrees of freedom.
WILKS_DF = 5

# Deviance = DEVIANCE_FACTOR * (joint(theta) - min joint).
# `joint` returns -2 x log-likelihood (ll_ou = -n log v - sum m^2/v is twice the
# Gaussian log-density, same for ll_ns), so the factor is 1. Use 2.0 for a
# likelihood that returns -1 x log-likelihood.
DEVIANCE_FACTOR = 1.0

# Monte Carlo settings (valid_MC only)
N_MC = m_sim            # datasets simulated at each theta (set in constants.py)
MC_MAX_ATTEMPTS = 20    # redraws allowed when a simulated path diverges


def _valid_paths(exp_name):
    p = lambda suffix: os.path.join(exp_name, f"{exp_name}_{suffix}")
    return {"raw_mle": p("raw_mle.json"), "settings": p("settings.json")}


def _write_atomic(path, text):
    """Write to a temporary file then rename: the file is either complete or absent."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# ----------------------------- the validified functions -----------------------

def valid_chi(pars):
    """-log pi_w(theta), Wilks chi2 approximation. theta = [alpha, mu, sigma2, tau, a]."""
    return validified(pars, VALID_CHI)


def valid_MC(pars):
    """-log pi_w(theta), Monte Carlo at theta. theta = [alpha, mu, sigma2, tau, a]."""
    return validified(pars, VALID_MC)


def validified(pars, exp_name):
    """-log pi_w(theta) for the experiment `exp_name` (valid_chi or valid_MC)."""
    joint_min = _reference(exp_name)
    raw = float(joint(pars))
    if not np.isfinite(raw):
        return np.inf
    dev = max(0.0, DEVIANCE_FACTOR * (raw - joint_min))
    if VALIDIFIED_EXPERIMENTS[exp_name]:
        log_pi = chi2.logsf(dev, WILKS_DF)
    else:
        dev_sim = _mc_deviances_at(pars)
        if len(dev_sim) == 0:  # every simulated path diverged at this theta
            return np.inf
        with np.errstate(divide="ignore"):  # no D_j >= D(w; theta): pi = 0
            log_pi = np.log(np.mean(dev_sim >= dev))
    return -float(log_pi)


@lru_cache(maxsize=4)
def _reference(exp_name):
    """Minimum of `joint` on the observed data, read from the raw MLE file
    (so it also works in worker processes)."""
    path = _valid_paths(exp_name)["raw_mle"]
    if not os.path.exists(path):
        raise RuntimeError(f"{path} is missing: call prepare_validified() first.")
    with open(path) as f:
        d = json.load(f)
    theta_hat = [d["best_params"][p] for p in _THETA]
    return float(joint(theta_hat))


# ----------------------------- Monte Carlo at one theta -----------------------

def _mc_deviances_at(theta):
    """D_j = D(W_j; theta) for N_MC new datasets W_j simulated at theta.
    Each dataset is simulated, refitted and dropped: nothing is kept."""
    theta = [float(v) for v in theta]
    g = joint.__globals__
    statio_obs = np.asarray(g["statio_data"], dtype=float)
    nonstatio_obs = np.asarray(g["nonstatio_data"], dtype=float)

    devs = []
    for _ in range(N_MC):
        for _attempt in range(MC_MAX_ATTEMPTS):  # redraw if the path diverges
            sim = _simulate_dataset(theta, statio_obs, nonstatio_obs)
            if sim is None:
                continue
            dev = _deviance_on_data(theta, *sim)
            if np.isfinite(dev):
                devs.append(dev)
                break
    return np.array(devs)


@contextmanager
def _joint_data(statio, nonstatio):
    """Temporarily evaluate `joint` on another dataset (it reads the module
    globals statio_data / nonstatio_data)."""
    g = joint.__globals__
    saved = (g["statio_data"], g["nonstatio_data"])
    g["statio_data"], g["nonstatio_data"] = statio, nonstatio
    try:
        yield
    finally:
        g["statio_data"], g["nonstatio_data"] = saved


def _simulate_dataset(theta, statio_obs, nonstatio_obs):
    """One dataset with the same layout as (statio_data, nonstatio_data), simulated
    with X_traj (utils) at theta, starting from the observed first value.
    nonstatio_data[0] is placed at t0, where lambda starts to decrease (as in `joint`).
    Returns None if the path crosses `border` (or diverges) inside the data window."""
    alpha, mu, sigma2, tau, a = theta
    n_s, n_ns = len(statio_obs), len(nonstatio_obs)
    shared_point = nonstatio_obs[0] == statio_obs[-1]

    n_before = n_s - 1 if shared_point else n_s   # steps from statio_data[0] to t0
    n_total = n_before + n_ns                      # points of the simulated path
    t_start = t0 - n_before * delta_t
    pars = {"sigma2": sigma2, "tau": tau, "a": a,
            "lambda0": -(alpha**2) / (4 * a), "m": mu - alpha / (2 * a), "t_c": t0 + tau}

    # t_end half a step before the last point: exactly n_total - 1 steps,
    # whatever the rounding of t += delta_t inside X_traj
    with np.errstate(over="ignore", invalid="ignore"):
        out = X_traj(pars, x0=statio_obs[0], border=border, t_start=t_start,
                     t_end=t_start + (n_total - 1.5) * delta_t, delta_t=delta_t)

    X = out["X"]
    if out["tipped"] or len(X) != n_total or not np.all(np.isfinite(X)):
        return None
    return X[:n_s], X[n_before:]


def _deviance_on_data(theta, statio, nonstatio):
    """D(W; theta) = joint_W(theta) - min joint_W, times DEVIANCE_FACTOR."""
    def obj(th):
        v = joint(th)
        return v if np.isfinite(v) else 1e10

    with _joint_data(statio, nonstatio), np.errstate(all="ignore"):
        at_hat = obj(theta)
        res = minimize(obj, x0=theta, method="Nelder-Mead", bounds=b(_THETA))

    if at_hat >= 1e10:
        return np.nan
    return DEVIANCE_FACTOR * max(0.0, at_hat - min(at_hat, float(res.fun)))


# ----------------------------- preparation ------------------------------------

def _validified_settings(exp_name):
    wilks = VALIDIFIED_EXPERIMENTS[exp_name]
    s = {"mode": "wilks" if wilks else "monte_carlo_per_theta",
         "df": WILKS_DF, "deviance_factor": DEVIANCE_FACTOR}
    if not wilks:
        s.update(n_mc=N_MC, max_attempts=MC_MAX_ATTEMPTS)
    return s


def _check_settings(exp_name):
    """Refuse to resume checkpoints that were computed with other settings."""
    path = _valid_paths(exp_name)["settings"]
    s = _validified_settings(exp_name)
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != s:
            raise RuntimeError(
                f"The folder '{exp_name}/' holds results computed with {old}, "
                f"but the current settings are {s}. Rename or move that folder "
                f"and run again.")
    else:
        _write_atomic(path, json.dumps(s, indent=2))


def _raw_mle(exp_name, init_params):
    """MLE of the raw likelihood `joint` (computed once, then read from file)."""
    path = _valid_paths(exp_name)["raw_mle"]
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        print(f"[{exp_name}] raw MLE loaded from {path}")
    else:
        print(f"[{exp_name}] Running MLE of the raw joint likelihood...")
        max_loglik, best_params, other_params = MLE(joint, _THETA, init_params)
        d = {"max_loglik_global": float(max_loglik),
             "best_params": {k: float(v) for k, v in best_params.items()},
             "other_params": {k: float(v) for k, v in other_params.items()}}
        _write_atomic(path, json.dumps(d, indent=2))
    return d["best_params"], d["other_params"]


def prepare_validified(exp_name, mle_path, init_params):
    """Raw MLE of `joint` and seeded MLE file of the experiment (mle_path).
    Call it before get_mle() of the experiment."""
    os.makedirs(exp_name, exist_ok=True)
    _check_settings(exp_name)

    # 1) MLE of the raw likelihood
    best_raw, other_raw = _raw_mle(exp_name, init_params)

    # 2) MLE file of the experiment: pi_w = 1 at the raw MLE, i.e. -log pi_w = 0
    if not os.path.exists(mle_path):
        d = {"max_loglik_global": 0.0, "best_params": best_raw, "other_params": other_raw}
        _write_atomic(mle_path, json.dumps(d, indent=2))

    _reference.cache_clear()