"""
Possibility / necessity of AMOC tipping before time T, for several experiments.

The experiments only differ by their likelihood (see the LIKELIHOODS section).
For each experiment `<exp>`, a folder `<exp>/` is created containing:

    <exp>_mle.json                 MLE results (max log-lik, best params, derived params)
    <exp>_marginal_profiles.txt    every point of every marginal possibility function
    <exp>_poss_nec.txt             T, possibility, necessity, optimal theta and the
                                   marginal possibility of each optimal parameter value
    <exp>_marg.png                 marginal possibility profiles
    <exp>_possTip.png              possibility / necessity curves
    <exp>_evol_params.png          evolution of the optimal parameters

Each stage checks its file first: a complete file is reloaded instead of
recomputed, and an incomplete possibility/necessity file is resumed.
"""

import os

# Must be set BEFORE numpy is imported to take effect (also in the worker processes).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
from contextlib import contextmanager
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize
from scipy.stats import chi2
from tqdm import tqdm

# my code
from constants import *
#from metrics import *
from likelihoods import *
from utils import *
from plot_functions import *


# =============================================================================
# Tipping-time distribution P(T_tip < T | theta)
#
# Eyring-Kramers approximation (utils.proba_tipping_threshold) instead of the
# Fokker-Planck solver. It is exposed under the old name `proba_tip_before_fp`
# with the old signature, so that the possibility / necessity functions below
# are left untouched.
# =============================================================================

def proba_tip_before_ek(theta, T, t0):
    """P(T_tip < T | theta), theta = [alpha, mu, sigma2, tau, a]."""
    if T <= t0:  # the Eyring-Kramers hazard is only accumulated from t0 on
        return 0.0
    alpha, mu, sigma2, tau, a = theta
    pars = {"alpha": alpha, "mu": mu, "sigma2": sigma2, "tau": tau, "a": a}
    return float(proba_tipping_threshold(T, pars)["cdf"](T))


proba_tip_before_fp = proba_tip_before_ek


# =============================================================================
# LIKELIHOODS  (the only thing that changes between experiments)
# =============================================================================

from likelihoods import joint
# from example import joint_flattened, joint_true   # experiments no longer run


# =============================================================================
# VALIDIFIED POSTERIOR POSSIBILITY
#
# Raw posterior possibility (baseline):
#     f(theta | w) = exp(-(joint(theta) - min joint))
# Validified possibility (Martin & Liu 2013, Martin 2026):
#     pi_w(theta) = P_theta( f(theta | W) <= f(theta | w) )
#                 = P_theta( D(W; theta) >= D(w; theta) ),
# with D(w; theta) = -2 log likelihood ratio = deviance of theta on data w.
#
# Two approximations, chosen with the default parameter `wilks` of `validified`
# (set through the constant WILKS):
#
#   wilks=True   Wilks: D ~ chi2(WILKS_DF), so pi_w(theta) = 1 - F_chi2(D(w; theta)).
#
#   wilks=False  Monte Carlo (parametric bootstrap at the MLE): N_MC datasets W_j
#                are simulated from the model at theta_hat (same length and same
#                starting value as the data), joint is re-maximised on each, and
#                D_j = D(W_j; theta_hat) is stored. Then
#                    pi_w(theta) ~ #{j : D_j >= D(w; theta)} / N_MC
#                (linearly interpolated between the sorted D_j). Beyond the
#                MC_TAIL_K-th largest D_j the empirical tail is too thin, so it is
#                continued with the chi2(WILKS_DF) tail shape, matched there, so
#                that the function keeps decreasing (Nelder-Mead needs a slope).
#                Simulating once at theta_hat instead of at every theta treats the
#                deviance as approximately pivotal: a per-theta Monte Carlo would
#                need N_MC refits for every evaluation inside every optimisation.
#
# Hook into the rest of the script: `validified(theta)` returns -log pi_w(theta)
# and the MLE file of the experiment is seeded with max_loglik_global = 0 and the
# raw MLE (pi_w = 1 exactly there). The unchanged code then computes
#     exp(-validified(theta) - 0) = pi_w(theta)
# everywhere it used the raw posterior (marginal profiles, possibility, necessity).
# =============================================================================

VALIDIFIED = "validified"

WILKS = True        # True: Wilks chi2 approximation; False: Monte Carlo

# pi_w is a possibility on the full theta (the possibility / necessity searches
# take a supremum over all 5 parameters), hence 5 degrees of freedom.
WILKS_DF = 5

# Deviance = DEVIANCE_FACTOR * (joint(theta) - min joint).
# `joint` returns -2 x log-likelihood (ll_ou = -n log v - sum m^2/v is twice the
# Gaussian log-density, same for ll_ns), so the factor is 1. Use 2.0 for a
# likelihood that returns -1 x log-likelihood.
DEVIANCE_FACTOR = 1.0

# Monte Carlo settings (only used when WILKS is False)
N_MC = 1000             # number of simulated datasets
MC_SEED = 12345         # sample j, attempt k is seeded with [MC_SEED, j, k]
MC_MAX_ATTEMPTS = 20    # redraws allowed when a simulated path diverges
MC_TAIL_K = 20          # chi2-shaped tail beyond the MC_TAIL_K-th largest D_j

RAW_MLE_PATH = os.path.join(VALIDIFIED, f"{VALIDIFIED}_raw_mle.json")
MC_PATH = os.path.join(VALIDIFIED, f"{VALIDIFIED}_mc_deviances.txt")
SETTINGS_PATH = os.path.join(VALIDIFIED, f"{VALIDIFIED}_settings.json")
MC_HEADER = "# sample\tattempts\tdeviance\n"


# ----------------------------- the validified function ------------------------

def validified(pars, wilks=WILKS):
    """-log pi_w(theta), theta = [alpha, mu, sigma2, tau, a].

    wilks=True : Wilks chi2 approximation (default).
    wilks=False: Monte Carlo (parametric bootstrap) approximation.
    """
    joint_min, mc_ref = _reference(bool(wilks))
    raw = float(joint(pars))
    if not np.isfinite(raw):
        return np.inf
    dev = max(0.0, DEVIANCE_FACTOR * (raw - joint_min))
    log_pi = chi2.logsf(dev, WILKS_DF) if wilks else _mc_log_possibility(dev, mc_ref)
    return -float(log_pi)


@lru_cache(maxsize=2)
def _reference(wilks):
    """Minimum of `joint` on the observed data and, for Monte Carlo, the
    calibration table. Read from files, so it also works in worker processes."""
    if not os.path.exists(RAW_MLE_PATH):
        raise RuntimeError(f"{RAW_MLE_PATH} is missing: call prepare_validified() first.")
    with open(RAW_MLE_PATH) as f:
        d = json.load(f)
    theta_hat = [d["best_params"][p] for p in params]
    joint_min = float(joint(theta_hat))
    if wilks:
        return joint_min, None

    done, _ = _read_mc_file()
    if len(done) < N_MC:
        raise RuntimeError(f"{MC_PATH} holds {len(done)}/{N_MC} samples: "
                           "call prepare_validified() first.")
    dev = np.sort([v for _, v in done.values() if np.isfinite(v)])
    M = len(dev)
    k_tail = min(MC_TAIL_K, M)
    xp = np.concatenate(([0.0], dev))
    fp = np.concatenate(([1.0], (M - np.arange(M)) / M))  # #{D_j >= dev[i]} / M
    s_tail = dev[M - k_tail]                               # where fp = k_tail / M
    return joint_min, (xp, fp, s_tail, np.log(k_tail / M), chi2.logsf(s_tail, WILKS_DF))


def _mc_log_possibility(dev, mc_ref):
    xp, fp, s_tail, log_pi_tail, logsf_tail = mc_ref
    if dev <= s_tail:
        return np.log(np.interp(dev, xp, fp))
    return log_pi_tail + chi2.logsf(dev, WILKS_DF) - logsf_tail


# ----------------------------- Monte Carlo samples ----------------------------

@contextmanager
def _joint_data(statio, nonstatio):
    """Temporarily evaluate `joint` on another dataset (it reads the module
    globals statio_data / nonstatio_data). Only used inside worker processes."""
    g = joint.__globals__
    saved = (g["statio_data"], g["nonstatio_data"])
    g["statio_data"], g["nonstatio_data"] = statio, nonstatio
    try:
        yield
    finally:
        g["statio_data"], g["nonstatio_data"] = saved


def _simulate_dataset(theta, statio_obs, nonstatio_obs):
    """One dataset with the same layout as (statio_data, nonstatio_data), simulated
    with S_onestep, the same lambda schedule as in `joint` and the observed first
    value as starting point. Returns None if the path diverges."""
    alpha, mu, sigma2, tau, a = theta
    sigma = np.sqrt(sigma2)
    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)
    n_s, n_ns = len(statio_obs), len(nonstatio_obs)
    shared_point = nonstatio_obs[0] == statio_obs[-1]

    statio = np.empty(n_s)
    nonstatio = np.empty(n_ns)
    statio[0] = statio_obs[0]
    lam_seq = lambda0 * (1 - delta_t * np.arange(1, n_ns) / tau)

    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, n_s):
            statio[k] = S_onestep(sigma=sigma, lambda_val=lambda0, m=m, a=a, Xt=statio[k - 1])
            if not np.isfinite(statio[k]):
                return None

        if shared_point:
            nonstatio[0] = statio[-1]
        else:
            nonstatio[0] = S_onestep(sigma=sigma, lambda_val=lambda0, m=m, a=a, Xt=statio[-1])
            if not np.isfinite(nonstatio[0]):
                return None

        for k in range(1, n_ns):
            nonstatio[k] = S_onestep(sigma=sigma, lambda_val=lam_seq[k - 1], m=m, a=a,
                                     Xt=nonstatio[k - 1])
            if not np.isfinite(nonstatio[k]):
                return None

    return statio, nonstatio


def _deviance_on_data(theta_hat, statio, nonstatio):
    """D(W; theta_hat) = joint_W(theta_hat) - min joint_W, times DEVIANCE_FACTOR."""
    def obj(th):
        v = joint(th)
        return v if np.isfinite(v) else 1e10

    with _joint_data(statio, nonstatio), np.errstate(all="ignore"):
        at_hat = obj(theta_hat)
        res = minimize(obj, x0=theta_hat, method="Nelder-Mead", bounds=b(params))

    if at_hat >= 1e10:
        return np.nan
    return DEVIANCE_FACTOR * max(0.0, at_hat - min(at_hat, float(res.fun)))


def _mc_deviance_worker(args):
    j, theta_hat = args
    g = joint.__globals__
    statio_obs = np.asarray(g["statio_data"], dtype=float)
    nonstatio_obs = np.asarray(g["nonstatio_data"], dtype=float)

    for attempt in range(MC_MAX_ATTEMPTS):
        # explicit seed per sample: forked workers would otherwise share the RNG state
        np.random.seed([MC_SEED, j, attempt])
        sim = _simulate_dataset(theta_hat, statio_obs, nonstatio_obs)
        if sim is None:
            continue
        dev = _deviance_on_data(theta_hat, *sim)
        if np.isfinite(dev):
            return j, attempt + 1, dev
    return j, MC_MAX_ATTEMPTS, np.nan


def _read_mc_file():
    done, valid = {}, []
    if os.path.exists(MC_PATH):
        with open(MC_PATH) as f:
            for line in f:
                if not line.strip() or line.startswith("#") or not line.endswith("\n"):
                    continue
                cols = line.split()
                if len(cols) != 3:
                    continue
                try:
                    j, att, dev = int(cols[0]), int(cols[1]), float(cols[2])
                except ValueError:
                    continue
                if 0 <= j < N_MC and j not in done:
                    done[j] = (att, dev)
                    valid.append(line)
    return done, valid


def get_mc_deviances(theta_hat):
    """Simulated deviances D_j, with checkpoint / resume in MC_PATH."""
    done, valid = _read_mc_file()
    with open(MC_PATH, "w") as f:
        f.write(MC_HEADER)
        f.writelines(valid)

    pending = [j for j in range(N_MC) if j not in done]
    if not pending:
        print(f"[{VALIDIFIED}] Monte Carlo deviances loaded from {MC_PATH}")
    else:
        print(f"[{VALIDIFIED}] Monte Carlo checkpoint: {N_MC - len(pending)}/{N_MC} samples already calculated.")
        max_workers = max(1, get_allocated_cpus() - 2)
        print(f"[{VALIDIFIED}] Simulating and refitting {len(pending)} datasets "
              f"on {max_workers} parallel worker processes...")

        with ProcessPoolExecutor(max_workers=max_workers) as ex, open(MC_PATH, "a") as f:
            futures = [ex.submit(_mc_deviance_worker, (j, theta_hat)) for j in pending]
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc=f"{VALIDIFIED}: Monte Carlo deviances (parallel)"):
                j, att, dev = fut.result()
                done[j] = (att, dev)
                f.write(f"{j}\t{att}\t{dev:.8e}\n")
                f.flush()

    n_failed = sum(not np.isfinite(dev) for _, dev in done.values())
    n_redrawn = sum(att > 1 for att, _ in done.values())
    print(f"[{VALIDIFIED}] Monte Carlo: {N_MC - n_failed} usable samples, "
          f"{n_redrawn} needed a redraw (diverging path), {n_failed} failed.")


# ----------------------------- preparation ------------------------------------

def _validified_settings():
    s = {"mode": "wilks" if WILKS else "monte_carlo",
         "df": WILKS_DF, "deviance_factor": DEVIANCE_FACTOR}
    if not WILKS:
        s.update(n_mc=N_MC, seed=MC_SEED, tail_k=MC_TAIL_K)
    return s


def _check_settings():
    """Refuse to resume checkpoints that were computed with other settings."""
    s = _validified_settings()
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH) as f:
            old = json.load(f)
        if old != s:
            raise RuntimeError(
                f"The folder '{VALIDIFIED}/' holds results computed with {old}, "
                f"but the current settings are {s}. Rename or move that folder "
                f"(e.g. to '{VALIDIFIED}_{old['mode']}') and run again.")
    else:
        _atomic_write(SETTINGS_PATH, json.dumps(s, indent=2))


def prepare_validified():
    """Raw MLE of `joint`, seeded MLE file of the experiment, Monte Carlo samples."""
    os.makedirs(VALIDIFIED, exist_ok=True)
    _check_settings()

    # 1) MLE of the raw likelihood
    _, best_raw, other_raw = get_mle(f"{VALIDIFIED} (raw joint)", joint, RAW_MLE_PATH)

    # 2) MLE file of the experiment: pi_w = 1 at the raw MLE, i.e. -log pi_w = 0
    mle_path = experiment_paths(VALIDIFIED)["mle"]
    if not os.path.exists(mle_path):
        d = {"max_loglik_global": 0.0, "best_params": best_raw, "other_params": other_raw}
        _atomic_write(mle_path, json.dumps(d, indent=2))

    # 3) Monte Carlo calibration
    if not WILKS:
        get_mc_deviances([best_raw[p] for p in params])

    _reference.cache_clear()


EXPERIMENTS = {
    VALIDIFIED: validified,
}


# =============================================================================


params = ["alpha", "mu", "sigma2", "tau", "a"]
N_T_POINTS = 50


# =============================================================================
# Posterior (cached).
#
# posterior(theta) = exp(-likelihood(theta) - max_loglik_global) is the expensive
# ingredient shared by the possibility and necessity searches. Rounding theta
# before the cache lookup is safe because those searches use derivative-free
# Nelder-Mead. The experiment name is part of the key so that the caches of
# different likelihoods never mix.
# =============================================================================

@lru_cache(maxsize=20000)
def _cached_posterior(exp_name, theta_key, max_loglik_global):
    likelihood = EXPERIMENTS[exp_name]
    return float(np.exp(-likelihood(theta_key) - max_loglik_global))


def _posterior(theta, max_loglik_global, exp_name, round_dp=6):
    theta_key = tuple(round(float(v), round_dp) for v in theta)
    return _cached_posterior(exp_name, theta_key, max_loglik_global)


# =============================================================================
# Possibility
# =============================================================================

def possibility_theta_5d(theta, T, max_loglik_global, exp_name):
    """theta = [alpha, mu, sigma2, tau, a]"""
    posterior = _posterior(theta, max_loglik_global, exp_name)
    proba = proba_tip_before_fp(theta, T, t0)
    return posterior * proba


def possibility_tipping_before(T, values, max_loglik_global, exp_name):
    """Supremum over theta of posterior(theta) * P(T_tip < T | theta)."""
    if T <= 0:
        return {"possibility": 0.0, "best_theta_5d": values}

    def objective(theta):
        return -possibility_theta_5d(theta, T, max_loglik_global, exp_name)

    res = minimize(objective, x0=values, method="Nelder-Mead", bounds=b(params))

    return {"possibility": -res.fun, "best_theta_5d": res.x, "optimizer": res}


# =============================================================================
# Necessity
# =============================================================================

def possibility_contrary_theta_5d(theta, T, max_loglik_global, exp_name):
    posterior = _posterior(theta, max_loglik_global, exp_name)
    proba = proba_tip_before_fp(theta, T, t0)
    survival = 1 - proba
    return posterior * survival


def necessity_tipping_before(T, values, max_loglik_global, exp_name):
    """Necessity = 1 - Possibility(contrary event)."""

    def objective(theta):
        return -possibility_contrary_theta_5d(theta, T, max_loglik_global, exp_name)

    res = minimize(objective, x0=values, method="Nelder-Mead", bounds=b(params))

    max_poss_contrary = -res.fun
    nec = 1.0 - max_poss_contrary
    return nec


# =============================================================================
# Parallel workers (module level so that worker processes can import them)
# =============================================================================

def _possibility_worker(args):
    i, T, values, max_loglik_global, exp_name = args
    result = possibility_tipping_before(T, values, max_loglik_global, exp_name)
    return i, "possibility", result


def _necessity_worker(args):
    i, T, values, max_loglik_global, exp_name = args
    nec = necessity_tipping_before(T, values, max_loglik_global, exp_name)
    return i, "necessity", nec

def _profile_point_worker(args):
    """One point of a marginal possibility function (same computation as `marg`):
    fix `target_param` = val and maximise over the 4 other parameters."""
    exp_name, target_param, i, val, best_params, max_loglik_global = args
    likelihood = EXPERIMENTS[exp_name]

    target_idx = params.index(target_param)
    other_params = [p for p in params if p != target_param]
    other_bounds = [bounds[p] for p in other_params]
    other_inits = [best_params[p] for p in other_params]

    def obj(pars_free):
        full_pars = list(pars_free)
        full_pars.insert(target_idx, val)  # Re-insert fixed value at original index
        return likelihood(full_pars)

    res = minimize(obj, other_inits, method="Nelder-Mead", bounds=other_bounds)
    return target_param, i, float(np.exp(-res.fun - max_loglik_global))

# Detect cgroup quota (30 CPUs on Onyxia), fallback to affinity or CPU count
def get_allocated_cpus():
    # cgroup v2 check
    if os.path.exists("/sys/fs/cgroup/cpu.max"):
        try:
            with open("/sys/fs/cgroup/cpu.max", "r") as f:
                val = f.read().split()
                if val[0] != "max":
                    return int(int(val[0]) / int(val[1]))
        except Exception:
            pass
    # cgroup v1 check
    if os.path.exists("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f_q, \
                 open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f_p:
                quota = int(f_q.read().strip())
                period = int(f_p.read().strip())
                if quota > 0:
                    return int(quota / period)
        except Exception:
            pass
    # Fallback
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)


# =============================================================================
# File helpers
# =============================================================================

def experiment_paths(exp_name):
    os.makedirs(exp_name, exist_ok=True)
    p = lambda suffix: os.path.join(exp_name, f"{exp_name}_{suffix}")
    return {
        "mle": p("mle.json"),
        "profiles": p("marginal_profiles.txt"),
        "poss_nec": p("poss_nec.txt"),
        "fig_marg": p("marg.png"),
        "fig_poss": p("possTip.png"),
        "fig_evol": p("evol_params.png"),
    }


def _atomic_write(path, text):
    """Write to a temporary file then rename: the file is either complete or absent."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def marginal_at(profiles, grids, p_name, value):
    return np.interp(value, grids[p_name], profiles[p_name])


# -----------------------------------------------------------------------------
# 1) MLE
# -----------------------------------------------------------------------------

def get_mle(exp_name, likelihood, path):
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        print(f"[{exp_name}] MLE loaded from {path}")
        return d["max_loglik_global"], d["best_params"], d["other_params"]

    print(f"[{exp_name}] Running MLE...")
    max_loglik_global, best_params, other_params = MLE(likelihood, params)
    d = {
        "max_loglik_global": float(max_loglik_global),
        "best_params": {k: float(v) for k, v in best_params.items()},
        "other_params": {k: float(v) for k, v in other_params.items()},
    }
    _atomic_write(path, json.dumps(d, indent=2))
    return d["max_loglik_global"], d["best_params"], d["other_params"]


# -----------------------------------------------------------------------------
# 2) Marginal possibility profiles
# -----------------------------------------------------------------------------

PROFILES_HEADER = "# param\tvalue\tmarginal_possibility\n"


def profile_grids(best_params):
    """Same grids as in `marg`: intervals[p] plus the MLE value."""
    return {p: np.unique(np.append(intervals[p], best_params[p])) for p in params}


def load_profiles(path, grids, profiles, done):
    """Fill `profiles` / `done` from the checkpoint file, then rewrite the file
    with its valid lines only (drops a line truncated by a crash and points
    that are not on the current grids)."""
    valid = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if not line.strip() or line.startswith("#") or not line.endswith("\n"):
                    continue
                cols = line.split()
                if len(cols) != 3 or cols[0] not in grids:
                    continue
                try:
                    x, y = float(cols[1]), float(cols[2])
                except ValueError:
                    continue
                g = grids[cols[0]]
                i = int(np.argmin(np.abs(g - x)))
                if not np.isclose(g[i], x, rtol=1e-7, atol=1e-12):
                    continue
                profiles[cols[0]][i] = y
                done[cols[0]][i] = True
                valid.append(line)

    with open(path, "w") as f:
        f.write(PROFILES_HEADER)
        f.writelines(valid)


def get_profiles(exp_name, max_loglik_global, best_params, path):
    grids = profile_grids(best_params)
    profiles = {p: np.zeros(len(grids[p])) for p in params}
    done = {p: np.zeros(len(grids[p]), dtype=bool) for p in params}

    load_profiles(path, grids, profiles, done)

    pending = [(p, i) for p in params for i in np.flatnonzero(~done[p])]
    n_total = sum(len(grids[p]) for p in params)

    if not pending:
        print(f"[{exp_name}] Marginal profiles loaded from {path}")
        return profiles, grids

    print(f"[{exp_name}] Profiles checkpoint: {n_total - len(pending)}/{n_total} points already calculated.")

    allocated_cpus = get_allocated_cpus()
    max_workers = max(1, allocated_cpus - 2)
    print(f"[{exp_name}] Computing {len(pending)} profile points "
          f"on {max_workers} parallel worker processes...")

    with ProcessPoolExecutor(max_workers=max_workers) as ex, open(path, "a") as f:
        futures = [
            ex.submit(_profile_point_worker,
                      (exp_name, p, i, grids[p][i], best_params, max_loglik_global))
            for p, i in pending
        ]
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=f"{exp_name}: marginal profiles (parallel)"):
            p, i, value = fut.result()
            profiles[p][i] = value
            f.write(f"{p}\t{grids[p][i]:.8e}\t{value:.8e}\n")
            f.flush()

    # Final, ordered version of the file
    lines = [PROFILES_HEADER.rstrip("\n")]
    for p in params:
        for x, y in zip(grids[p], profiles[p]):
            lines.append(f"{p}\t{float(x):.8e}\t{float(y):.8e}")
    _atomic_write(path, "\n".join(lines) + "\n")
    return profiles, grids




# -----------------------------------------------------------------------------
# 3) Possibility / necessity (with checkpoint / resume)
# -----------------------------------------------------------------------------

N_COLS = 3 + 2 * len(params)  # T, poss, nec, theta (5), marginals (5)
POSS_NEC_HEADER = "# T\tpossibility\tnecessity\t" + "\t".join(params) + "\t" \
                  + "\t".join(f"marg_{p}" for p in params) + "\n"


def _format_row(T, poss, nec, theta, profiles, grids):
    margs = [marginal_at(profiles, grids, p, theta[k]) for k, p in enumerate(params)]
    return "\t".join(f"{float(v):.8e}" for v in [T, poss, nec, *theta, *margs]) + "\n"


def load_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt):
    """Fill the arrays from the checkpoint file and return the index to resume from."""
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
        return 0

    rows, corrupted = [], False
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) != N_COLS:   # e.g. a line truncated by a crash
                corrupted = True
                break
            rows.append(line)

    file_T = np.array([float(r.split()[0]) for r in rows])
    if len(rows) > len(T_values) or not np.allclose(file_T, T_values[:len(rows)], rtol=1e-6):
        backup = path + ".old"
        os.replace(path, backup)
        print(f"[{exp_name}] T grid of {path} does not match the current one: "
              f"moved to {backup}, starting from scratch.")
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
        return 0

    if corrupted:  # keep only the valid lines
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
            f.writelines(rows)

    for idx, r in enumerate(rows):
        cols = [float(c) for c in r.split()]
        poss_values[idx] = cols[1]
        nec_values[idx] = cols[2]
        for k, p in enumerate(params):
            opt[p][idx] = cols[3 + k]

    print(f"[{exp_name}] Checkpoint: {len(rows)}/{len(T_values)} points already calculated.")
    return len(rows)


def compute_poss_nec(exp_name, path, T_values, values, max_loglik_global, profiles, grids):
    N_pts = len(T_values)
    poss_values = np.zeros_like(T_values)
    nec_values = np.zeros_like(T_values)
    opt = {p: np.zeros_like(T_values) for p in params}

    start_idx = load_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt)

    # ------------------------------------------------------------------------
    # All (T, branch) pairs are submitted as independent tasks; finished
    # results are buffered until BOTH branches of the next not-yet-written
    # index are ready, so the file is appended to in strict T order (needed
    # by the checkpoint/resume logic).
    # ------------------------------------------------------------------------

    pending = list(range(start_idx, N_pts))

    if pending:
        allocated_cpus = get_allocated_cpus()
        # Leave 1-2 cores for system, OS overhead, and the main dispatch process
        max_workers = max(1, allocated_cpus - 2)

        print(f"Detected {allocated_cpus} allocated cgroup CPUs.")
        print(f"[{exp_name}] Computing {len(pending)} T points x 2 (possibility, necessity) "
              f"on {max_workers} parallel worker processes...")

        results_poss, results_nec = {}, {}
        next_to_write = start_idx

        def _flush_ready(next_to_write):
            while next_to_write in results_poss and next_to_write in results_nec:
                i = next_to_write
                result = results_poss.pop(i)
                nec = results_nec.pop(i)

                poss_values[i] = result["possibility"]
                for k, p in enumerate(params):
                    opt[p][i] = result["best_theta_5d"][k]
                nec_values[i] = nec

                with open(path, "a") as f:
                    f.write(_format_row(T_values[i], poss_values[i], nec_values[i],
                                        [opt[p][i] for p in params], profiles, grids))
                    f.flush()
                next_to_write += 1
            return next_to_write

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = []
            for i in pending:
                T = T_values[i]
                futures.append(ex.submit(_possibility_worker, (i, T, values, max_loglik_global, exp_name)))
                futures.append(ex.submit(_necessity_worker, (i, T, values, max_loglik_global, exp_name)))

            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc=f"{exp_name}: possibility & necessity (parallel)"):
                i, kind, payload = fut.result()
                (results_poss if kind == "possibility" else results_nec)[i] = payload
                next_to_write = _flush_ready(next_to_write)
    else:
        print(f"[{exp_name}] Possibility / necessity already complete.")

    return poss_values, nec_values, opt


# =============================================================================
# Plots
# =============================================================================

def plot_poss_nec(exp_name, T_values, poss_values, nec_values, t_c, path):
    plt.figure(figsize=(8, 5))
    plt.plot(T_values, poss_values, lw=2, color="blue", label=r"Credibility $\bar{P}(T_{tip} < t)$")
    plt.plot(T_values, nec_values, lw=2, color="orange", label=r"Necessity $N(T_{tip} < t)$")
    plt.axvline(x=t_c, color="red", linestyle="--", alpha=0.7, label=f"$t_c$ from MLE (~ {t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title(f"{exp_name}: OMP of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(path)
    plt.close()


def plot_evol_params(exp_name, T_values, opt, profiles, grids, t_c, path):
    cmap_byr = LinearSegmentedColormap.from_list("BlueYellowRed", ["blue", "yellow", "red"])
    labels = {"alpha": r"$\alpha$", "mu": r"$\mu$", "sigma2": r"$\sigma^2$", "tau": r"$\tau$", "a": r"$a$"}

    fig, axes = plt.subplots(nrows=len(params), ncols=1, figsize=(7, 7), sharex=True, layout="constrained")

    for ax, p_name in zip(axes, params):
        y_data = opt[p_name]
        marginal_values = marginal_at(profiles, grids, p_name, y_data)

        points = np.array([T_values, y_data]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        segment_colors = (marginal_values[:-1] + marginal_values[1:]) / 2

        lc = LineCollection(segments, cmap=cmap_byr, norm=plt.Normalize(0, 1))
        lc.set_array(segment_colors)
        lc.set_linewidth(2)

        line = ax.add_collection(lc)
        ax.autoscale()

        ax.axvline(x=t_c, color="red", linestyle="--", alpha=0.7)
        ax.set_ylabel(labels[p_name])
        ax.set_title(f"Evolution of {labels[p_name]}")
        ax.grid(alpha=0.3)

    fig.suptitle(exp_name)
    cbar = fig.colorbar(line, ax=axes, orientation="vertical")
    cbar.set_label("Marginal Possibility")

    plt.savefig(path)
    plt.close()


# =============================================================================
# One experiment
# =============================================================================

def run_experiment(exp_name):
    likelihood = EXPERIMENTS[exp_name]
    paths = experiment_paths(exp_name)

    # 1) MLE
    max_loglik_global, best_params, other_params = get_mle(exp_name, likelihood, paths["mle"])

    # 2) Marginal possibility profiles
    profiles, grids = get_profiles(exp_name, max_loglik_global, best_params, paths["profiles"])
    plot_profiles(profiles, best_params, paths["fig_marg"], grids=grids)
    print("Marginals computed")

    all_params = {**best_params, **other_params}
    t_c = all_params["t_c"]
    print(f"[{exp_name}] t_c value = {t_c}")
    values = [all_params[p] for p in params]

    # 3) Possibility / necessity
    time_for_predict = np.arange(2000, t_c + 20, 1 / 12)
    T_values = np.linspace(time_for_predict[0], time_for_predict[-1], num=N_T_POINTS)

    poss_values, nec_values, opt = compute_poss_nec(
        exp_name, paths["poss_nec"], T_values, values, max_loglik_global, profiles, grids
    )

    # 4) Plots
    plot_poss_nec(exp_name, T_values, poss_values, nec_values, t_c, paths["fig_poss"])
    plot_evol_params(exp_name, T_values, opt, profiles, grids, t_c, paths["fig_evol"])


if __name__ == "__main__":
    # Everything with side effects stays behind this guard: worker processes
    # re-import this file and must only pick up the definitions above.
    prepare_validified()
    for exp_name in EXPERIMENTS:
        run_experiment(exp_name)