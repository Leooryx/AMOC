"""
run_validif_mc.py -- validified posterior possibility by Monte Carlo (approximated, faster).

Same possibility theory as run_experiments.py / likelihoods.py, unchanged:

    D(w; theta)  = DEVIANCE_FACTOR * (joint_w(theta) - min joint_w)        (deviance)
    pi_w(theta)  = P_theta( D(W; theta) >= D(w; theta) )                    (validification)
    Poss(T_tip < T) = sup_theta  pi_w(theta) * P(T_tip < T | theta)
    Nec (T_tip < T) = 1 - sup_theta  pi_w(theta) * P(T_tip >= T | theta)
    marginal possibility of p = sup over the 4 other parameters of pi_w(theta)

pi_w(theta) is estimated at each theta by simulating m_sim_bis datasets W_j from
the model at theta, refitting `joint` on each, and counting D_j >= D(w; theta).

Approximations compared with run_experiments.py + valid_MC (and nothing else):
    1. m_sim_bis = 100 simulated datasets per theta (instead of m_sim).
    2. The m_sim_bis paths are simulated together (vectorised Euler, same scheme
       as X_traj / S_onestep).
    3. Common random numbers: dataset j uses the same Gaussian increments for
       every theta (fixed by MC_SEED). pi_hat(theta) is then a deterministic
       function of theta, so Nelder-Mead can converge and the cache is valid.

Outputs in the folder valid_MC_bis/ (same files and formats as run_experiments.py):
    valid_MC_bis_raw_mle.json          MLE of the raw likelihood `joint`
    valid_MC_bis_settings.json         settings the results were computed with
    valid_MC_bis_mle.json              seeded MLE file (pi_w = 1 at the raw MLE)
    valid_MC_bis_marginal_profiles.txt
    valid_MC_bis_poss_nec.txt
    valid_MC_bis_marg.png, valid_MC_bis_possTip.png, valid_MC_bis_evol_params.png
    valid_MC_bis_timing.log            one line per evaluation of pi_w (progress check)

Every stage checkpoints to its file and resumes after an interruption.
"""

import os

# Must be set BEFORE numpy is imported to take effect (also in the worker processes).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from contextlib import contextmanager
from functools import lru_cache
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize
from tqdm import tqdm

# your code, imported exactly as in run_experiments.py
from constants import *
from likelihoods import *      # joint, DEVIANCE_FACTOR, MC_MAX_ATTEMPTS
from utils import *            # MLE, b
from plot_functions import *   # plot_profiles
from fp_tipping import *       # proba_tip_before_fp, log_survival_fp


# =============================================================================
# SETTINGS
# =============================================================================

EXP_NAME = "valid_MC_bis"

m_sim_bis = 100          # simulated datasets per theta
MC_SEED = 12345          # common random numbers (same increments for every theta)
# MC_MAX_ATTEMPTS        # redraws per dataset if a path tips / diverges (from likelihoods.py)
# DEVIANCE_FACTOR        # from likelihoods.py

# Nelder-Mead options of the refit of `joint` on each simulated dataset.
# {} = scipy defaults (as in likelihoods.py); you said you use 1e-3.
REFIT_OPTIONS = {"xatol": 1e-3, "fatol": 1e-3}

# Nelder-Mead options of the sup over theta (possibility, necessity, profiles).
# {} = scipy defaults, as in run_experiments.py.
OUTER_OPTIONS = {}

PROFILE_THRESHOLD = 0.01   # as in run_experiments.py
FREEZE_THRESHOLD = 0.99    # as in run_experiments.py
LOG_TIMING = True          # one line per pi_w evaluation in <exp>_timing.log

params = ["alpha", "mu", "sigma2", "tau", "a"]   # order of theta, as unpacked in `joint`


def experiment_paths(exp_name=EXP_NAME):
    os.makedirs(exp_name, exist_ok=True)
    p = lambda suffix: os.path.join(exp_name, f"{exp_name}_{suffix}")
    return {
        "raw_mle": p("raw_mle.json"),
        "settings": p("settings.json"),
        "mle": p("mle.json"),
        "profiles": p("marginal_profiles.txt"),
        "poss_nec": p("poss_nec.txt"),
        "fig_marg": p("marg.png"),
        "fig_poss": p("possTip.png"),
        "fig_evol": p("evol_params.png"),
        "timing": p("timing.log"),
    }


def _atomic_write(path, text):
    """Write to a temporary file then rename: the file is either complete or absent."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# =============================================================================
# 1. VECTORISED SIMULATION WITH COMMON RANDOM NUMBERS
#
# Same Euler scheme as X_traj / S_onestep:
#   X_{k+1} = X_k - a (X_k - m)^2 dt - lambda(t_k) dt + sigma sqrt(dt) Z_k
#   lambda(t) = lambda0 if t < t0, else lambda0 (1 - (t - t0)/tau)
# A path is rejected, as in _simulate_dataset, if it crosses `border` or stops
# being finite inside the data window; that dataset is then redrawn (next attempt).
# =============================================================================

@lru_cache(maxsize=32)
def _noise(attempt, n_mc, n_steps):
    """Increments Z (n_mc, n_steps) of one attempt. Depends only on MC_SEED and
    `attempt`: identical for every theta and in every worker process."""
    Z = np.random.default_rng([MC_SEED, attempt]).standard_normal((n_mc, n_steps))
    Z.setflags(write=False)
    return Z


def _euler_paths(theta, x0, t_start, n_points, Z):
    """One path per row of Z (n_points - 1 columns). Returns X (n_paths, n_points)
    and `ok` (path never crossed `border` and stayed finite)."""
    alpha, mu, sigma2, tau, a = theta
    m = mu - alpha / (2 * a)
    lambda0 = -(alpha ** 2) / (4 * a)
    sig_sqdt = np.sqrt(sigma2 * delta_t)

    t = t_start + delta_t * np.arange(n_points - 1)          # time before each step
    lam = np.where(t < t0, lambda0, lambda0 * (1.0 - (t - t0) / tau))

    n_paths = Z.shape[0]
    X = np.empty((n_paths, n_points))
    X[:, 0] = x0
    ok = np.ones(n_paths, dtype=bool)
    x = X[:, 0].copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(n_points - 1):
            x = x - a * (x - m) ** 2 * delta_t - lam[k] * delta_t + sig_sqdt * Z[:, k]
            ok &= np.isfinite(x) & (x > border)
            x = np.where(ok, x, border + 1.0)                 # freeze rejected paths
            X[:, k + 1] = x
    return X, ok


def _observed():
    g = joint.__globals__
    return (np.asarray(g["statio_data"], dtype=float),
            np.asarray(g["nonstatio_data"], dtype=float))


def _layout(statio_obs, nonstatio_obs):
    """Same layout as _simulate_dataset: start at statio_data[0], t0 at nonstatio_data[0]."""
    n_s, n_ns = len(statio_obs), len(nonstatio_obs)
    shared_point = nonstatio_obs[0] == statio_obs[-1]
    n_before = n_s - 1 if shared_point else n_s
    n_total = n_before + n_ns
    t_start = t0 - n_before * delta_t
    return n_s, n_before, n_total, t_start


# =============================================================================
# 2. VALIDIFIED POSSIBILITY pi_w(theta)
# =============================================================================

@contextmanager
def _joint_data(statio, nonstatio):
    """Temporarily evaluate `joint` on another dataset (it reads the globals
    statio_data / nonstatio_data of likelihoods.py)."""
    g = joint.__globals__
    saved = (g["statio_data"], g["nonstatio_data"])
    g["statio_data"], g["nonstatio_data"] = statio, nonstatio
    try:
        yield
    finally:
        g["statio_data"], g["nonstatio_data"] = saved


def _deviance_on_data(theta, statio, nonstatio):
    """D(W; theta) = DEVIANCE_FACTOR * (joint_W(theta) - min joint_W)."""
    def obj(th):
        v = joint(th)
        return v if np.isfinite(v) else 1e10

    with _joint_data(statio, nonstatio), np.errstate(all="ignore"):
        at_hat = obj(theta)
        if at_hat >= 1e10:          # checked before the refit (no wasted refit)
            return np.nan
        res = minimize(obj, x0=theta, method="Nelder-Mead", bounds=b(params),
                       options=REFIT_OPTIONS)
    return DEVIANCE_FACTOR * max(0.0, at_hat - min(at_hat, float(res.fun)))


def _mc_deviances_at(theta):
    """D_j = D(W_j; theta), j = 1..m_sim_bis. Dataset j is redrawn (attempt + 1)
    if its path is rejected or its deviance is not finite, as in likelihoods.py."""
    theta = [float(v) for v in theta]
    statio_obs, nonstatio_obs = _observed()
    n_s, n_before, n_total, t_start = _layout(statio_obs, nonstatio_obs)

    devs = np.full(m_sim_bis, np.nan)
    todo = np.arange(m_sim_bis)
    for attempt in range(MC_MAX_ATTEMPTS):
        if todo.size == 0:
            break
        Z = _noise(attempt, m_sim_bis, n_total - 1)[todo]
        X, ok = _euler_paths(theta, float(statio_obs[0]), t_start, n_total, Z)
        for r in np.flatnonzero(ok):
            devs[todo[r]] = _deviance_on_data(theta, X[r, :n_s], X[r, n_before:])
        todo = todo[~np.isfinite(devs[todo])]
    return devs[np.isfinite(devs)]


@lru_cache(maxsize=1)
def _reference():
    """min joint on the observed data = joint at the raw MLE (from file, so that
    it also works in worker processes)."""
    with open(experiment_paths()["raw_mle"]) as f:
        d = json.load(f)
    return float(joint([d["best_params"][p] for p in params]))


def validified_bis(pars):
    """-log pi_w(theta), Monte Carlo with m_sim_bis common-random-number datasets."""
    t_begin = time.perf_counter()
    raw = float(joint(pars))
    if not np.isfinite(raw):
        return np.inf
    dev = max(0.0, DEVIANCE_FACTOR * (raw - _reference()))
    dev_sim = _mc_deviances_at(pars)
    if len(dev_sim) == 0:            # every simulated path diverged at this theta
        out = np.inf
    else:
        with np.errstate(divide="ignore"):   # no D_j >= D(w; theta): pi = 0
            out = -float(np.log(np.mean(dev_sim >= dev)))
    if LOG_TIMING:
        with open(experiment_paths()["timing"], "a") as f:
            f.write(f"{os.getpid()}\t{time.perf_counter() - t_begin:.2f}s\t"
                    f"n_datasets={len(dev_sim)}\tD_obs={dev:.4f}\tpi={np.exp(-out):.4f}\n")
    return out


# Cached (theta rounded to 6 decimals, as _cached_posterior in run_experiments.py).
# Valid because pi_hat is deterministic with common random numbers.
@lru_cache(maxsize=20000)
def _neglog_pi_cached(theta_key):
    return validified_bis(list(theta_key))


def neglog_pi(theta, round_dp=6):
    return _neglog_pi_cached(tuple(round(float(v), round_dp) for v in theta))


# =============================================================================
# 3. SETTINGS FILE, RAW MLE, SEEDED MLE FILE
# =============================================================================

def _settings():
    return {"mode": "monte_carlo_per_theta_crn_vectorised", "m_sim_bis": m_sim_bis,
            "mc_seed": MC_SEED, "max_attempts": MC_MAX_ATTEMPTS,
            "deviance_factor": DEVIANCE_FACTOR, "refit_options": REFIT_OPTIONS,
            "outer_options": OUTER_OPTIONS}


def _check_settings(path):
    """Refuse to resume checkpoints that were computed with other settings."""
    s = json.loads(json.dumps(_settings()))
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != s:
            raise RuntimeError(
                f"{path} holds results computed with {old}, but the current settings "
                f"are {s}. Rename or move the folder '{EXP_NAME}/' and run again.")
    else:
        _atomic_write(path, json.dumps(s, indent=2))


def prepare(paths):
    """Raw MLE of `joint` (once), then the MLE file of the experiment seeded with
    max_loglik_global = 0 at the raw MLE: exp(-neglog_pi - 0) = pi_w."""
    _check_settings(paths["settings"])

    if os.path.exists(paths["raw_mle"]):
        print(f"[{EXP_NAME}] raw MLE loaded from {paths['raw_mle']}")
        with open(paths["raw_mle"]) as f:
            d = json.load(f)
    else:
        print(f"[{EXP_NAME}] Running MLE of the raw joint likelihood...")
        max_loglik, best_params, other_params = MLE(joint, params)
        d = {"max_loglik_global": float(max_loglik),
             "best_params": {k: float(v) for k, v in best_params.items()},
             "other_params": {k: float(v) for k, v in other_params.items()}}
        _atomic_write(paths["raw_mle"], json.dumps(d, indent=2))

    if not os.path.exists(paths["mle"]):
        seeded = {"max_loglik_global": 0.0, "best_params": d["best_params"],
                  "other_params": d["other_params"]}
        _atomic_write(paths["mle"], json.dumps(seeded, indent=2))
    _reference.cache_clear()

    with open(paths["mle"]) as f:
        m = json.load(f)
    return m["max_loglik_global"], m["best_params"], m["other_params"]


# =============================================================================
# 4. POSSIBILITY / NECESSITY OF TIPPING BEFORE T  (as in run_experiments.py)
# =============================================================================

def possibility_theta_5d(theta, T, max_loglik_global):
    posterior = float(np.exp(-neglog_pi(theta) - max_loglik_global))
    proba = proba_tip_before_fp(theta, T, t0)
    return posterior * proba


def possibility_tipping_before(T, values, max_loglik_global):
    """Supremum over theta of pi_w(theta) * P(T_tip < T | theta)."""
    if T <= 0:
        return {"possibility": 0.0, "best_theta_5d": values}

    def objective(theta):
        return -possibility_theta_5d(theta, T, max_loglik_global)

    res = minimize(objective, x0=values, method="Nelder-Mead", bounds=b(params),
                   options=OUTER_OPTIONS)
    return {"possibility": -res.fun, "best_theta_5d": res.x}


def necessity_tipping_before(T, values, max_loglik_global):
    """Necessity = 1 - sup_theta pi_w(theta) * P(T_tip >= T | theta), in log form."""
    def log_objective(theta):
        log_post = -neglog_pi(theta) - max_loglik_global
        return -(log_post + log_survival_fp(theta, T, t0))

    res = minimize(log_objective, x0=values, method="Nelder-Mead", bounds=b(params),
                   options=OUTER_OPTIONS)
    max_poss_contrary = float(np.exp(-res.fun))
    return {"necessity": 1.0 - max_poss_contrary, "best_theta_5d": res.x}


# =============================================================================
# 5. PARALLEL WORKERS (module level so that worker processes can import them)
# =============================================================================

def _possibility_worker(args):
    i, T, values, max_loglik_global = args
    return i, "possibility", possibility_tipping_before(T, values, max_loglik_global)


def _necessity_worker(args):
    i, T, values, max_loglik_global = args
    return i, "necessity", necessity_tipping_before(T, values, max_loglik_global)


def _profile_point_worker(args):
    """One point of a marginal possibility function: fix `target_param` = val and
    take the sup of pi_w over the 4 other parameters."""
    target_param, i, val, best_params, max_loglik_global, x0 = args
    target_idx = params.index(target_param)
    other_params = [p for p in params if p != target_param]
    other_bounds = [bounds[p] for p in other_params]
    other_inits = x0 if x0 is not None else [best_params[p] for p in other_params]

    def obj(pars_free):
        full_pars = list(pars_free)
        full_pars.insert(target_idx, val)
        return neglog_pi(full_pars)

    res = minimize(obj, other_inits, method="Nelder-Mead", bounds=other_bounds,
                   options=OUTER_OPTIONS)
    return target_param, i, float(np.exp(-res.fun - max_loglik_global)), [float(v) for v in res.x]


def get_allocated_cpus():
    """cgroup quota (30 CPUs on Onyxia), else affinity, else CPU count."""
    if os.path.exists("/sys/fs/cgroup/cpu.max"):
        try:
            with open("/sys/fs/cgroup/cpu.max") as f:
                val = f.read().split()
            if val[0] != "max":
                return int(int(val[0]) / int(val[1]))
        except Exception:
            pass
    if os.path.exists("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f_q, \
                 open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f_p:
                quota, period = int(f_q.read().strip()), int(f_p.read().strip())
            if quota > 0:
                return int(quota / period)
        except Exception:
            pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)


def _n_workers():
    return max(1, get_allocated_cpus() - 2)


# =============================================================================
# 6. MARGINAL POSSIBILITY PROFILES  (same algorithm and file as run_experiments.py)
# =============================================================================

PROFILES_HEADER = "# param\tvalue\tmarginal_possibility\n"


def marginal_at(profiles, grids, p_name, value):
    return np.interp(value, grids[p_name], profiles[p_name])


def profile_grids(best_params):
    return {p: np.unique(np.append(intervals[p], best_params[p])) for p in params}


def load_profiles(path, grids, profiles, done):
    """Fill profiles / done from the checkpoint, keep only its valid lines."""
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


def get_profiles(max_loglik_global, best_params, path):
    """Marginal profiles computed outward from the MLE; on each side, the points
    beyond the first one below PROFILE_THRESHOLD are not computed (value 0)."""
    grids = profile_grids(best_params)
    profiles = {p: np.zeros(len(grids[p])) for p in params}
    done = {p: np.zeros(len(grids[p]), dtype=bool) for p in params}
    load_profiles(path, grids, profiles, done)

    i_mle = {p: int(np.argmin(np.abs(grids[p] - best_params[p]))) for p in params}
    stop = {(p, s): np.inf for p in params for s in (-1, 1)}

    def _side_dist(p, i):
        d = int(i) - i_mle[p]
        return (1 if d > 0 else -1), abs(d)

    def _update_stop(p, i, value):
        side, d = _side_dist(p, i)
        if d > 0 and value < PROFILE_THRESHOLD:
            stop[(p, side)] = min(stop[(p, side)], d)

    def _needed(p, i):
        side, d = _side_dist(p, i)
        return d == 0 or d < stop[(p, side)]

    known = {p: {} for p in params}

    def _x0(p, i):
        side, d = _side_dist(p, i)
        cands = [j for j in known[p]
                 if _side_dist(p, j)[1] < d and (_side_dist(p, j)[1] == 0 or _side_dist(p, j)[0] == side)]
        return known[p][max(cands, key=lambda j: _side_dist(p, j)[1])] if cands else None

    for p in params:
        for i in np.flatnonzero(done[p]):
            _update_stop(p, i, profiles[p][i])

    queue = deque(sorted(((p, int(i)) for p in params for i in np.flatnonzero(~done[p])),
                         key=lambda pi: _side_dist(*pi)[1]))

    if not any(_needed(p, i) for p, i in queue):
        print(f"[{EXP_NAME}] Marginal profiles loaded from {path}")
    else:
        max_workers = _n_workers()
        print(f"[{EXP_NAME}] Computing up to {len(queue)} profile points on {max_workers} "
              f"workers (cut-off below {PROFILE_THRESHOLD})...")
        pbar = tqdm(total=len(queue), desc=f"{EXP_NAME}: marginal profiles")
        running = set()
        with ProcessPoolExecutor(max_workers=max_workers) as ex, open(path, "a") as f:

            def _submit_more():
                while queue and len(running) < max_workers:
                    p, i = queue.popleft()
                    if not _needed(p, i):
                        pbar.update(1)
                        continue
                    running.add(ex.submit(_profile_point_worker,
                                          (p, i, grids[p][i], best_params, max_loglik_global,
                                           _x0(p, i))))

            _submit_more()
            while running:
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                running.difference_update(finished)
                for fut in finished:
                    p, i, value, x_opt = fut.result()
                    profiles[p][i] = value
                    known[p][i] = x_opt
                    _update_stop(p, i, value)
                    f.write(f"{p}\t{grids[p][i]:.8e}\t{value:.8e}\n")
                    f.flush()
                    pbar.update(1)
                _submit_more()
        pbar.close()

    for p in params:
        for i in range(len(grids[p])):
            if not _needed(p, i) and _side_dist(p, i)[1] > stop[(p, _side_dist(p, i)[0])]:
                profiles[p][i] = 0.0

    lines = [PROFILES_HEADER.rstrip("\n")]
    for p in params:
        for x, y in zip(grids[p], profiles[p]):
            lines.append(f"{p}\t{float(x):.8e}\t{float(y):.8e}")
    _atomic_write(path, "\n".join(lines) + "\n")
    return profiles, grids


# =============================================================================
# 7. POSSIBILITY / NECESSITY ON THE T GRID  (same algorithm and file as run_experiments.py)
# =============================================================================

N_COLS = 3 + 3 * len(params)
POSS_NEC_HEADER = (
    "# T\tpossibility\tnecessity\t"
    + "\t".join(params) + "\t"
    + "\t".join(f"nec_{p}" for p in params) + "\t"
    + "\t".join(f"marg_{p}" for p in params) + "\n"
)
KINDS = ("possibility", "necessity")


def _format_row(T, poss, nec, theta_poss, theta_nec, profiles, grids):
    margs = [marginal_at(profiles, grids, p, theta_poss[k]) for k, p in enumerate(params)]
    return "\t".join(f"{float(v):.8e}" for v in [T, poss, nec, *theta_poss, *theta_nec, *margs]) + "\n"


def load_poss_nec(path, T_values, poss_values, nec_values, opt, opt_nec):
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
        return 0

    rows, corrupted = [], False
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            if len(line.split()) != N_COLS:
                corrupted = True
                break
            rows.append(line)

    file_T = np.array([float(r.split()[0]) for r in rows])
    if len(rows) > len(T_values) or not np.allclose(file_T, T_values[:len(rows)], rtol=1e-6):
        os.replace(path, path + ".old")
        print(f"[{EXP_NAME}] T grid of {path} does not match: moved to {path}.old, starting from scratch.")
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
        return 0

    if corrupted:
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
            f.writelines(rows)

    n_p = len(params)
    for idx, r in enumerate(rows):
        cols = [float(c) for c in r.split()]
        poss_values[idx], nec_values[idx] = cols[1], cols[2]
        for k, p in enumerate(params):
            opt[p][idx] = cols[3 + k]
            opt_nec[p][idx] = cols[3 + n_p + k]
    print(f"[{EXP_NAME}] Checkpoint: {len(rows)}/{len(T_values)} points already calculated.")
    return len(rows)


def compute_poss_nec(path, T_values, values, max_loglik_global, profiles, grids):
    """Possibility / necessity in increasing T; a quantity that reaches
    FREEZE_THRESHOLD is copied for every larger T."""
    N_pts = len(T_values)
    poss_values, nec_values = np.zeros_like(T_values), np.zeros_like(T_values)
    opt = {p: np.zeros_like(T_values) for p in params}
    opt_nec = {p: np.zeros_like(T_values) for p in params}

    start_idx = load_poss_nec(path, T_values, poss_values, nec_values, opt, opt_nec)

    frozen = {k: None for k in KINDS}
    stop = {k: N_pts for k in KINDS}
    for j in range(start_idx):
        for kind, vals, theta in (("possibility", poss_values, opt), ("necessity", nec_values, opt_nec)):
            if frozen[kind] is None and vals[j] >= FREEZE_THRESHOLD:
                frozen[kind] = {kind: vals[j], "best_theta_5d": [theta[p][j] for p in params]}
                stop[kind] = j

    known = {"possibility": {j: [opt[p][j] for p in params] for j in range(start_idx)},
             "necessity": {j: [opt_nec[p][j] for p in params] for j in range(start_idx)}}

    def _x0(kind, i):
        js = [j for j in known[kind] if j < i]
        return known[kind][max(js)] if js else values

    pending = list(range(start_idx, N_pts))
    if not pending:
        print(f"[{EXP_NAME}] Possibility / necessity already complete.")
        return poss_values, nec_values, opt, opt_nec

    max_workers = _n_workers()
    print(f"[{EXP_NAME}] Computing up to {len(pending)} T points x 2 on {max_workers} "
          f"workers (freeze at {FREEZE_THRESHOLD})...")

    results = {k: {} for k in KINDS}
    pbar = tqdm(total=len(pending), desc=f"{EXP_NAME}: possibility & necessity")

    def _get(kind, i):
        return frozen[kind] if frozen[kind] is not None else results[kind].get(i)

    def _flush_ready(next_to_write):
        while next_to_write < N_pts:
            i = next_to_write
            res_poss, res_nec = _get("possibility", i), _get("necessity", i)
            if res_poss is None or res_nec is None:
                break
            for kind, r in (("possibility", res_poss), ("necessity", res_nec)):
                if frozen[kind] is None and r[kind] >= FREEZE_THRESHOLD:
                    frozen[kind] = r
                results[kind].pop(i, None)
            poss_values[i] = res_poss["possibility"]
            nec_values[i] = res_nec["necessity"]
            for k, p in enumerate(params):
                opt[p][i] = res_poss["best_theta_5d"][k]
                opt_nec[p][i] = res_nec["best_theta_5d"][k]
            with open(path, "a") as f:
                f.write(_format_row(T_values[i], poss_values[i], nec_values[i],
                                    [opt[p][i] for p in params], [opt_nec[p][i] for p in params],
                                    profiles, grids))
            next_to_write += 1
            pbar.update(1)
        return next_to_write

    workers = {"possibility": _possibility_worker, "necessity": _necessity_worker}
    queue = deque((i, kind) for i in pending for kind in KINDS)
    running = set()
    next_to_write = start_idx

    with ProcessPoolExecutor(max_workers=max_workers) as ex:

        def _submit_more():
            while queue and len(running) < max_workers:
                i, kind = queue.popleft()
                if i > stop[kind]:
                    continue
                running.add(ex.submit(workers[kind], (i, T_values[i], _x0(kind, i), max_loglik_global)))

        next_to_write = _flush_ready(next_to_write)
        _submit_more()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            running.difference_update(finished)
            for fut in finished:
                i, kind, payload = fut.result()
                results[kind][i] = payload
                known[kind][i] = [float(v) for v in payload["best_theta_5d"]]
                if payload[kind] >= FREEZE_THRESHOLD:
                    stop[kind] = min(stop[kind], i)
            next_to_write = _flush_ready(next_to_write)
            _submit_more()

    _flush_ready(next_to_write)
    pbar.close()
    return poss_values, nec_values, opt, opt_nec


# =============================================================================
# 8. PLOTS  (as in run_experiments.py)
# =============================================================================

def plot_poss_nec(T_values, poss_values, nec_values, t_c, path):
    plt.figure(figsize=(8, 5))
    plt.plot(T_values, poss_values, lw=2, color="blue", label=r"Credibility $\bar{P}(T_{tip} < t)$")
    plt.plot(T_values, nec_values, lw=2, color="orange", label=r"Necessity $N(T_{tip} < t)$")
    plt.axvline(x=t_c, color="red", linestyle="--", alpha=0.7, label=f"$t_c$ from MLE (~{t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title(f"{EXP_NAME}: OPM of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(path)
    plt.close()


def plot_evol_params(T_values, opt, opt_nec, profiles, grids, t_c, path):
    cmap_byr = LinearSegmentedColormap.from_list("BlueYellowRed", ["blue", "yellow", "red"])
    labels = {"alpha": r"$\alpha$", "mu": r"$\mu$", "sigma2": r"$\sigma^2$", "tau": r"$\tau$", "a": r"$a$"}
    fig, axes = plt.subplots(nrows=len(params), ncols=2, figsize=(12, 8), sharex=True, layout="constrained")
    axes[0, 0].set_title("Credibility (Possibility)")
    axes[0, 1].set_title("Necessity")
    line = None
    for row_idx, p_name in enumerate(params):
        for col_idx, opt_dict in enumerate((opt, opt_nec)):
            ax = axes[row_idx, col_idx]
            y_data = opt_dict[p_name]
            marginal_values = marginal_at(profiles, grids, p_name, y_data)
            points = np.array([T_values, y_data]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, cmap=cmap_byr, norm=plt.Normalize(0, 1))
            lc.set_array((marginal_values[:-1] + marginal_values[1:]) / 2)
            lc.set_linewidth(2)
            line = ax.add_collection(lc)
            ax.autoscale()
            ax.axvline(x=t_c, color="red", linestyle="--", alpha=0.7)
            if col_idx == 0:
                ax.set_ylabel(labels[p_name])
            ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Year")
    axes[-1, 1].set_xlabel("Year")
    fig.suptitle(EXP_NAME)
    if line is not None:
        fig.colorbar(line, ax=axes, orientation="vertical").set_label("Marginal Possibility")
    plt.savefig(path)
    plt.close()


# =============================================================================
# 9. RUN
# =============================================================================

def run():
    paths = experiment_paths()

    # 0-1) raw MLE + seeded MLE file (pi_w = 1 at the raw MLE)
    max_loglik_global, best_params, other_params = prepare(paths)

    # quick cost estimate: one evaluation of pi_w at the MLE
    t_begin = time.perf_counter()
    pi_mle = np.exp(-validified_bis([best_params[p] for p in params]))
    print(f"[{EXP_NAME}] one evaluation of pi_w: {time.perf_counter() - t_begin:.1f}s "
          f"(pi_w at the MLE = {pi_mle:.3f}, should be 1)")

    # 2) marginal possibility profiles
    profiles, grids = get_profiles(max_loglik_global, best_params, paths["profiles"])
    plot_profiles(profiles, best_params, paths["fig_marg"], grids=grids)
    print(f"[{EXP_NAME}] Marginals computed")

    all_params = {**best_params, **other_params}
    t_c = all_params["t_c"]
    print(f"[{EXP_NAME}] t_c value = {t_c}")
    values = [all_params[p] for p in params]

    # 3) possibility / necessity (same T grid as run_experiments.py)
    T_values = np.linspace(2020, end_time, num=N_T_POINTS)
    poss_values, nec_values, opt, opt_nec = compute_poss_nec(
        paths["poss_nec"], T_values, values, max_loglik_global, profiles, grids)

    # 4) plots
    plot_poss_nec(T_values, poss_values, nec_values, t_c, paths["fig_poss"])
    plot_evol_params(T_values, opt, opt_nec, profiles, grids, t_c, paths["fig_evol"])


if __name__ == "__main__":
    # Everything with side effects stays behind this guard: worker processes
    # re-import this file and must only pick up the definitions above.
    run()