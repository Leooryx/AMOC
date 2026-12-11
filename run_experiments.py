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
from functools import lru_cache
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize
from tqdm import tqdm
from scipy.stats import norm
import shutil

# my code
from constants import *
#from metrics import *
from likelihoods import *
from utils import *
from plot_functions import *

# Fokker-Planck-based tipping-time distribution P(T_tip < T | theta)
from fp_tipping import *


# =============================================================================
# LIKELIHOODS  (the only thing that changes between experiments)
# =============================================================================

from likelihoods import *
from example import joint_flattened, joint_true

EXPERIMENTS = {
    "Baseline": joint,
    "Widened": joint_flattened,
    #"FP_transition": joint_true,
    #"valid_chi": valid_chi,   # validified possibility, Wilks chi2 (likelihoods.py)
    #"valid_MC": valid_MC,     # validified possibility, Monte Carlo with m_sim samples
}



# =============================================================================


params = ["alpha", "mu", "sigma2", "tau", "a"]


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

    res = minimize(objective, x0=values, method="Nelder-Mead", bounds=b(params), options=dict(xatol=1e-3, fatol=1e-3))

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

    """def objective(theta):
        return -possibility_contrary_theta_5d(theta, T, max_loglik_global, exp_name)

    res = minimize(objective, x0=values, method="Nelder-Mead", bounds=b(params), options=dict(xatol=1e-3, fatol=1e-3))

    max_poss_contrary = -res.fun
    nec = 1.0 - max_poss_contrary"""


    # new
    likelihood = EXPERIMENTS[exp_name]
    def log_objective(theta):
        log_post = -likelihood(theta) - max_loglik_global
        return -(log_post + log_survival_fp(theta, T, t0))

    res = minimize(log_objective, x0=values, method="Nelder-Mead", bounds=b(params), options=dict(xatol=1e-3, fatol=1e-3))
    max_poss_contrary = float(np.exp(-res.fun))
    nec = 1.0 - max_poss_contrary

    # ==== diagnostic =====
    """diag_path = os.path.join(exp_name, f"{exp_name}_nec_diag.txt")
    post_x0 = _posterior(values, max_loglik_global, exp_name)
    proba_x0 = proba_tip_before_fp(values, T, t0)
    surv_x0 = 1.0 - proba_x0
    post_res = _posterior(res.x, max_loglik_global, exp_name)
    proba_res = proba_tip_before_fp(res.x, T, t0)
    surv_res = 1.0 - proba_res
    with open(diag_path, "a") as f:
        f.write(f"T={T:.6f}\tnec={nec:.8e}\tmax_poss_contrary={max_poss_contrary:.8e}\tpost_x0={post_x0:.8e}\tproba_x0={proba_x0:.8e}\tsurv_x0={surv_x0:.8e}\tpost_res={post_res:.8e}\tproba_res={proba_res:.8e}\tsurv_res={surv_res:.8e}\tnit={res.nit}\tnfev={res.nfev}\tsuccess={res.success}\ttheta_res={[round(float(v), 6) for v in res.x]}\tmsg={res.message!r}\n")"""

    # ==== diagnostic =====

    return {"necessity": nec, "best_theta_5d": res.x}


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
    exp_name, target_param, i, val, best_params, max_loglik_global, x0 = args
    likelihood = EXPERIMENTS[exp_name]
 
    target_idx = params.index(target_param)
    other_params = [p for p in params if p != target_param]
    other_bounds = [bounds[p] for p in other_params]
    # start from x0 (optimum of a neighbouring grid point) if given, else from the MLE
    other_inits = x0 if x0 is not None else [best_params[p] for p in other_params]
 
    def obj(pars_free):
        full_pars = list(pars_free)
        full_pars.insert(target_idx, val)  # Re-insert fixed value at original index
        return likelihood(full_pars)
 
    res = minimize(obj, other_inits, method="Nelder-Mead", bounds=other_bounds, options=dict(xatol=1e-3, fatol=1e-3))
    return target_param, i, float(np.exp(-res.fun - max_loglik_global)), [float(v) for v in res.x]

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
        #"nec_diag": p("nec_diag.txt")   # === diagnostic ====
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

def get_mle(exp_name, likelihood, path, init_params):
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        print(f"[{exp_name}] MLE loaded from {path}")
        return d["max_loglik_global"], d["best_params"], d["other_params"]

    print(f"[{exp_name}] Running MLE...")
    max_loglik_global, best_params, other_params = MLE(likelihood, params, init_params)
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
 
 
PROFILE_THRESHOLD = 0.01
NO_CUTOFF_PARAMS = {"a"} # TEST

def get_profiles(exp_name, max_loglik_global, best_params, path):
    """Marginal possibility profiles, computed outward from the MLE.

    Each profile is computed on both sides of the MLE, nearest points first.
    On each side, as soon as a point is below PROFILE_THRESHOLD, the points
    farther out are not computed and get the value 0 (unimodal profiles)."""
    grids = profile_grids(best_params)
    profiles = {p: np.zeros(len(grids[p])) for p in params}
    done = {p: np.zeros(len(grids[p]), dtype=bool) for p in params}

    load_profiles(path, grids, profiles, done)

    i_mle = {p: int(np.argmin(np.abs(grids[p] - best_params[p]))) for p in params}
    # stop[(p, side)]: distance (in grid steps from the MLE) of the nearest point
    # below the threshold on that side; points farther out are skipped.
    stop = {(p, s): np.inf for p in params for s in (-1, 1)}

    def _side_dist(p, i):
        d = int(i) - i_mle[p]
        return (1 if d > 0 else -1), abs(d)

    def _update_stop(p, i, value):
        if p in NO_CUTOFF_PARAMS: # TEST
            return
        side, d = _side_dist(p, i)
        if d > 0 and value < PROFILE_THRESHOLD:
            stop[(p, side)] = min(stop[(p, side)], d)

    def _needed(p, i):
        side, d = _side_dist(p, i)
        return d == 0 or d < stop[(p, side)]

    # known[p][i]: optimal values of the 4 other parameters at grid point i (starting points)
    known = {p: {} for p in params}

    def _x0(p, i):
        """Optimum of the nearest computed point between i and the MLE (same side), else None (MLE)."""
        side, d = _side_dist(p, i)
        cands = [j for j in known[p]
                 if _side_dist(p, j)[1] < d and (_side_dist(p, j)[1] == 0 or _side_dist(p, j)[0] == side)]
        return known[p][max(cands, key=lambda j: _side_dist(p, j)[1])] if cands else None

    for p in params:  # resume: rebuild the cut-offs from the checkpoint
        for i in np.flatnonzero(done[p]):
            _update_stop(p, i, profiles[p][i])

    # every missing point, nearest to the MLE first (all parameters interleaved)
    queue = deque(sorted(((p, int(i)) for p in params for i in np.flatnonzero(~done[p])),
                         key=lambda pi: _side_dist(*pi)[1]))

    if not any(_needed(p, i) for p, i in queue):
        print(f"[{exp_name}] Marginal profiles loaded from {path}")
    else:
        max_workers = max(1, get_allocated_cpus() - 2)
        print(f"[{exp_name}] Computing up to {len(queue)} profile points on {max_workers} "
              f"parallel worker processes (cut-off below {PROFILE_THRESHOLD})...")
        pbar = tqdm(total=len(queue), desc=f"{exp_name}: marginal profiles")
        running = set()

        with ProcessPoolExecutor(max_workers=max_workers) as ex, open(path, "a") as f:

            def _submit_more():
                while queue and len(running) < max_workers:
                    p, i = queue.popleft()
                    if not _needed(p, i):  # beyond the cut-off: stays 0
                        pbar.update(1)
                        continue
                    running.add(ex.submit(_profile_point_worker,
                                          (exp_name, p, i, grids[p][i], best_params, max_loglik_global,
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

    # Everything beyond the cut-off is 0 (including points that were already
    # running when the cut-off was found), so the result does not depend on timing.
    for p in params:
        for i in range(len(grids[p])):
            if not _needed(p, i) and _side_dist(p, i)[1] > stop[(p, _side_dist(p, i)[0])]:
                profiles[p][i] = 0.0

    # Final, ordered version of the file (skipped points written as 0)
    lines = [PROFILES_HEADER.rstrip("\n")]
    for p in params:
        for x, y in zip(grids[p], profiles[p]):
            lines.append(f"{p}\t{float(x):.8e}\t{float(y):.8e}")
    _atomic_write(path, "\n".join(lines) + "\n")
    return profiles, grids




# -----------------------------------------------------------------------------
# 3) Possibility / necessity (with checkpoint / resume)
# -----------------------------------------------------------------------------

N_COLS = 3 + 3 * len(params)  # T, poss, nec, theta_poss (5), theta_nec, marginals (5)
POSS_NEC_HEADER = (
    "# T\tpossibility\tnecessity\t" 
    + "\t".join(params) + "\t" \
    + "\t".join(f"nec_{p}" for p in params) + "\t"
    + "\t".join(f"marg_{p}" for p in params) + "\n"
    )


def _format_row(T, poss, nec, theta_poss, theta_nec, profiles, grids):
    margs = [marginal_at(profiles, grids, p, theta_poss[k]) for k, p in enumerate(params)]
    return "\t".join(f"{float(v):.8e}" for v in [T, poss, nec, *theta_poss, *theta_nec, *margs]) + "\n"

def load_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt, opt_nec):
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
            if len(cols) != N_COLS:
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

    if corrupted:
        with open(path, "w") as f:
            f.write(POSS_NEC_HEADER)
            f.writelines(rows)

    n_p = len(params)
    for idx, r in enumerate(rows):
        cols = [float(c) for c in r.split()]
        poss_values[idx] = cols[1]
        nec_values[idx] = cols[2]
        for k, p in enumerate(params):
            opt[p][idx] = cols[3 + k]
            opt_nec[p][idx] = cols[3 + n_p + k]

    print(f"[{exp_name}] Checkpoint: {len(rows)}/{len(T_values)} points already calculated.")
    return len(rows)


FREEZE_THRESHOLD = 0.99
KINDS = ("possibility", "necessity")


def compute_poss_nec(exp_name, path, T_values, values, max_loglik_global, profiles, grids):
    """Possibility / necessity on the T grid, in increasing T.

    As soon as a quantity reaches FREEZE_THRESHOLD at some T, it is no longer
    computed for larger T: its value and optimal theta are copied from that T
    (they are still written to the file, one row per T as before)."""
    N_pts = len(T_values)
    poss_values = np.zeros_like(T_values)
    nec_values = np.zeros_like(T_values)
    opt = {p: np.zeros_like(T_values) for p in params}
    opt_nec = {p: np.zeros_like(T_values) for p in params}

    start_idx = load_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt, opt_nec)

    # frozen[kind]: the result reused for every larger T (None = not frozen yet)
    # stop[kind]:   smallest index known to be >= threshold (no job submitted beyond it)
    frozen = {k: None for k in KINDS}
    stop = {k: N_pts for k in KINDS}
    for j in range(start_idx):  # resume: rebuild the frozen state from the file
        for kind, vals, theta in (("possibility", poss_values, opt),
                                  ("necessity", nec_values, opt_nec)):
            if frozen[kind] is None and vals[j] >= FREEZE_THRESHOLD:
                frozen[kind] = {kind: vals[j], "best_theta_5d": [theta[p][j] for p in params]}
                stop[kind] = j

    # optimal theta of every T already known, per kind: used as starting points
    known = {"possibility": {j: [opt[p][j] for p in params] for j in range(start_idx)},
             "necessity": {j: [opt_nec[p][j] for p in params] for j in range(start_idx)}}

    def _x0(kind, i):
        """Optimum of the nearest smaller T already computed (else the MLE)."""
        js = [j for j in known[kind] if j < i]
        return known[kind][max(js)] if js else values

    pending = list(range(start_idx, N_pts))
    if not pending:
        print(f"[{exp_name}] Possibility / necessity already complete.")
        return poss_values, nec_values, opt, opt_nec

    max_workers = max(1, get_allocated_cpus() - 2)
    print(f"[{exp_name}] Computing up to {len(pending)} T points x 2 "
          f"on {max_workers} parallel worker processes (freeze at {FREEZE_THRESHOLD})...")

    results = {k: {} for k in KINDS}
    next_to_write = start_idx
    pbar = tqdm(total=len(pending), desc=f"{exp_name}: possibility & necessity")

    def _get(kind, i):
        return frozen[kind] if frozen[kind] is not None else results[kind].get(i)

    def _flush_ready(next_to_write):
        """Write the rows in T order, as soon as both quantities are known."""
        while next_to_write < N_pts:
            i = next_to_write
            res_poss, res_nec = _get("possibility", i), _get("necessity", i)
            if res_poss is None or res_nec is None:
                break
            for kind, r in (("possibility", res_poss), ("necessity", res_nec)):
                if frozen[kind] is None and r[kind] >= FREEZE_THRESHOLD:
                    frozen[kind] = r
                    #print(f"\n[{exp_name}] {kind} >= {FREEZE_THRESHOLD} at T={T_values[i]:.1f}: frozen from here on.")
                results[kind].pop(i, None)

            poss_values[i] = res_poss["possibility"]
            nec_values[i] = res_nec["necessity"]
            for k, p in enumerate(params):
                opt[p][i] = res_poss["best_theta_5d"][k]
                opt_nec[p][i] = res_nec["best_theta_5d"][k]

            with open(path, "a") as f:
                f.write(_format_row(
                    T_values[i], poss_values[i], nec_values[i],
                    [opt[p][i] for p in params],
                    [opt_nec[p][i] for p in params],
                    profiles, grids,
                ))
            next_to_write += 1
            pbar.update(1)
        return next_to_write

    workers = {"possibility": _possibility_worker, "necessity": _necessity_worker}
    queue = deque((i, kind) for i in pending for kind in KINDS)  # increasing T
    running = set()

    with ProcessPoolExecutor(max_workers=max_workers) as ex:

        def _submit_more():
            while queue and len(running) < max_workers:
                i, kind = queue.popleft()
                if i > stop[kind]:  # already known to be frozen at this T
                    continue
                running.add(ex.submit(workers[kind],
                                      (i, T_values[i], _x0(kind, i), max_loglik_global, exp_name)))

        next_to_write = _flush_ready(next_to_write)  # rows already frozen at resume
        _submit_more()
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            running.difference_update(done)
            for fut in done:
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
# Plots
# =============================================================================

def plot_poss_nec(exp_name, T_values, poss_values, nec_values, t_c, path, t_star_MLE):
    plt.figure(figsize=(8, 5))
    plt.plot(T_values, poss_values, lw=2, color="blue", label=r"Credibility $\bar{P}(T_{tip} < t)$")
    plt.plot(T_values, nec_values, lw=2, color="orange", label=r"Necessity $N(T_{tip} < t)$")
    plt.axvline(x=t_c, color="red", linestyle="--", alpha=0.7, label=f"$t_c$ from MLE (~{t_c:.1f})")
    #plt.axvline(x=t_star_MLE, color="green", linestyle="--", alpha=0.7, label=f'delayed tip from MLE (~{t_star_MLE:.2f})')
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title(f"{exp_name}: OPM of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(path)
    plt.close()


def plot_evol_params(exp_name, T_values, opt, opt_nec, profiles, grids, t_c, path):
    cmap_byr = LinearSegmentedColormap.from_list("BlueYellowRed", ["blue", "yellow", "red"])
    labels = {"alpha": r"$\alpha$", "mu": r"$\mu$", "sigma2": r"$\sigma^2$", "tau": r"$\tau$", "a": r"$a$"}

    fig, axes = plt.subplots(
        nrows=len(params), ncols=2, figsize=(12, 8), sharex=True, layout="constrained"
    )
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
            segment_colors = (marginal_values[:-1] + marginal_values[1:]) / 2

            lc = LineCollection(segments, cmap=cmap_byr, norm=plt.Normalize(0, 1))
            lc.set_array(segment_colors)
            lc.set_linewidth(2)

            line = ax.add_collection(lc)
            ax.autoscale()

            ax.axvline(x=t_c, color="red", linestyle="--", alpha=0.7)
            if col_idx == 0:
                ax.set_ylabel(labels[p_name])
            ax.grid(alpha=0.3)

    axes[-1, 0].set_xlabel("Year")
    axes[-1, 1].set_xlabel("Year")
    fig.suptitle(exp_name)
    if line is not None:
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

    # 0) Validified experiments: raw MLE and seeded MLE file
    if exp_name in VALIDIFIED_EXPERIMENTS:
        prepare_validified(exp_name, paths["mle"])

    # 1) MLE 
    init_params = [2.9787859333646143, 0.23453568965076632, 0.2791937786523765, 137.21292881382715, 0.8904140981432349] 
    # by default, init_params correspond to Baseline no pen MLE for faster computations
    if exp_name == 'Widened': 
        init_params =  [2.859509277149386, 0.2434598178043808, 0.27764988790213463, 162.82899555792628, 0.6722934720753514]
        # corresponds to Widened pen MLE
    if exp_name == 'FP_transition':
        init_params = [2.5323101487759274,0.24614777268620208,0.24548249285520513,159.87635184859909,0.6006681032841692]

    max_loglik_global, best_params, other_params = get_mle(exp_name, likelihood, paths["mle"], init_params)

    N_ENRICHED, Z_MAX = 50, 3.0
    u = np.linspace(norm.cdf(-Z_MAX), norm.cdf(Z_MAX), N_ENRICHED)
    z = norm.ppf(u) / Z_MAX                                  # in [-1, 1], exactly 0 in the middle
    enriched_intervals = {}
    for p in params:
        lo, hi, m = float(np.min(intervals[p])), float(np.max(intervals[p])), float(best_params[p])
        enriched_intervals[p] = np.where(z < 0, m + z * (m - lo), m + z * (hi - m))

    # 2) Marginal possibility profiles
    profiles, grids = get_profiles(exp_name, max_loglik_global, best_params, paths["profiles"])
    print_matrix = False #(exp_name == "Baseline")
    plot_profiles(profiles, best_params, paths["fig_marg"], grids=grids,
                  matrix=print_matrix,
                  likelihood=likelihood, max_loglik_global=max_loglik_global,
                  bounds_dict=bounds, n_workers=max(1, get_allocated_cpus() - 2),
                  enriched_intervals=enriched_intervals, n_grid_2d=N_ENRICHED)
    print("Marginals computed")

    all_params = {**best_params, **other_params}
    t_c = all_params["t_c"]
    print(f"[{exp_name}] t_c value = {t_c}")
    values = [all_params[p] for p in params]

    tau = all_params["tau"]
    A = all_params["a"]
    lambda0 = all_params["lambda0"]
    scale = (tau / (A * abs(lambda0))) ** (1.0 / 3.0)
    t_star_MLE = t_c +  2.33811 * scale - (1.0 / border) * scale
    
    # 3) Possibility / necessity
    #time_for_predict = np.arange(2000, t_c + 20, 1 / 12)
    #T_values = np.linspace(time_for_predict[0], time_for_predict[-1], num=N_T_POINTS)
    T_values = np.linspace(2020, end_time, num=N_T_POINTS) # CAREFUL MODIF HERE FOR TEST
    
    #_atomic_write(paths["nec_diag"], "") # === diagnostic ===
    
    poss_values, nec_values, opt, opt_nec = compute_poss_nec(
        exp_name, paths["poss_nec"], T_values, values, max_loglik_global, profiles, grids
    )

    # 4) Plots
    plot_poss_nec(exp_name, T_values, poss_values, nec_values, t_c, paths["fig_poss"], t_star_MLE)
    plot_evol_params(exp_name, T_values, opt, opt_nec, profiles, grids, t_c, paths["fig_evol"])

if __name__ == "__main__":
    # Everything with side effects stays behind this guard: worker processes
    # re-import this file and must only pick up the definitions above.
    for exp_name in EXPERIMENTS:
        run_experiment(exp_name)