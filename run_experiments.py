"""
Possibility / necessity of AMOC tipping before time T, for several experiments.

    python run_experiments.py                              run the experiments of EXPERIMENTS
    python run_experiments.py Baseline Widened             run the given experiments
    python run_experiments.py --analyse                    run EXPERIMENTS and COMPARED, analyse them,
                                                           and compare the experiments of COMPARED
    python run_experiments.py --analyse Baseline Widened   run, analyse and compare the given experiments

Experiments are always run first (a finished stage is only reloaded, so this is
cheap when the results already exist): --analyse never needs a previous run.

The experiments only differ by their likelihood (likelihoods.LIKELIHOODS).
For each experiment `<exp>`, the folder results/<exp>/ contains:

    <exp>_mle.json                    MLE results (max log-lik, best params, derived params)
    <exp>_marginal_profiles.txt       every point of every marginal possibility function
    <exp>_poss_nec.txt                T, possibility, necessity, optimal theta and the
                                      marginal possibility of each optimal parameter value
    <exp>_marg.png                    marginal possibility profiles
    <exp>_possTip.png                 possibility / necessity curves
    <exp>_evol_params.png             evolution of the optimal parameters
and, after --analyse:
    <exp>_hist_box<size>.png          increase of credibility / necessity per bin
    <exp>_credibility_intervals.txt   credibility interval of every parameter (+ t_c)
    <exp>_tipping_density_M<M>.png    M simulations at the MLE + empirical / EK / FP densities

Each stage checks its file first: a complete file is reloaded instead of
recomputed, and an incomplete file is resumed.
"""

import os

# Must be set BEFORE numpy is imported to take effect (also in the worker processes).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import json
from functools import lru_cache
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, gaussian_kde
from tqdm import tqdm

from constants import (RESULTS_DIR, OUTPUTS_DIR, t0, border, delta_t, params, bounds, intervals,
                       INIT_PARAMS, T_VALUES, FREEZE_THRESHOLD, PROFILE_THRESHOLD, NO_CUTOFF_PARAMS,
                       N_ENRICHED, Z_MAX, CI_LEVEL, NM_OPTIONS, LB_OPTIONS, penalty)
from utils import b, MLE, profile_point, credibility_interval, proba_tipping_threshold, X_traj, all_params
from likelihoods import LIKELIHOODS
from fp_solver import proba_tip_before_fp, log_survival_fp, solve_from_t0
from plot_functions import (plot_profiles, plot_profiles_matrix, plot_poss_nec, plot_evol_params,
                            plot_histograms, plot_tipping_time_density, plot_compare_possTip,
                            plot_compare_marginals)


EXPERIMENTS = ["Baseline", "valid_chi", "valid_MC"]            # among "Baseline", "Widened", "FP_transition", "valid_chi", "valid_MC"
MATRIX_PLOT = False                  # 5x5 matrix of 2D marginals instead of one row of 1D marginals
COMPARED = ("valid_chi", "valid_MC")   # experiments compared in results/outputs/
BOX_SIZES = [5]                      # years per bin of the histograms


optimizer = "Nelder-Mead"
optim_options = NM_OPTIONS


# =============================================================================
# Parallelization
# =============================================================================

def get_allocated_cpus():
    """CPUs allocated to the container (cgroup quota, 30 on Onyxia), else affinity or CPU count."""
    # cgroup v2
    if os.path.exists("/sys/fs/cgroup/cpu.max"):
        try:
            with open("/sys/fs/cgroup/cpu.max") as f:
                val = f.read().split()
                if val[0] != "max":
                    return int(int(val[0]) / int(val[1]))
        except Exception:
            pass
    # cgroup v1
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
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)


def n_workers():
    return max(1, get_allocated_cpus() - 2)


def run_pool(queue, submit, on_result, max_workers):
    """Run the jobs of `queue` (a deque) on a process pool, at most max_workers at a time.
    submit(ex, job) returns a future, or None to skip the job; on_result(result) is
    called in the main process as soon as a job is done, before new jobs are submitted."""
    running = set()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:

        def _submit_more():
            while queue and len(running) < max_workers:
                fut = submit(ex, queue.popleft())
                if fut is not None:
                    running.add(fut)

        _submit_more()
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            running.difference_update(done)
            for fut in done:
                on_result(fut.result())
            _submit_more()


# =============================================================================
# Files
# =============================================================================

def experiment_paths(exp_name):
    d = RESULTS_DIR / exp_name
    p = lambda suffix: str(d / f"{exp_name}_{suffix}")
    return {
        "dir": d,
        "mle": p("mle.json"),
        "profiles": p("marginal_profiles.txt"),
        "poss_nec": p("poss_nec.txt"),
        "fig_marg": p("marg.png"),
        "fig_poss": p("possTip.png"),
        "fig_evol": p("evol_params.png"),
        "cache_2d": p("marg_2d.npz"),
        "ci": p("credibility_intervals.txt"),
        "fig_hist": lambda box: p(f"hist_box{box:g}.png"),
        "fig_density": lambda M: p(f"tipping_density_M{M}.png"),
    }


def experiment_is_complete(exp_name):
    paths = experiment_paths(exp_name)
    return all(os.path.exists(paths[k]) for k in ("mle", "profiles", "poss_nec"))


def atomic_write(path, text):
    """Write to a temporary file then rename: the file is either complete or absent."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def load_mle(exp_name):
    with open(experiment_paths(exp_name)["mle"]) as f:
        return json.load(f)


def load_profiles(exp_name):
    """(profiles, grids) of a finished experiment, two dicts indexed by parameter name."""
    grids = {p: [] for p in params}
    profiles = {p: [] for p in params}
    with open(experiment_paths(exp_name)["profiles"]) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p, x, y = line.split()
            grids[p].append(float(x))
            profiles[p].append(float(y))
    order = {p: np.argsort(grids[p]) for p in params}
    grids = {p: np.asarray(grids[p])[order[p]] for p in params}
    profiles = {p: np.asarray(profiles[p])[order[p]] for p in params}
    return profiles, grids


def load_poss_nec(exp_name):
    """Dict: T, poss, nec, <param>, nec_<param>, marg_<param> of a finished experiment."""
    data = np.loadtxt(experiment_paths(exp_name)["poss_nec"], comments="#", ndmin=2)
    cols = ["T", "poss", "nec"] + params + [f"nec_{p}" for p in params] + [f"marg_{p}" for p in params]
    return {c: data[:, k] for k, c in enumerate(cols)}


# =============================================================================
# 1) MLE
# =============================================================================

def get_mle(exp_name, likelihood, path, init_params):
    if os.path.exists(path):
        d = load_mle(exp_name)
        print(f"[{exp_name}] MLE loaded from {path}")
        return d["max_loglik_global"], d["best_params"], d["other_params"]

    print(f"[{exp_name}] Running MLE...")
    max_loglik_global, best_params, other_params = MLE(likelihood, params, init_params)
    d = {
        "max_loglik_global": float(max_loglik_global),
        "best_params": {k: float(v) for k, v in best_params.items()},
        "other_params": {k: float(v) for k, v in other_params.items()},
    }
    atomic_write(path, json.dumps(d, indent=2))
    return d["max_loglik_global"], d["best_params"], d["other_params"]


# =============================================================================
# 2) Marginal possibility profiles
# =============================================================================

PROFILES_HEADER = "# param\tvalue\tmarginal_possibility\n"


def _profile_point_worker(args):
    """One point of a marginal possibility function: fix `target_param` = val and
    maximise over the 4 other parameters, starting from x0 (else from the MLE)."""
    exp_name, target_param, i, val, best_params, max_loglik_global, x0 = args
    other_params = [p for p in params if p != target_param]
    other_bounds = [bounds[p] for p in other_params]
    other_inits = x0 if x0 is not None else [best_params[p] for p in other_params]

    res = profile_point(LIKELIHOODS[exp_name], params.index(target_param), val,
                        other_bounds, other_inits, options=optim_options)
    return target_param, i, float(np.exp(-res.fun - max_loglik_global)), [float(v) for v in res.x]


def profile_grids(best_params):
    """Same grids as in `marg`: intervals[p] plus the MLE value."""
    return {p: np.unique(np.append(intervals[p], best_params[p])) for p in params}


def _resume_profiles(path, grids, profiles, done):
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
    """Marginal possibility profiles, computed outward from the MLE.

    Each profile is computed on both sides of the MLE, nearest points first.
    On each side, as soon as a point is below PROFILE_THRESHOLD, the points
    farther out are not computed and get the value 0 (unimodal profiles)."""
    grids = profile_grids(best_params)
    profiles = {p: np.zeros(len(grids[p])) for p in params}
    done = {p: np.zeros(len(grids[p]), dtype=bool) for p in params}

    _resume_profiles(path, grids, profiles, done)

    i_mle = {p: int(np.argmin(np.abs(grids[p] - best_params[p]))) for p in params}
    # stop[(p, side)]: distance (in grid steps from the MLE) of the nearest point
    # below the threshold on that side; points farther out are skipped.
    stop = {(p, s): np.inf for p in params for s in (-1, 1)}

    def _side_dist(p, i):
        d = int(i) - i_mle[p]
        return (1 if d > 0 else -1), abs(d)

    def _update_stop(p, i, value):
        if p in NO_CUTOFF_PARAMS:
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
        max_workers = n_workers()
        print(f"[{exp_name}] Computing up to {len(queue)} profile points on {max_workers} "
              f"parallel worker processes (cut-off below {PROFILE_THRESHOLD})...")
        pbar = tqdm(total=len(queue), desc=f"{exp_name}: marginal profiles")

        with open(path, "a") as f:

            def _submit(ex, job):
                p, i = job
                if not _needed(p, i):  # beyond the cut-off: stays 0
                    pbar.update(1)
                    return None
                return ex.submit(_profile_point_worker,
                                 (exp_name, p, i, grids[p][i], best_params, max_loglik_global, _x0(p, i)))

            def _on_result(result):
                p, i, value, x_opt = result
                profiles[p][i] = value
                known[p][i] = x_opt
                _update_stop(p, i, value)
                f.write(f"{p}\t{grids[p][i]:.8e}\t{value:.8e}\n")
                f.flush()
                pbar.update(1)

            run_pool(queue, _submit, _on_result, max_workers)
        pbar.close()

    # Everything beyond the cut-off is 0 (including points that were already
    # running when the cut-off was found), so the result does not depend on timing.
    for p in params:
        for i in range(len(grids[p])):
            if not _needed(p, i) and _side_dist(p, i)[1] > stop[(p, _side_dist(p, i)[0])]:
                profiles[p][i] = 0.0

    # final, ordered version of the file (skipped points written as 0)
    lines = [PROFILES_HEADER.rstrip("\n")]
    for p in params:
        for x, y in zip(grids[p], profiles[p]):
            lines.append(f"{p}\t{float(x):.8e}\t{float(y):.8e}")
    atomic_write(path, "\n".join(lines) + "\n")
    return profiles, grids


# =============================================================================
# 2') Joint marginal possibilities of every pair of parameters (matrix plot)
# =============================================================================

def enriched_intervals(best_params):
    """N_ENRICHED points per parameter, dense around the MLE and sparse in the tails."""
    u = np.linspace(norm.cdf(-Z_MAX), norm.cdf(Z_MAX), N_ENRICHED)
    z = norm.ppf(u) / Z_MAX   # in [-1, 1], exactly 0 in the middle
    out = {}
    for p in params:
        lo, hi, m = float(np.min(intervals[p])), float(np.max(intervals[p])), float(best_params[p])
        out[p] = np.where(z < 0, m + z * (m - lo), m + z * (hi - m))
    return out


def _joint_profile_row_worker(args):
    """One row of the joint marginal possibility of the pair (ia, ib):
    parameter `ia` is fixed at `val_a`, parameter `ib` runs over `vals_b`
    and the 3 other parameters are maximised.

    The row is swept outward from j0 (the point nearest the MLE of `ib`), each
    point starting from the optimum of its neighbour. On each side the sweep stops
    once the value is below `stop_below` AND decreasing (we are past the ridge):
    the points farther out keep the value 0."""
    (exp_name, max_loglik_global, ia, val_a, ib, vals_b, j0, todo,
     free_idx, free_bounds, x_init, stop_below, pair, row) = args
    likelihood = LIKELIHOODS[exp_name]

    def solve(val_b, x0):
        def obj(free):
            theta = np.empty(len(params))
            theta[free_idx] = free
            theta[ia] = val_a
            theta[ib] = val_b
            return likelihood(list(theta))

        res = minimize(obj, x0, method=optimizer, bounds=free_bounds, options=optim_options)
        return float(np.exp(-res.fun - max_loglik_global)), np.asarray(res.x, float)

    out = np.zeros(len(vals_b))
    x_j0 = np.asarray(x_init, float)
    for start, step in ((j0, 1), (j0 - 1, -1)):
        x0, prev, j = x_j0, None, start
        while 0 <= j < len(vals_b):
            if todo[j]:
                val, x_opt = solve(vals_b[j], x0)
                out[j] = val
                x0 = x_opt
                if j == j0:
                    x_j0 = x_opt
                if j != j0 and val < stop_below and prev is not None and val <= prev:
                    break
                prev = val
            j += step
    return pair, row, out


def get_joint_profiles(exp_name, profiles, grids, estimates, max_loglik_global, cache_path,
                       axis2d, levels=(0.2, 0.5, 0.9)):
    """Joint marginal possibility Z2d[(a, b)] (a < b) of every pair of parameters on the
    grids axis2d, the 3 other parameters being maximised. A grid point where a 1D
    marginal is below half the lowest level is not computed (the joint marginal is
    lower). Every finished pair is saved to the .npz checkpoint `cache_path`."""
    n_params = len(params)
    prune = 0.5 * min(levels)
    marg1d = {k: (lambda v, k=k: np.interp(v, grids[k], profiles[k])) for k in params}
    pairs = [(a, b) for a in range(n_params) for b in range(a + 1, n_params)]
    pname = lambda a, b: f"{params[a]}__{params[b]}"

    Z2d = {}
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as d:
                # the 2D grids and the pruning come from the 1D profiles: if those changed, recompute
                same_mle = ("max_loglik_global" in d.files
                            and np.isclose(float(d["max_loglik_global"]), max_loglik_global)
                            and all(f"profile__{k}" in d.files
                                    and d[f"profile__{k}"].shape == np.shape(profiles[k])
                                    and np.allclose(d[f"profile__{k}"], profiles[k])
                                    for k in params))
                for a, b in pairs:
                    n = pname(a, b)
                    if (same_mle and f"{n}__Z" in d.files
                            and d[f"{n}__xa"].shape == axis2d[params[a]].shape
                            and d[f"{n}__xb"].shape == axis2d[params[b]].shape
                            and np.allclose(d[f"{n}__xa"], axis2d[params[a]])
                            and np.allclose(d[f"{n}__xb"], axis2d[params[b]])):
                        Z2d[(a, b)] = np.array(d[f"{n}__Z"])
        except Exception as e:
            print(f"Could not read {cache_path} ({e}): 2D marginals recomputed.")
            Z2d = {}

    def _save_cache():
        d = {"max_loglik_global": np.array(max_loglik_global)}
        for k in params:
            d[f"profile__{k}"] = np.asarray(profiles[k], float)
        for (a, b), Z in Z2d.items():
            n = pname(a, b)
            d[f"{n}__xa"], d[f"{n}__xb"], d[f"{n}__Z"] = axis2d[params[a]], axis2d[params[b]], Z
        tmp = cache_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **d)
        os.replace(tmp, cache_path)

    todo_pairs = [pq for pq in pairs if pq not in Z2d]
    if not todo_pairs:
        print(f"2D marginals loaded from {cache_path}")
        return Z2d

    tasks, remaining, partial = deque(), {}, {}
    for a, b in todo_pairs:
        ka, kb = params[a], params[b]
        xa, xb = axis2d[ka], axis2d[kb]
        free = [i for i in range(n_params) if i not in (a, b)]
        free_bounds = [tuple(bounds[params[i]]) for i in free]
        x_init = [estimates[params[i]] for i in free]
        todo_b = marg1d[kb](xb) >= prune
        j0 = int(np.argmin(np.abs(xb - estimates[kb])))
        partial[(a, b)] = np.zeros((len(xa), len(xb)))
        rows = [i for i in range(len(xa)) if marg1d[ka](xa[i]) >= prune]
        remaining[(a, b)] = len(rows)
        for i in rows:
            tasks.append((exp_name, max_loglik_global, a, float(xa[i]), b, xb, j0, todo_b,
                          free, free_bounds, x_init, prune, (a, b), i))
        if not rows:
            Z2d[(a, b)] = partial.pop((a, b))

    max_workers = n_workers()
    print(f"Computing 2D marginals: {len(todo_pairs)} pairs, {len(tasks)} rows of up to "
          f"{max(len(v) for v in axis2d.values())} points on {max_workers} worker processes "
          f"(checkpoint: {cache_path})")
    pbar = tqdm(total=len(tasks), desc="2D marginals")

    def _on_result(result):
        pair, row, out = result
        partial[pair][row] = out
        remaining[pair] -= 1
        if remaining[pair] == 0:
            Z2d[pair] = partial.pop(pair)
            _save_cache()
        pbar.update(1)

    run_pool(tasks, lambda ex, args: ex.submit(_joint_profile_row_worker, args), _on_result, max_workers)
    pbar.close()
    _save_cache()
    return Z2d


# =============================================================================
# 3) Possibility / necessity of tipping before T
# =============================================================================

@lru_cache(maxsize=20000)
def _cached_posterior(exp_name, theta_key, max_loglik_global):
    return float(np.exp(-LIKELIHOODS[exp_name](theta_key) - max_loglik_global))


def _posterior(theta, max_loglik_global, exp_name, round_dp=6):
    """posterior(theta) = exp(-likelihood(theta) - max_loglik_global), cached. Rounding
    theta is safe because the searches use derivative-free Nelder-Mead; the experiment
    name is part of the key so that the caches of different likelihoods never mix."""
    theta_key = tuple(round(float(v), round_dp) for v in theta)
    return _cached_posterior(exp_name, theta_key, max_loglik_global)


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

    res = minimize(objective, x0=values, method=optimizer, bounds=b(params), options=optim_options)
    return {"possibility": -res.fun, "best_theta_5d": res.x, "optimizer": res}


def necessity_tipping_before(T, values, max_loglik_global, exp_name):
    """Necessity = 1 - Possibility(contrary event), the supremum being searched in log scale."""
    likelihood = LIKELIHOODS[exp_name]

    def log_objective(theta):
        log_post = -likelihood(theta) - max_loglik_global
        return -(log_post + log_survival_fp(theta, T, t0))

    res = minimize(log_objective, x0=values, method=optimizer, bounds=b(params), options=optim_options)
    max_poss_contrary = float(np.exp(-res.fun))
    return {"necessity": 1.0 - max_poss_contrary, "best_theta_5d": res.x}


KINDS = ("possibility", "necessity")
SEARCHES = {"possibility": possibility_tipping_before, "necessity": necessity_tipping_before}


def _poss_nec_worker(args):
    i, kind, T, values, max_loglik_global, exp_name = args
    return i, kind, SEARCHES[kind](T, values, max_loglik_global, exp_name)


N_COLS = 3 + 3 * len(params)  # T, poss, nec, theta_poss (5), theta_nec (5), marginals (5)
POSS_NEC_HEADER = (
    "# T\tpossibility\tnecessity\t"
    + "\t".join(params) + "\t"
    + "\t".join(f"nec_{p}" for p in params) + "\t"
    + "\t".join(f"marg_{p}" for p in params) + "\n"
)


def _format_row(T, poss, nec, theta_poss, theta_nec, profiles, grids):
    margs = [np.interp(theta_poss[k], grids[p], profiles[p]) for k, p in enumerate(params)]
    return "\t".join(f"{float(v):.8e}" for v in [T, poss, nec, *theta_poss, *theta_nec, *margs]) + "\n"


def _resume_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt, opt_nec):
    """Fill the arrays from the checkpoint file; returns the number of rows already computed."""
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


def compute_poss_nec(exp_name, path, T_values, values, max_loglik_global, profiles, grids):
    """Possibility / necessity on the T grid, in increasing T.

    As soon as a quantity reaches FREEZE_THRESHOLD at some T, it is no longer
    computed for larger T: its value and optimal theta are copied from that T
    (they are still written to the file, one row per T)."""
    N_pts = len(T_values)
    poss_values = np.zeros_like(T_values)
    nec_values = np.zeros_like(T_values)
    opt = {p: np.zeros_like(T_values) for p in params}
    opt_nec = {p: np.zeros_like(T_values) for p in params}

    start_idx = _resume_poss_nec(exp_name, path, T_values, poss_values, nec_values, opt, opt_nec)

    # frozen[kind]: the result reused for every larger T (None = not frozen yet)
    # stop[kind]:   smallest index known to be >= threshold (no job submitted beyond it)
    frozen = {k: None for k in KINDS}
    stop = {k: N_pts for k in KINDS}
    for j in range(start_idx):  # resume: rebuild the frozen state from the file
        for kind, vals, theta in (("possibility", poss_values, opt), ("necessity", nec_values, opt_nec)):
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

    max_workers = n_workers()
    print(f"[{exp_name}] Computing up to {len(pending)} T points x 2 "
          f"on {max_workers} parallel worker processes (freeze at {FREEZE_THRESHOLD})...")

    results = {k: {} for k in KINDS}
    next_to_write = [start_idx]
    pbar = tqdm(total=len(pending), desc=f"{exp_name}: possibility & necessity")

    def _get(kind, i):
        return frozen[kind] if frozen[kind] is not None else results[kind].get(i)

    def _flush_ready():
        """Write the rows in T order, as soon as both quantities are known."""
        while next_to_write[0] < N_pts:
            i = next_to_write[0]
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
            next_to_write[0] += 1
            pbar.update(1)

    def _submit(ex, job):
        i, kind = job
        if i > stop[kind]:  # already known to be frozen at this T
            return None
        return ex.submit(_poss_nec_worker, (i, kind, T_values[i], _x0(kind, i), max_loglik_global, exp_name))

    def _on_result(result):
        i, kind, payload = result
        results[kind][i] = payload
        known[kind][i] = [float(v) for v in payload["best_theta_5d"]]
        if payload[kind] >= FREEZE_THRESHOLD:
            stop[kind] = min(stop[kind], i)
        _flush_ready()

    _flush_ready()  # rows already frozen at resume
    run_pool(deque((i, kind) for i in pending for kind in KINDS), _submit, _on_result, max_workers)
    _flush_ready()
    pbar.close()
    return poss_values, nec_values, opt, opt_nec


# =============================================================================
# One experiment
# =============================================================================

def profiles_are_valid(profiles):
    """A valid 1D marginal possibility reaches ~1 at the MLE (the MLE is a grid point)."""
    bad = [k for k in params if np.nanmax(np.asarray(profiles[k], float)) < 0.5]
    if bad:
        print(f"WARNING: the 1D marginal(s) of {bad} never exceed 0.5 (max should be ~1 at "
              f"the MLE). Check the marginal profiles file.")
    return not bad


def run_experiment(exp_name):
    likelihood = LIKELIHOODS[exp_name]
    paths = experiment_paths(exp_name)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    # 1) MLE
    init_params = INIT_PARAMS.get(exp_name, INIT_PARAMS[penalty]["Baseline"])
    max_loglik_global, best_params, other_params = get_mle(exp_name, likelihood, paths["mle"], init_params)

    # 2) Marginal possibility profiles
    profiles, grids = get_profiles(exp_name, max_loglik_global, best_params, paths["profiles"])
    if MATRIX_PLOT and profiles_are_valid(profiles):
        axis2d = enriched_intervals(best_params)
        Z2d = get_joint_profiles(exp_name, profiles, grids, best_params, max_loglik_global,
                                 paths["cache_2d"], axis2d)
        plot_profiles_matrix(profiles, best_params, paths["fig_marg"], grids, axis2d, Z2d)
    else:
        plot_profiles(profiles, best_params, paths["fig_marg"], grids=grids)
    print("Marginals computed")

    all_params = {**best_params, **other_params}
    t_c = all_params["t_c"]
    print(f"[{exp_name}] t_c value = {t_c}")
    values = [all_params[p] for p in params]

    # 3) Possibility / necessity
    poss_values, nec_values, opt, opt_nec = compute_poss_nec(exp_name, paths["poss_nec"], T_VALUES, values, max_loglik_global, profiles, grids)

    # 4) Plots
    plot_poss_nec(exp_name, T_VALUES, poss_values, nec_values, t_c, paths["fig_poss"])
    plot_evol_params(exp_name, T_VALUES, opt, profiles, grids, t_c, paths["fig_evol"])


# =============================================================================
# Post-processing of finished experiments
# =============================================================================

def write_credibility_intervals(exp_name, level=CI_LEVEL):
    profiles, grids = load_profiles(exp_name)
    best = load_mle(exp_name)["best_params"]

    rows = []
    for p in params:
        lo, up, lo_t, up_t = credibility_interval(grids[p], profiles[p], level)
        rows.append((p, best[p], lo, up, lo_t, up_t))

    _, tau_mle, lo, up, lo_t, up_t = rows[params.index("tau")]
    rows.append(("t_c", tau_mle + t0, lo + t0, up + t0, lo_t, up_t))

    path = experiment_paths(exp_name)["ci"]
    with open(path, "w") as f:
        f.write(f"# {exp_name}: {level:.0%} credibility intervals "
                f"(alpha-cut of the marginal possibility at {1 - level:.2f})\n")
        f.write(f"# t_c = tau + {t0:g}\n")
        f.write("# '*' = the possibility is still above the threshold at the edge of the grid:\n")
        f.write("#       the true bound lies beyond the grid (widen intervals[p] in constants.py)\n")
        f.write("# param\tMLE\tlower\tupper\n")
        for p, mle, lo, up, lo_t, up_t in rows:
            f.write(f"{p}\t{mle:.6g}\t{lo:.6g}{'*' if lo_t else ''}\t{up:.6g}{'*' if up_t else ''}\n")
    return path


def tipping_time_densities(exp_name, M=1000, n_draw=50, seed=0, t_end=2500.0):
    """M trajectories at the MLE of `exp_name` (X_traj, absorbed at `border`), starting at
    t0 from X0 ~ N(mu, 1) like the FP solver, and three densities of the tipping time:
    empirical (KDE, scaled by the fraction of paths that tipped before t_end, like the FP
    density), Eyring-Kramers and Fokker-Planck."""
    if seed is not None:
        np.random.seed(seed)

    best = load_mle(exp_name)["best_params"]
    theta = [best[p] for p in params]
    traj_params = all_params(theta)
    a, m, lambda0, tau, t_c = (traj_params[k] for k in ("a", "m", "lambda0", "tau", "t_c"))
    scale = (tau / (a * abs(lambda0))) ** (1.0 / 3.0)
    t_star_MLE = t_c + 2.33811 * scale - (1.0 / border) * scale

    tips, drawn = [], []
    for j in range(M):
        X0 = best["mu"] + np.random.normal(0, 1)
        res = X_traj(traj_params, X0, border, t_start=t0, t_end=t_end, delta_t=delta_t)
        if res["tipped"]:
            tips.append(res["tip"])
        if j < n_draw:
            drawn.append(res["X"])
    tips = np.asarray(tips)

    t_hi = max(t_star_MLE, np.quantile(tips, 0.995) if tips.size else t_c) + 15.0
    t_hi = min(t_hi, t_end)
    t_grid = np.linspace(t0, t_hi, 2000)

    sol = solve_from_t0(theta, t0, t_hi)
    lam_t = np.where(t_grid < t0, lambda0, lambda0 * (1.0 - (t_grid - t0) / tau))
    root = np.where(lam_t < 0, np.sqrt(np.abs(lam_t) / a), np.nan)

    print(f"[{exp_name}] {tips.size}/{M} paths tipped before {t_end:g}; "
          f"mean tipping time {tips.mean() if tips.size else np.nan:.2f}, "
          f"t_c = {t_c:.2f}, t*_MLE = {t_star_MLE:.2f}")
    return {
        "M": M, "drawn": drawn, "t_grid": t_grid, "t_c": t_c,
        "stable": m + root, "unstable": m - root,
        "emp": gaussian_kde(tips)(t_grid) * (tips.size / M) if tips.size > 1 else None,
        "ek": proba_tipping_threshold(t_hi, best, work_density=True)["density"](t_grid),
        "fp_t": sol.t, "fp_f": sol.f,
    }


def analyse_experiment(exp_name, M=1000):
    if not experiment_is_complete(exp_name):
        print(f"[{exp_name}] files missing, skipped.")
        return
    paths = experiment_paths(exp_name)
    t_c = load_mle(exp_name)["best_params"]["tau"] + t0
    d = load_poss_nec(exp_name)
    for box in BOX_SIZES:
        plot_histograms(exp_name, d["T"], d["poss"], d["nec"], box, paths["fig_hist"](box), t_c)
    print(f"[{exp_name}] wrote {write_credibility_intervals(exp_name)}")
    plot_tipping_time_density(exp_name, tipping_time_densities(exp_name, M=M), paths["fig_density"](M))


COMPARE_LINESTYLES = ("-", ":", "--", "-.")          # one per compared experiment
COMPARE_MLE_COLORS = ("black", "grey", "dimgrey", "silver")


def compare_experiments(exp_names=COMPARED):
    """Possibility / necessity and marginals of several experiments superposed on the same
    figures. Every experiment must be finished: a missing one is an error, not skipped,
    so that a comparison figure never silently shows a single experiment."""
    exp_names = list(dict.fromkeys(exp_names))
    if len(exp_names) < 2:
        raise ValueError(f"A comparison needs at least 2 experiments, got {exp_names}.")
    if len(exp_names) > len(COMPARE_LINESTYLES):
        raise ValueError(f"At most {len(COMPARE_LINESTYLES)} experiments can be compared, got {exp_names}.")
    missing = [e for e in exp_names if not experiment_is_complete(e)]
    if missing:
        raise RuntimeError(f"Cannot compare {exp_names}: {missing} not finished "
                           f"(expected in {[str(experiment_paths(e)['dir']) for e in missing]}).")

    n = len(exp_names)
    linestyles = COMPARE_LINESTYLES[:n]
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    name = "_vs_".join(exp_names)

    curves, margs = [], []
    for exp_name, ls in zip(exp_names, linestyles):
        d = load_poss_nec(exp_name)
        best = load_mle(exp_name)["best_params"]
        curves.append((exp_name, ls, d["T"], d["poss"], d["nec"], best["tau"] + t0))
        margs.append((exp_name, *load_profiles(exp_name), best))

    poss_path = str(OUTPUTS_DIR / f"{name}_possTip.png")
    marg_path = str(OUTPUTS_DIR / f"{name}_marginals.png")
    plot_compare_possTip(curves, poss_path)
    plot_compare_marginals(margs, marg_path, linestyles=linestyles,
                           mle_colors=COMPARE_MLE_COLORS[:n],
                           text_heights=tuple(np.linspace(0.4, 0.9, n)))
    print(f"Comparison written: {poss_path}, {marg_path}")


if __name__ == "__main__":
    # Everything with side effects stays behind this guard: worker processes
    # re-import this file and must only pick up the definitions above.
    args = sys.argv[1:]
    analyse = "--analyse" in args
    unknown_flags = [a for a in args if a.startswith("--") and a != "--analyse"]
    names = [a for a in args if not a.startswith("--")]
    if unknown_flags:
        sys.exit(f"Unknown option(s) {unknown_flags}; the only option is --analyse.")

    # experiments to run: the given ones, else EXPERIMENTS; with --analyse, also those
    # compared (the given ones if there are at least 2, else COMPARED)
    to_run = names or list(EXPERIMENTS)
    compared = (names if len(names) >= 2 else list(COMPARED)) if analyse else []
    to_run = list(dict.fromkeys(to_run + compared))   # unique, order kept

    # check the names before hours of computation, not after
    unknown = [e for e in to_run if e not in LIKELIHOODS]
    if unknown:
        sys.exit(f"Unknown experiment(s) {unknown}; available: {list(LIKELIHOODS)}.")

    for exp_name in to_run:
        run_experiment(exp_name)   # reloads every finished stage, computes only what is missing

    if analyse:
        for exp_name in to_run:
            analyse_experiment(exp_name)
        compare_experiments(compared)