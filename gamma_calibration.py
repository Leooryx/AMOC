"""
Calibrate gamma, the weight of the Bhattacharyya distance in the widened likelihood.

For every gamma in GAMMA_GRID:
  1. theta_hat(gamma) = argmax_theta widened(theta, gamma=gamma)
     (saved in results/gamma_calibration/theta_hat.json and reloaded on later runs)
  2. simulate NUM_SAMPLES trajectories under theta_hat(gamma) with utils.X_traj, on the time
     grid of the real data (start_year -> data_end_year, from the first observed value),
     with SUB Euler steps per month and one point kept per month
  3. drop the trajectories that crossed the unstable state before the end of the data
     (their fraction is the metric `tip_frac`)
  4. compute the METRICS of every surviving trajectory and compare them to the real series
Then the best gamma is selected automatically (select_gamma).

    python gamma_calibration.py
"""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import skew, wasserstein_distance

from constants import (RESULTS_DIR, start_year, t0, delta_t, border, full_data, full_time_seq,
                       data_end_year, n, params, INIT_PARAMS, NM_OPTIONS)
from utils import b, X_traj, all_params, lambda_t_formula
from likelihoods import widened


GAMMA_GRID = [40000, 50000, 60000, 70000, 80000, 90000, 100000]
NUM_SAMPLES = 1000     # trajectories per gamma
SUB = 10               # Euler steps per month (1 step per month biases the autocorrelation and variance)
X0 = full_data[0]      # trajectories start from the first observed value, at start_year

# Metrics and their goal:
#   "match": should be close to the value of the real series
#   "min" / "max": the smaller / larger the better (no real value to match)
METRICS = {
    "pre_mean":   "match",   # mean level before t0                          (mu)
    "pre_std":    "match",   # spread before t0                              (sigma2 / (2 alpha))
    "beta0":      "match",   # hinge regression x = beta0 + beta1 (t - t0)_+ : level at t0
    "beta1":      "match",   # slope after t0                                (ramp: tau, a)
    "post_std":   "match",   # spread around the trend after t0
    "acf_lag1":   "match",   # autocorrelation of the detrended series, 1 month   (alpha)
    "acf_lag12":  "match",   # same, 12 months
    "diff_var":   "match",   # variance of the monthly increments            (sigma2)
    "skewness":   "match",   # asymmetry due to the quadratic drift
    "p05":        "match",   # 5% quantile: lower tail, towards tipping
    "w_dist_post": "min",    # Wasserstein distance to the real series after t0
    "tip_frac":   "min",     # fraction of trajectories that tipped before the end of the data
}
# How the best gamma is chosen:
#   "closest": smallest mean |z| over the "match" metrics, z = (simulated mean - real) / simulated std
#   a metric name, e.g. "w_dist_post" or "acf_lag1": best value of that metric, according to its goal
SELECTION = "closest"

OUT_DIR = RESULTS_DIR / "gamma_calibration"
THETA_PATH = OUT_DIR / "theta_hat.json"
TABLE_PATH = OUT_DIR / "gamma_calibration_table.csv"

POST = full_time_seq >= t0
HINGE = np.column_stack([np.ones(n), np.maximum(full_time_seq - t0, 0.0)])


# =============================================================================
# theta_hat(gamma)
# =============================================================================

def theta_hat_for(gamma_value, cache):
    """argmax_theta widened(theta, gamma), computed once and saved in THETA_PATH."""
    key = str(gamma_value)
    if key not in cache:
        print("  fitting theta_hat(gamma)...")
        res = minimize(lambda theta: -widened(theta, params, gamma=gamma_value),
                       x0=INIT_PARAMS["Widened"], method="Nelder-Mead",
                       bounds=b(params), options=NM_OPTIONS)
        cache[key] = [float(v) for v in res.x]
        THETA_PATH.write_text(json.dumps(cache, indent=2))
    return cache[key]


# =============================================================================
# Simulation and statistics
# =============================================================================

def simulate(theta, seed):
    """One trajectory on the time grid of the real data, and whether it crossed the
    unstable state before the end of the data."""
    np.random.seed(seed)   # common random numbers: same noise for a given sample index
    p = all_params(theta)
    x = X_traj(p, X0, border, t_start=start_year, t_end=data_end_year,
               delta_t=delta_t / SUB)["X"][::SUB][:n]
    if len(x) < n:         # stopped at `border`
        return x, True
    lam = lambda_t_formula(full_time_seq, p["lambda0"], p["tau"])
    unstable = p["m"] - np.sqrt(np.maximum(-lam, 0.0) / p["a"])
    return x, bool(np.any(x <= unstable))


def acf(r, lag):
    return np.corrcoef(r[lag:], r[:-lag])[0, 1]


def statistics(x):
    """The "match" metrics of a series x on full_time_seq."""
    beta, *_ = np.linalg.lstsq(HINGE, x, rcond=None)
    resid = x - HINGE @ beta
    return {"pre_mean": x[~POST].mean(), "pre_std": x[~POST].std(),
            "beta0": beta[0], "beta1": beta[1], "post_std": resid[POST].std(),
            "acf_lag1": acf(resid, 1), "acf_lag12": acf(resid, 12),
            "diff_var": np.var(np.diff(x)), "skewness": skew(x), "p05": np.percentile(x, 5)}


def calibration_row(gamma_value, theta, real):
    """Mean, 95% interval, standardised distance to the real value (z) of every metric."""
    samples, n_tipped = [], 0
    for i in range(NUM_SAMPLES):
        x, tipped = simulate(theta, seed=i)
        if tipped:
            n_tipped += 1
            continue
        s = statistics(x)
        s["w_dist_post"] = wasserstein_distance(x[POST], full_data[POST])
        samples.append(s)
    if not samples:
        raise RuntimeError(f"gamma = {gamma_value}: every trajectory tipped before {data_end_year:.2f}")
    samples = pd.DataFrame(samples)

    row = {"gamma": gamma_value, **dict(zip(params, np.round(theta, 4))),
           "n_kept": len(samples), "tip_frac_mean": n_tipped / NUM_SAMPLES}
    for name, goal in METRICS.items():
        if name == "tip_frac":
            continue
        v = samples[name].to_numpy()
        row[f"{name}_mean"] = v.mean()
        if goal == "match":
            lo, hi = np.percentile(v, [2.5, 97.5])
            row[f"{name}_real"] = real[name]
            row[f"{name}_CI95"] = (round(lo, 4), round(hi, 4))
            row[f"{name}_in_CI"] = bool(lo <= real[name] <= hi)
            row[f"{name}_z"] = (v.mean() - real[name]) / v.std()
    return row


# =============================================================================
# Automatic selection
# =============================================================================

def selection_score(table, selection=SELECTION):
    """Score of every gamma, the smaller the better (see SELECTION)."""
    if selection == "closest":
        match = [f"{m}_z" for m, goal in METRICS.items() if goal == "match"]
        return table[match].abs().mean(axis=1)
    goal = METRICS[selection]
    if goal == "match":
        return table[f"{selection}_z"].abs()
    return table[f"{selection}_mean"] * (1.0 if goal == "min" else -1.0)


def select_gamma(table, selection=SELECTION):
    score = selection_score(table, selection)
    return table["gamma"].iloc[int(np.argmin(score.to_numpy()))], score


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(THETA_PATH.read_text()) if THETA_PATH.exists() else {}

    real = statistics(full_data)
    print("statistics of the real series:", {k: round(float(v), 4) for k, v in real.items()})

    rows = []
    for gamma_value in GAMMA_GRID:
        print(f"\n=== gamma = {gamma_value} ===")
        theta = theta_hat_for(gamma_value, cache)
        print(f"  theta_hat = {dict(zip(params, np.round(theta, 4)))}")
        rows.append(calibration_row(gamma_value, theta, real))
        print(f"  {rows[-1]['n_kept']}/{NUM_SAMPLES} trajectories kept")

    table = pd.DataFrame(rows)
    best, score = select_gamma(table)
    match = [m for m, goal in METRICS.items() if goal == "match"]
    table["mean_abs_z"] = table[[f"{m}_z" for m in match]].abs().mean(axis=1)
    table["n_in_CI"] = table[[f"{m}_in_CI" for m in match]].sum(axis=1)
    table["score"] = score

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("\n=== z = (simulated mean - real) / simulated std of the metrics to match ===")
    print(table[["gamma"] + [f"{m}_z" for m in match]].round(2).to_string(index=False))
    print(f"\n=== summary ({len(match)} metrics to match) ===")
    print(table[["gamma", "mean_abs_z", "n_in_CI", "w_dist_post_mean", "tip_frac_mean", "score"]]
          .round(4).to_string(index=False))
    print(f"\nselected gamma = {best}  (selection: {SELECTION})")

    table.to_csv(TABLE_PATH, index=False)
    print(f"saved {TABLE_PATH}")