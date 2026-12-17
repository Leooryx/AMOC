"""
Calibrate gamma by simulating trajectories under theta_hat(gamma) and
comparing summary statistics to the real series.

For every gamma in GAMMA_GRID:
  1. find theta_hat(gamma) = argmax_theta widened(theta, gamma=gamma)
  2. simulate NUM_SAMPLES trajectories under theta_hat(gamma) (utils.X_traj), from start_year to T_END
  3. drop trajectories that tipped before T_END (and count how many)
  4. for every surviving trajectory compute:
       - beta0, beta1 of X(t) = beta0 + beta1 * t * 1{t > t0}
       - lag-1 and lag-12 cross-correlation with the real series
       - mean / std after t0, variance of the increments, skewness, 5% quantile,
         Wasserstein distance to the real data after t0
  5. print, for this gamma, the mean and 95% interval of each statistic,
     and whether the value of the real series falls inside it

Assumptions:
  - X0 (the starting point of every simulated trajectory) = full_data[0],
    the first observed value, at start_year.
  - "lag-k autocorrelation between the sample and the true data" is read as
    the cross-correlation corr(sample[k:], true_data[:-k]).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import skew, wasserstein_distance

from constants import RESULTS_DIR, start_year, t0, delta_t, border, full_data, full_time_seq, params, INIT_PARAMS, NM_OPTIONS
from utils import b, X_traj, theta_to_traj_params
from likelihoods import widened


GAMMA_GRID = [40000, 50000, 6000]
T_END = 2020.0         # horizon simulated for the calibration check
X0 = full_data[0]      # trajectories start from the first observed value, at start_year
NUM_SAMPLES = 5000     # start small to check everything works

# statistic, compared to the real series
STATISTICS = [("beta0", True), ("beta1", True), ("acf_lag1", True), ("acf_lag12", True),
              ("post1924_mean", True), ("post1924_std", True), ("diff_var", True),
              ("skewness", True), ("p05", True), ("w_dist", False)]  # Wasserstein is a distance TO real data


def mle_for_gamma(gamma_value):
    def neg_loglik(theta):
        return -widened(theta, params, gamma=gamma_value)

    res = minimize(neg_loglik, x0=INIT_PARAMS["Widened"], method="Nelder-Mead",
                   bounds=b(params), options=NM_OPTIONS)
    return res.x


def simulate_until(theta, seed, t_end=T_END):
    """One trajectory up to t_end, and whether it crossed the unstable state before t_end."""
    np.random.seed(seed)   # common random numbers: same noise path for a given sample index
    traj_params = theta_to_traj_params(theta)
    Xtraj = X_traj(traj_params, X0, border, t_end=t_end)["X"]

    time_grid = start_year + delta_t * np.arange(len(Xtraj))
    keep = time_grid <= t_end
    t_trunc = time_grid[keep]
    x_trunc = Xtraj[keep]

    lam = np.where(t_trunc < t0,
                   traj_params["lambda0"],
                   traj_params["lambda0"] * (1.0 - (t_trunc - t0) / traj_params["tau"]))
    barrier = traj_params["m"] - np.sqrt(np.maximum(-lam, 0.0) / traj_params["a"])
    tipped = bool(np.any(x_trunc <= barrier))

    return t_trunc, x_trunc, tipped


def regression_stats(t, x):
    indicator = (t > t0).astype(float)
    design = np.column_stack([np.ones_like(t), t * indicator])
    (beta0, beta1), *_ = np.linalg.lstsq(design, x, rcond=None)
    return beta0, beta1


def cross_corr(x, y, lag):
    n = min(len(x), len(y)) - lag
    return np.corrcoef(x[lag:lag + n], y[:n])[0, 1]


def summary_statistics(t, x, reference):
    """Statistics of the series x(t); the lagged correlations are computed with `reference`."""
    beta0, beta1 = regression_stats(t, x)
    n_overlap = min(len(x), len(reference))
    post1924 = x[t >= t0]
    return {"beta0": beta0, "beta1": beta1,
            "acf_lag1": cross_corr(x[:n_overlap], reference[:n_overlap], lag=1),
            "acf_lag12": cross_corr(x[:n_overlap], reference[:n_overlap], lag=12),
            "post1924_mean": post1924.mean(), "post1924_std": post1924.std(),
            "diff_var": np.var(np.diff(x)),
            "skewness": skew(x),
            "p05": np.percentile(x, 5)}


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return values.mean(), lo, hi


if __name__ == "__main__":

    keep = full_time_seq <= T_END
    t_real, x_real = full_time_seq[keep], full_data[keep]
    real_stats = summary_statistics(t_real, x_real, x_real)
    real_post1924 = x_real[t_real >= t0]
    print("stats on real data:", real_stats)

    rows = []
    for gamma_value in GAMMA_GRID:
        print(f"\n=== gamma = {gamma_value} ===")

        print("  fitting theta_hat(gamma)...")
        theta_hat = mle_for_gamma(gamma_value)
        print(f"  theta_hat = {dict(zip(params, np.round(theta_hat, 4)))}")

        samples = {name: [] for name, _ in STATISTICS}
        n_tipped = 0
        for i in range(NUM_SAMPLES):
            t_traj, x_traj, tipped = simulate_until(theta_hat, seed=i)
            if tipped:
                n_tipped += 1
                continue
            stats = summary_statistics(t_traj, x_traj, full_data)
            stats["w_dist"] = wasserstein_distance(x_traj[t_traj >= t0], real_post1924)
            for name, _ in STATISTICS:
                samples[name].append(stats[name])

        row = {"gamma": gamma_value, "n_tipped": n_tipped}
        for name, has_real_target in STATISTICS:
            mean, lo, hi = mean_ci(samples[name])
            row[f"{name}_mean"] = mean
            row[f"{name}_CI95"] = (round(lo, 4), round(hi, 4))
            if has_real_target:
                row[f"{name}_in_CI"] = bool(lo <= real_stats[name] <= hi)
        rows.append(row)

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("\n\n=== summary table ===")
    print(table.to_string(index=False))

    path = RESULTS_DIR / "gamma_calibration_table.csv"
    table.to_csv(path, index=False)
    print(f"\nsaved to {path}")
