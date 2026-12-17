"""Common functions: reparametrization of theta, Eyring-Kramers law, simulators and MLE."""

from functools import lru_cache, wraps

import numpy as np
from scipy.optimize import minimize
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from tqdm import tqdm

from constants import t0, delta_t, from_t0, bounds, intervals


np.random.seed(123)


# =============================================================================
# Other parameters from theta = (alpha, mu, sigma2, tau, a)  ->  (m, lambda0, t_c)
# =============================================================================

def b(params):
    """Convenience: return a list of (lo, hi) tuples for given keys, in order."""
    return [bounds[k] for k in params]


def m_formula(mu, alpha, a):
    return mu - alpha / (2*a)


def lambda0_formula(alpha, a):
    return - (alpha**2) / (4*a)


def lambda_t_formula(t, lambda0, tau, t0=t0):
    return lambda0 * (1 - (t - t0 >= 0) * (t - t0) / tau)


def all_params(theta):
    alpha, mu, sigma2, tau, a = theta
    return {"alpha": alpha, "mu": mu, "sigma2": sigma2, "tau": tau, "a": a,
            "lambda0": lambda0_formula(alpha, a), "m": m_formula(mu, alpha, a), "t_c": t0 + tau}


def exact_cache(function):
    """Cache of a function of theta. The key is the raw, unrounded theta, so a result is
    only reused for a call that is bit-for-bit identical (finite-difference steps are safe)."""
    cached = lru_cache(maxsize=8192)(function)

    @wraps(function)
    def wrapper(theta):
        return cached(tuple(float(v) for v in theta))
    return wrapper


# =============================================================================
# Eyring-Kramers law
# =============================================================================

def U(x, Lambda, A, m):
    return A*(x-m)**3/3 + Lambda * x


def U_2nd(x, A, m):
    return 2*A*(x-m)


def mean_tau_noise_EK(Lambda, sigma, A, m):
    """Eyring-Kramers law: average time before noise tipping"""
    x_minus = m - np.sqrt(np.abs(Lambda)/A)
    x_plus = m + np.sqrt(np.abs(Lambda)/A)
    potential_barrier = U(x_minus, Lambda, A, m) - U(x_plus, Lambda, A, m)
    numerator = 2*np.pi * np.exp(2*potential_barrier / sigma**2)
    denominator = np.sqrt(U_2nd(x_plus, A, m) * np.abs(U_2nd(x_minus, A, m)))
    return numerator / denominator


def density_tau_noise_easy(t, Lambda, sigma, a, m):
    mean = mean_tau_noise_EK(Lambda, sigma, a, m)
    return (1 / mean) * np.exp(-t / mean)


def proba_tipping_threshold(t, params, work_density=False):
    """Quasi-static Eyring-Kramers cdf (and density) of the tipping time"""
    alpha = params["alpha"]
    mu = params["mu"]
    sigma = params["sigma2"]**0.5
    tau = params["tau"]
    a = params["a"]
    m = m_formula(mu, alpha, a)
    lambda0 = lambda0_formula(alpha, a)
    t_c = tau + t0

    max_relative_time = int(min(t - t0, tau) + 1)
    time_seq = from_t0[from_t0 <= t0 + max_relative_time]

    lambda_grid = [lambda_t_formula(s, lambda0, tau) for s in time_seq]
    tau_grid = np.array([mean_tau_noise_EK(lam, sigma, a, m) for lam in lambda_grid])
    hazard_grid = 1 / tau_grid
    cumhaz = cumulative_trapezoid(hazard_grid, time_seq, initial=0)
    survival = np.exp(-cumhaz)

    cdf = 1 - survival
    cdf[time_seq >= t_c] = 1.0
    cdf_base = interp1d(time_seq, cdf, bounds_error=False, fill_value=(0.0, 1.0))

    def cdf_interp(t):
        t = np.asarray(t)
        return np.where(t >= t_c, 1.0, cdf_base(t))

    output = {"cdf": cdf_interp}

    if work_density:
        density = hazard_grid * survival
        density /= np.trapezoid(density, time_seq)
        density_base = interp1d(time_seq, density, bounds_error=False, fill_value=(0.0, 0.0))

        def density_interp(t):
            t = np.asarray(t)
            return np.where(t >= t_c, 0.0, density_base(t))

        output["density"] = density_interp
    return output


# =============================================================================
# Simulators (Euler-Maruyama)
# =============================================================================

def S_onestep(sigma, lambda_val, m, a, Xt):
    dWt = np.random.normal(0, 1)
    Xt_plus_1 = Xt - a*(Xt - m)**2 * delta_t - lambda_val * delta_t + sigma * np.sqrt(delta_t) * dWt
    return Xt_plus_1


def X_traj(params, x0, border, t_start=1870.0, t_end=2500.0, delta_t=1.0 / 12.0):
    """Simulate a trajectory and record when X crosses below `border`."""
    sigma = params["sigma2"] ** 0.5
    tau = params["tau"]
    a = params["a"]
    lambda0 = params["lambda0"]
    m = params["m"]
    t_c = params["t_c"]

    t = t_start
    x = x0
    xtraj = [x]
    tip_time = None

    while t < t_end:
        if t < t0:
            current_lambda = lambda0
        else:
            current_lambda = lambda0 * (1.0 - (t - t0) / tau)

        x = S_onestep(sigma=sigma, lambda_val=current_lambda, m=m, a=a, Xt=x)
        t += delta_t
        xtraj.append(x)

        if x <= border:
            tip_time = t
            break

    tipped = tip_time is not None
    return {
        "tipped": tipped,
        "tip": tip_time,
        "X": np.array(xtraj),
        "tip_bef_t_c": bool(tipped and tip_time < t_c),
    }


def simulate_trajectory(params, X0, t_start=1870, T_max=2080, dt=0.01):
    """Simulates the stochastic process and identifies tipping behaviors,
    accounting for rebounds that lead to either noise or bifurcation tipping."""
    a = params["a"]
    m = params["m"]
    lambda0 = params["lambda0"]
    tau = params["tau"]
    sigma = np.sqrt(params["sigma2"])

    t_c = t0 + tau
    max_steps = int((T_max - t_start) / dt)

    X = np.zeros(max_steps)
    X[0] = X0
    dW = np.random.normal(0, 1, max_steps)

    # state tracking
    FPT = False
    rebound = False
    is_below = False
    classification_done = False

    # final outcome flags
    bifurcation_tip = False
    noise_tip_before_tc = False

    for i in range(max_steps - 1):
        t = t_start + i * dt

        if t < t0:
            lam_t = lambda0
        else:
            lam_t = lambda0 * (1 - (t - t0) / tau)

        drift = - (a * (X[i] - m)**2 + lam_t)
        X[i+1] = X[i] + drift * dt + sigma * np.sqrt(dt) * dW[i]

        # escape
        if X[i+1] <= -3:
            X = X[:i+2]
            break

        if t < t_c:
            barrier = m - np.sqrt(max(0, -lam_t / a))
            if not is_below and X[i+1] <= barrier:      # crosses below the barrier
                is_below = True
                if FPT is False:
                    FPT = t + dt                         # first crossing only
            elif is_below and X[i+1] > barrier:         # crosses back above (rebound)
                is_below = False
                rebound = True

        elif not classification_done:                   # t_c reached: classify the outcome
            classification_done = True
            if is_below:
                noise_tip_before_tc = True
            else:
                bifurcation_tip = True
                if FPT is False:
                    FPT = t_c

    # the loop broke early (hit -3 before reaching t_c)
    if not classification_done:
        noise_tip_before_tc = True

    return {
        "FPT": FPT,
        "noise_tip_before_tc": noise_tip_before_tc,
        "rebound": rebound,
        "bifurcation_tip": bifurcation_tip,
        "X": X,
    }


# =============================================================================
# MLE and marginal possibility profiles
# =============================================================================

def MLE(function, params, init_params):
    res = minimize(function, init_params, method="Nelder-Mead", bounds=b(params))

    max_loglik = -res.fun
    best_params = dict(zip(params, res.x))

    alpha = best_params["alpha"]
    mu = best_params["mu"]
    tau = best_params["tau"]
    a = best_params["a"]

    other_params = {"m": m_formula(mu, alpha, a),
                    "lambda0": lambda0_formula(alpha, a),
                    "t_c": tau + t0}
    return max_loglik, best_params, other_params


def profile_point(function, target_idx, val, other_bounds, other_inits, options=None):
    """Fix the parameter at index `target_idx` to `val` and minimise `function` over the others."""
    def obj(pars_free):
        full_pars = list(pars_free)
        full_pars.insert(target_idx, val)  # re-insert fixed value at original index
        return function(full_pars)

    return minimize(obj, other_inits, method="Nelder-Mead", bounds=other_bounds, options=options)


def marg(function, params, max_loglik, best_params):
    """Returns a possibility function for each parameter (serial version, see
    run_experiments.get_profiles for the parallel one)."""
    profiles = {}
    grids = {}

    for target_idx, target_param in enumerate(params):
        grid = np.unique(np.append(intervals[target_param], best_params[target_param]))
        grids[target_param] = grid
        profiles[target_param] = np.zeros(len(grid))

        other_params = [p for p in params if p != target_param]
        other_bounds = [bounds[p] for p in other_params]
        other_inits = [best_params[p] for p in other_params]

        for i, val in enumerate(tqdm(grid, desc=f"{target_param.capitalize()} profile")):
            res = profile_point(function, target_idx, val, other_bounds, other_inits)
            profiles[target_param][i] = np.exp(-res.fun - max_loglik)

    return profiles, grids


def credibility_interval(grid, profile, level=0.95):
    """alpha-cut {theta : pi(theta) >= 1 - level} of a marginal possibility
    function (its necessity is >= level). The two bounds are found by linear
    interpolation between the grid points around each crossing.
    Returns (lower, upper, lower_truncated, upper_truncated): a bound is
    'truncated' when pi is still above the threshold at the edge of the grid."""
    cut = 1.0 - level
    above = np.flatnonzero(profile >= cut)
    if above.size == 0:
        return np.nan, np.nan, False, False

    i0, i1 = above[0], above[-1]

    if i0 == 0:
        lower, lower_trunc = grid[0], True
    else:
        lower = np.interp(cut, [profile[i0 - 1], profile[i0]], [grid[i0 - 1], grid[i0]])
        lower_trunc = False

    if i1 == len(grid) - 1:
        upper, upper_trunc = grid[-1], True
    else:  # profile decreasing there: reverse so that np.interp gets increasing x
        upper = np.interp(cut, [profile[i1 + 1], profile[i1]], [grid[i1 + 1], grid[i1]])
        upper_trunc = False

    return lower, upper, lower_trunc, upper_trunc
