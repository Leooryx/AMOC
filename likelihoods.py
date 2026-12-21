"""
Negative log-likelihoods of theta = (alpha, mu, sigma2, tau, a).

    OU_negloglik       Ornstein-Uhlenbeck, stationary data only
    pseudo_negloglik   Strang splitting, non-stationary data only
    joint              OU before t0 + Strang after t0 (Baseline)
    approx_chi2        validified joint, Wilks chi2 approximation
    joint_widened      widened likelihood (Widened), see `widened`
    joint_true         true model, Fokker-Planck transition densities (FP_transition)

LIKELIHOODS maps the name of each experiment to its negative log-likelihood.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from constants import (t0, delta_t, statio_data, nonstatio_data, params, penalty, MAX_LOGLIK_JOINT,
                       gamma, N_STAT, N_NONSTAT, X_OBS, T_OBS, FP_N, FP_STEPS, NM_OPTIONS, INIT_PARAMS, border, n)
from utils import b, m_formula, lambda0_formula, lambda_t_formula, exact_cache, X_traj, MLE, all_params
from fp_solver import theta_to_fp_params, transition_densities, escaped_mass, bhattacharyya_distance


# =============================================================================
# Original likelihoods
# =============================================================================

def OU_negloglik(pars):
    """Ornstein-Uhlenbeck likelihood on stationary data."""
    data = statio_data

    alpha0 = max(pars[0], 0.001)
    mu0 = pars[1]
    sigma2 = max(0, pars[2])
    n = len(data)

    gamma2 = sigma2 / (2 * alpha0)
    rho = np.exp(-alpha0 * delta_t)

    Xupp = data[1:]
    Xlow = data[:-1]

    m_part = Xupp - Xlow * rho - mu0 * (1 - rho)  # observation minus the mean of transition distribution
    v_part = gamma2 * (1 - rho**2)                # variance of transition distribution

    loglik = (- n * np.log(v_part) - np.sum(m_part**2 / v_part))
    return -loglik


def pseudo_negloglik(pars):
    """Pseudo-likelihood (Strang splitting) on non-stationary data. Unlike the
    article's code, all params are estimated here."""
    data = nonstatio_data

    alpha = pars[0]
    mu = pars[1]
    sigma2 = pars[2]
    tau = pars[3]
    a = pars[4]

    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)

    n = len(data)

    Xupp = data[1:]
    Xlow = data[:-1]

    time_seq = delta_t * np.arange(1, n)
    lam_seq = lambda0 * (1 - time_seq / tau)
    alpha_seq = 2 * np.sqrt(-a * lam_seq)
    gamma2_seq = sigma2 / (2 * alpha_seq)
    rho_seq = np.exp(-alpha_seq * delta_t)
    mu_seq = m + np.sqrt(-lam_seq / a)

    fh_half_tmp = a * delta_t * (Xlow - mu_seq) / 2
    fh_half_tmpupp = a * delta_t * (Xupp - mu_seq) / 2

    fh_half = (mu_seq * fh_half_tmp + Xlow) / (fh_half_tmp + 1)
    fh_half_inv = (mu_seq * fh_half_tmpupp - Xupp) / (fh_half_tmpupp - 1)

    mu_h = fh_half * rho_seq + mu_seq * (1 - rho_seq)
    m_part = fh_half_inv - mu_h
    var_part = gamma2_seq * (1 - rho_seq**2)

    det_Dfh_half_inv = 1 / (a * delta_t * (Xupp - mu_seq) / 2 - 1)**2

    pen = 0.004
    pen_term = pen * n * (1/a - 1) if a < 1 else 0

    loglik = - np.sum(np.log(var_part)) - np.sum(m_part**2 / var_part) + \
             2 * np.sum(np.log(det_Dfh_half_inv)) - pen_term
    return -loglik


def joint(pars, statio_data=statio_data, nonstatio_data=nonstatio_data):
    
    alpha, mu, sigma2, tau, a = pars

    # stationary likelihood
    Xupp_s, Xlow_s = statio_data[1:], statio_data[:-1]
    n_s = len(statio_data) - 1  # number of transitions

    gamma2 = sigma2 / (2 * alpha)
    rho = np.exp(-alpha * delta_t)

    m_part_s = Xupp_s - Xlow_s * rho - mu * (1 - rho)
    v_part_s = gamma2 * (1 - rho**2)

    ll_ou = 0.5 * (- n_s * np.log(v_part_s) - np.sum(m_part_s**2 / v_part_s))

    # non-stationary likelihood
    m = mu - alpha / (2 * a)
    lambda0 = -(alpha**2) / (4 * a)

    Xupp_ns, Xlow_ns = nonstatio_data[1:], nonstatio_data[:-1]
    n_ns = len(nonstatio_data) - 1
    time_seq = delta_t * np.arange(0, n_ns)  # corrected version of the article: t_{i-1}, not t_i

    lam_seq = lambda0 * (1 - time_seq / tau)

    alpha_seq = 2 * np.sqrt(-a * lam_seq)
    gamma2_seq = sigma2 / (2 * alpha_seq)
    rho_seq = np.exp(-alpha_seq * delta_t)
    mu_seq = m + np.sqrt(-lam_seq / a)

    fh_half_tmp = a * delta_t * (Xlow_ns - mu_seq) / 2
    fh_half_tmpupp = a * delta_t * (Xupp_ns - mu_seq) / 2

    fh_half = (mu_seq * fh_half_tmp + Xlow_ns) / (fh_half_tmp + 1)
    fh_half_inv = (mu_seq * fh_half_tmpupp - Xupp_ns) / (fh_half_tmpupp - 1)

    mu_h = fh_half * rho_seq + mu_seq * (1 - rho_seq)
    m_part_ns = fh_half_inv - mu_h
    var_part_ns = gamma2_seq * (1 - rho_seq**2)

    det_Dfh = 1 / (a * delta_t * (Xupp_ns - mu_seq) / 2 - 1)**2

    pen_term = (0.004 * n_ns * (1/a - 1) if a < 1 else 0) if penalty else 0

    ll_ns = - 0.5 * np.sum(np.log(var_part_ns)) - 0.5 * np.sum(m_part_ns**2 / var_part_ns) + \
            np.sum(np.log(det_Dfh)) - pen_term

    joint_ll = ll_ou + ll_ns
    return -joint_ll


# =============================================================================
# Validification
# =============================================================================

def approx_chi2(pars):
    """Validified possibility of `joint`: pi(theta) ~ 1 - F_5(-2 log R(theta))."""
    logR = -joint(pars) - MAX_LOGLIK_JOINT[penalty]
    return -chi2.logsf(-2*logR, df=5)  # log of the survival function for better accuracy


class  StopOptimization(Exception):
    pass
"""
def validified_MC(theta, M=100):
    np.random.seed(42)
    logR_real_data = -joint(theta) - MAX_LOGLIK_JOINT[penalty]
    n_stat = len(statio_data)

    count = 0
    for _ in range(M):
        x0 = np.random.normal(0.25, 0.2)
        # we generate until 2020 as the real data
        Z = X_traj(all_params(theta), x0, border, t_end=2020)["X"] #n is defined in constants.py
        statio_Z = Z[:n_stat]
        non_statio_Z = Z[n_stat:]
        nll = lambda pars: joint(pars, statio_Z, non_statio_Z)
        #max_loglik, _, _ = MLE(nll, params, theta)
        #count += (-nll(theta) - max_loglik) <= logR_real_data
        nll_at_theta = nll(theta)
        threshold = -nll_at_theta - logR_real_data # max_loglik must be >= this
        
        def early_stop_nll(pars):
            val = joint(pars, statio_Z, non_statio_Z)
            if -val >= threshold:
                raise StopOptimization()
            return val

        try:
            max_loglik, _, _ = MLE(early_stop_nll, params, theta)
            count += (-nll_at_theta - max_loglik) <= logR_real_data
        except StopOptimization:
            count += 1
    return -np.log(count / M) if count > 0 else np.inf

"""
from utils import X_traj_batch

def validified_MC(theta, M=100, t_start=1870.0, t_end=2020.0, delta_t=1.0 / 12.0):
    rng = np.random.default_rng(42)
    logR_real_data = -joint(theta) - MAX_LOGLIK_JOINT[penalty]
    n_stat = len(statio_data)

    # Pre-generate initial states and standard normal noise for all M simulations
    n_steps = int(round((t_end - t_start) / delta_t))
    x0_all = rng.normal(0.25, 0.2, size=M)
    noise_matrix = rng.standard_normal((M, n_steps))

    # Run all M simulations at once
    X_all, end_idx = X_traj_batch(
        all_params(theta),
        x0_all,
        noise_matrix,
        border=border,
        t_start=t_start,
        delta_t=delta_t,
    )

    count = 0
    for i in range(M):
        Z = X_all[i, :end_idx[i]]
        statio_Z = Z[:n_stat]
        non_statio_Z = Z[n_stat:]

        nll_at_theta = joint(theta, statio_Z, non_statio_Z)
        threshold = -nll_at_theta - logR_real_data  # max_loglik must be >= this

        def early_stop_nll(pars):
            val = joint(pars, statio_Z, non_statio_Z)
            if -val >= threshold:
                raise StopOptimization()
            return val

        try:
            max_loglik, _, _ = MLE(early_stop_nll, params, theta)
            count += (-nll_at_theta - max_loglik) <= logR_real_data
        except StopOptimization:
            count += 1

    return -np.log(count / M) if count > 0 else np.inf

if __name__ == "__main__":
    theta = [3.0454761739373595, 0.2335009682985372, 0.2797887859563628, 128.2461442288979, 0.9999999989915622] #near MLE for penalized Baseline, value is 1.0
    theta_weird = [3.8, 0.3, 0.2, 100, 2] #value is 0.78
    from time import time
    start = time()
    output = validified_MC(theta, M=100)
    end = time()
    proper_output = np.exp(-output)
    print(output)
    print(proper_output)
    print("Time: ", end - start)

    start = time()
    output = validified_MC(theta_weird, M=100)
    end = time()
    proper_output = np.exp(-output)
    print(output)
    print(proper_output)
    print("Time: ", end - start) #15s on average


# =============================================================================
# Approximate transition densities: linearized q, Strang s (after)
# =============================================================================

def _unpack(theta):
    alpha, mu, sigma2, tau, a = theta
    return m_formula(mu, alpha, a), lambda0_formula(alpha, a), tau, a, float(sigma2)


def _alpha_mu_t(t, theta, floor=-1e-10):
    """Local mean-reversion rate alpha(lambda_t) and stable mean mu(lambda_t),
    from linearizing b(x,t) = -(a(x-m)^2+lambda_t) around its stable root."""
    m, lambda0, tau, a, _ = _unpack(theta)
    lam_t = np.minimum(lambda_t_formula(np.asarray(t, dtype=float), lambda0, tau), floor)
    alpha_t = 2.0 * np.sqrt(-a * lam_t)
    mu_t = m + np.sqrt(-lam_t / a)
    return alpha_t, mu_t


def _ou_moments(theta, t_prev, h):
    """alpha(lambda_t), mu(lambda_t), rho_t and the variance Omega_t of the local OU."""
    sigma2 = _unpack(theta)[4]
    alpha_t, mu_t = _alpha_mu_t(t_prev, theta)
    gamma2_t = sigma2 / (2.0 * alpha_t)
    rho_t = np.exp(-alpha_t * h)
    Omega_t = np.maximum(gamma2_t * (1.0 - rho_t ** 2), 1e-13)
    return mu_t, rho_t, Omega_t


def q_density(theta, x_prev, t_prev, h, x_next):
    """q_theta(t)(x_{t+h} | x_t), linearized OU, vectorized."""
    mu_t, rho_t, Omega_t = _ou_moments(theta, t_prev, h)
    m_t = x_prev * rho_t + mu_t * (1.0 - rho_t)
    return np.exp(-0.5 * (x_next - m_t) ** 2 / Omega_t) / np.sqrt(2 * np.pi * Omega_t)


def _phi(s, x, a, mu_t):
    return mu_t + (x - mu_t) / (1.0 + a * s * (x - mu_t))


def s_density(theta, x_prev, t_prev, h, x_next):
    """s_theta(t)(x_{t+h} | x_t) via Strang splitting (half-step Riccati flow,
    full-step linear OU, half-step Riccati flow back), vectorized."""
    a = _unpack(theta)[3]
    mu_t, rho_t, Omega_t = _ou_moments(theta, t_prev, h)

    hs = h / 2.0
    y1 = _phi(hs, x_prev, a, mu_t)                  # phi_{h/2}(x_t)
    m_y1 = y1 * rho_t + mu_t * (1.0 - rho_t)        # m_t(phi_{h/2}(x_t))
    d = x_next - mu_t
    denom = 1.0 - a * hs * d
    denom = np.where(np.abs(denom) < 1e-10, np.sign(denom) * 1e-10 + 1e-10, denom)
    y2 = mu_t + d / denom                           # phi_{h/2}^{-1}(x_{t+h})
    Z = y2 - m_y1
    jac = np.abs(1.0 / denom ** 2)                  # its jacobian
    return np.exp(-0.5 * Z ** 2 / Omega_t) / np.sqrt(2 * np.pi * Omega_t) * jac


def _split_rows(x_prev, t_prev, t_next):
    """Rows using q (t_prev < t0) / s, and the per-row inputs of each group."""
    x_prev = np.asarray(x_prev, dtype=float)[:, None]
    t_prev_c = np.asarray(t_prev, dtype=float)[:, None]
    h = (np.asarray(t_next, dtype=float) - np.asarray(t_prev, dtype=float))[:, None]
    use_q = (t_prev_c < t0)[:, 0]
    use_s = ~use_q
    return (use_q, use_s,
            (x_prev[use_q], t_prev_c[use_q], h[use_q]),
            (x_prev[use_s], t_prev_c[use_s], h[use_s]))


def _approx_pdf_rows(theta, split, x_q, x_s, shape):
    """Approximate density, q on the q rows (x_q = x[use_q]) and s on the s rows (x_s = x[use_s])."""
    use_q, use_s, (xp_q, tp_q, h_q), (xp_s, tp_s, h_s) = split
    out = np.empty(shape)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if use_q.any():
            out[use_q] = q_density(theta, xp_q, tp_q, h_q, x_q)
        if use_s.any():
            out[use_s] = s_density(theta, xp_s, tp_s, h_s, x_s)
    out = np.maximum(out, 0.0)
    out[~np.isfinite(out)] = 0.0   # NaN and +inf
    return out


def select_transitions(t_obs, n_stat=N_STAT, n_nonstat=N_NONSTAT):
    """Indices of n_stat evenly spaced transitions before t0 and n_nonstat after."""
    def _pick(idx, k):
        if len(idx) <= k:
            return idx
        pos = np.unique(np.round(np.linspace(0, len(idx) - 1, k)).astype(int))
        return idx[pos]

    t_prev_all = np.asarray(t_obs[:-1], dtype=float)
    stat_idx = np.where(t_prev_all < t0)[0]
    nonstat_idx = np.where(t_prev_all >= t0)[0]
    return np.sort(np.concatenate([_pick(stat_idx, n_stat), _pick(nonstat_idx, n_nonstat)]))


IDX = select_transitions(T_OBS)
X_PREV, T_PREV, T_NEXT = X_OBS[IDX], T_OBS[IDX], T_OBS[IDX + 1]


# =============================================================================
# Widened likelihood
#   log L_widened(theta) = sup_tilde [ -gamma * mean D_B(p_theta, q_tilde) + log L(tilde) ]
# with p_theta the true transition density (Fokker-Planck) and q_tilde the
# approximate one, on the IDX subsample of transitions.
# =============================================================================

def widened(theta, params=params, gamma=gamma):
    p = theta_to_fp_params(theta, t0)
    sol = transition_densities(p, X_PREV, T_PREV, T_NEXT, N=FP_N, n_steps=FP_STEPS)

    # everything below only depends on the outer theta: built once, not at each inner evaluation
    split = _split_rows(X_PREV, T_PREV, T_NEXT)
    x_q, x_s = sol.x[split[0]], sol.x[split[1]]
    p_pos = np.maximum(sol.pdf_grid, 0.0)
    p_esc = np.clip(sol.escaped, 0.0, 1.0)
    dx, shape = sol.dx, sol.x.shape

    def inner_objective(tilde_theta):
        q = np.maximum(_approx_pdf_rows(tilde_theta, split, x_q, x_s, shape), 0.0)
        D_B = bhattacharyya_distance(p_pos, p_esc, q, escaped_mass(q, dx), dx)
        return gamma * D_B.sum() / (N_STAT + N_NONSTAT + 1) + joint(list(tilde_theta))

    res = minimize(inner_objective, x0=list(theta), method="Nelder-Mead",
                   bounds=b(params), options=NM_OPTIONS)
    return -res.fun


@exact_cache
def joint_widened(theta):
    return -widened(theta)


# =============================================================================
# True likelihood: -sum_k log p_theta(x_k | x_{k-1}) over every observed transition
# =============================================================================

@exact_cache
def joint_true(theta):
    p = theta_to_fp_params(theta, t0)
    sol = transition_densities(p, X_OBS[:-1], T_OBS[:-1], T_OBS[1:], N=FP_N, n_steps=FP_STEPS)
    dens = sol.pdf(X_OBS[1:])
    return -float(np.sum(np.log(np.maximum(dens, 1e-300))))


LIKELIHOODS = {
    "Baseline": joint,
    "Widened": joint_widened,
    "FP_transition": joint_true,
    "valid_chi": approx_chi2,
    "valid_MC": validified_MC,
}
