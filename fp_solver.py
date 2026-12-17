"""
Fokker-Planck solvers for the saddle-node ("fold") tipping model

    dX_t = -[A (X_t - m)^2 + lambda(t)] dt + sigma dW_t,
    lambda(t) = lambda0 * (1 - 1{t >= t0} * (t - t0) / tau_r).

Both problems use the same scheme: Scharfetter-Gummel / Chang-Cooper in space,
theta-method in time, Thomas solver for the tridiagonal systems (no pivoting
needed: I - c L is an M-matrix, column diagonally dominant). They only differ
by their boundary / initial conditions:

  tipping     one solve on [border, r], absorbing at border, reflecting at r,
              Gaussian initial condition at t0 -> survival S(t), P(T_tip < T)
  transition  one solve per observed transition on its own window [x_lo, x_hi]
              (rescaled to y in [0, 1]), absorbing at x_lo, initial condition a
              regularized delta at x_{k-1} -> p_theta(x_k | x_{k-1})

The kernels are compiled with numba (cache=True keeps them on disk).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numba import njit, prange

from constants import border, FP_GRID_N, FP_DT, FP_R, FP_IC_ABOVE_UNSTABLE
from utils import m_formula, lambda0_formula, lambda_t_formula


# Bernoulli function: below this |w|, its Taylor expansion is used
_TOL_TIPPING = 1e-10
_TOL_TRANSITION = 1e-8


# =============================================================================
# Model
# =============================================================================

@dataclass
class Params:
    A: float = 1.0
    m: float = 1.0
    lambda0: float = -0.5
    t0: float = 5.0
    tau_r: float = 20.0
    sigma: float = 0.2
    r: float = FP_R                 # tipping: reflecting right boundary
    border: float = border          # tipping: absorbing left boundary
    x_esc: Optional[float] = None   # transition: point of no return; None -> x_escape() default

    @property
    def t_c(self) -> float:
        return self.t0 + self.tau_r


def theta_to_fp_params(theta, t0: float) -> Params:
    alpha, mu, sigma2, tau, a = theta
    return Params(A=a, m=m_formula(mu, alpha, a), lambda0=lambda0_formula(alpha, a),
                  t0=t0, tau_r=tau, sigma=np.sqrt(sigma2))


def lam(t, p: Params):
    return lambda_t_formula(np.asarray(t, dtype=float), p.lambda0, p.tau_r, p.t0)


def drift(x, t, p: Params):
    return -(p.A * (x - p.m) ** 2 + lam(t, p))


def drift_x(x, t, p: Params):
    return -2.0 * p.A * (x - p.m)


def x_escape(p: Params, c: float = 5.0) -> float:
    """Point of no return, hard lower limit of the transition windows."""
    if p.x_esc is not None:
        return float(p.x_esc)
    ell_widest = p.m - np.sqrt(max(-p.lambda0, 0.0) / p.A)
    return float(ell_widest - c * (p.sigma ** 2 / p.A) ** (1.0 / 3.0))
# TODO: changer la définition de ell_widest.


@dataclass
class Grid:
    N: int
    dx: float
    x_centers: np.ndarray
    x_faces: np.ndarray

    @staticmethod
    def make(N: int, p: Optional[Params] = None) -> "Grid":
        """Uniform grid on [p.border, p.r] (tipping), or on [0, 1] if p is None (transition)."""
        if p is None:
            lo, hi = 0.0, 1.0
        elif p.r <= p.border:
            raise ValueError(f"r ({p.r}) must be larger than border ({p.border}).")
        else:
            lo, hi = p.border, p.r
        dx = (hi - lo) / N
        xc = lo + (np.arange(N) + 0.5) * dx
        xf = lo + np.arange(N + 1) * dx
        return Grid(N=N, dx=dx, x_centers=xc, x_faces=xf)


def _model_args(p: Params):
    """Scalars passed to the kernels, in a fixed order."""
    return float(p.A), float(p.m), float(p.lambda0), float(p.t0), float(p.tau_r), float(p.sigma)


# =============================================================================
# Shared kernels
# =============================================================================

@njit(cache=True)
def _lam(t, lambda0, t0, tau_r):
    if t < t0:
        return lambda0
    return lambda0 * (1.0 - (t - t0) / tau_r)


@njit(cache=True)
def _drift(x, t, A, m, lambda0, t0, tau_r):
    return -(A * (x - m) * (x - m) + _lam(t, lambda0, t0, tau_r))


@njit(cache=True)
def _bernoulli_pair(w, tol):
    """(B(w), B(-w)), B(w) = w / (exp(w) - 1), from a single expm1."""
    if abs(w) < tol:
        w2 = w * w / 12.0
        return 1.0 - 0.5 * w + w2, 1.0 + 0.5 * w + w2
    if w > 0.0:
        em = math.expm1(-w)          # in (-1, 0)
        b_neg = -w / em              # B(-w)
        return b_neg * (1.0 + em), b_neg
    ep = math.expm1(w)               # in (-1, 0)
    b_pos = w / ep                   # B(w)
    return b_pos, b_pos * (1.0 + ep)


@njit(cache=True)
def _assemble(t, A, m, lambda0, t0, tau_r, D, x_lo, Lw, dx,
              sub, diag, sup, beta, alpha, tol):
    """Generator L(t) of q_t = -d_y[v q - D q_y] on the grid y = (x - x_lo) / Lw,
    with q(0) = 0 and zero flux at the right end, filled in place.
    Returns left_flux_coeff (J_left = left_flux_coeff * q[0])."""
    N = diag.shape[0]
    lam_t = _lam(t, lambda0, t0, tau_r)
    for k in range(N):
        x = x_lo + Lw * (k * dx)                     # face k
        v = -(A * (x - m) * (x - m) + lam_t) / Lw    # velocity in y
        h = 0.5 * dx if k == 0 else dx
        w = v * h / D
        b_pos, b_neg = _bernoulli_pair(w, tol)
        beta[k] = -(D / h) * b_pos
        alpha[k] = 0.0 if k == 0 else (D / dx) * b_neg

    sub[0] = 0.0
    for i in range(N - 1):
        diag[i] = (beta[i] - alpha[i + 1]) / dx
        sup[i] = -beta[i + 1] / dx
        sub[i + 1] = alpha[i + 1] / dx
    diag[N - 1] = beta[N - 1] / dx
    sup[N - 1] = 0.0
    return beta[0]


@njit(cache=True)
def _thomas_implicit(sub, diag, sup, c, rhs, out, cp, dp):
    """Solve (I - c L) out = rhs, L tridiagonal = (sub, diag, sup)."""
    N = diag.shape[0]
    b0 = 1.0 - c * diag[0]
    cp[0] = (-c * sup[0]) / b0
    dp[0] = rhs[0] / b0
    for i in range(1, N):
        a_i = -c * sub[i]
        denom = (1.0 - c * diag[i]) - a_i * cp[i - 1]
        cp[i] = (-c * sup[i]) / denom if i < N - 1 else 0.0
        dp[i] = (rhs[i] - a_i * dp[i - 1]) / denom
    out[N - 1] = dp[N - 1]
    for i in range(N - 2, -1, -1):
        out[i] = dp[i] - cp[i] * out[i + 1]


@njit(cache=True)
def _theta_step(q, q_new, rhs, cp, dp,
                sub_o, diag_o, sup_o, left_o,
                sub_n, diag_n, sup_n, left_n, dt_eff, th):
    """(I - th dt L_new) q_new = (I + (1-th) dt L_old) q, negative values clipped.
    Returns J_left."""
    N = q.shape[0]
    if th < 1.0:
        cexp = (1.0 - th) * dt_eff
        for i in range(N):
            acc = diag_o[i] * q[i]
            if i > 0:
                acc += sub_o[i] * q[i - 1]
            if i < N - 1:
                acc += sup_o[i] * q[i + 1]
            rhs[i] = q[i] + cexp * acc
    else:
        for i in range(N):
            rhs[i] = q[i]
    _thomas_implicit(sub_n, diag_n, sup_n, th * dt_eff, rhs, q_new, cp, dp)
    for i in range(N):
        if q_new[i] < 0.0:
            q_new[i] = 0.0
    return th * left_n * q_new[0] + (1.0 - th) * left_o * q[0]


@njit(cache=True)
def _sum(q):
    s = 0.0
    for i in range(q.shape[0]):
        s += q[i]
    return s


@njit(cache=True)
def _gaussian_ic(N, x_lo, Lw, dx, mean_x, std_x):
    """Gaussian density on the cell centers of the grid y = (x - x_lo) / Lw."""
    q = np.empty(N)
    s = 0.0
    for i in range(N):
        z = (x_lo + Lw * ((i + 0.5) * dx) - mean_x) / std_x
        q[i] = math.exp(-0.5 * z * z)
        s += q[i]
    s *= dx
    for i in range(N):
        q[i] /= s
    return q


# =============================================================================
# Tipping: survival on [border, r]
# =============================================================================

@njit(cache=True)
def _integrate(q0, t_start, t_end, dt, theta,
               A, m, lambda0, t0, tau_r, sigma, x_left, dx,
               max_steps, S_tol, stop_on_S_tol):
    """Full theta-method time loop. Returns (t, S, f, q_last, t_reached)."""
    N = q0.shape[0]
    D = 0.5 * sigma * sigma

    ts = np.empty(max_steps + 1)
    Ss = np.empty(max_steps + 1)
    fs = np.empty(max_steps + 1)

    q = q0.copy()
    q_new = np.empty(N); rhs = np.empty(N); cp = np.empty(N); dp = np.empty(N)
    beta = np.empty(N); alpha = np.empty(N)
    sub_n = np.empty(N); diag_n = np.empty(N); sup_n = np.empty(N)
    sub_o = np.empty(N); diag_o = np.empty(N); sup_o = np.empty(N)

    t = t_start
    ts[0] = t
    Ss[0] = q.sum() * dx
    fs[0] = 0.0

    left_o = 0.0
    if theta < 1.0:
        left_o = _assemble(t, A, m, lambda0, t0, tau_r, D, x_left, 1.0, dx,
                           sub_o, diag_o, sup_o, beta, alpha, _TOL_TIPPING)

    n = 0
    for _ in range(max_steps):
        if t >= t_end - 1e-12:
            break
        if stop_on_S_tol and Ss[n] < S_tol:
            break

        dt_eff = min(dt, t_end - t)
        t_new = t + dt_eff
        left_n = _assemble(t_new, A, m, lambda0, t0, tau_r, D, x_left, 1.0, dx,
                           sub_n, diag_n, sup_n, beta, alpha, _TOL_TIPPING)
        J_left = _theta_step(q, q_new, rhs, cp, dp,
                             sub_o, diag_o, sup_o, left_o,
                             sub_n, diag_n, sup_n, left_n, dt_eff, theta)
        s = _sum(q_new)

        if theta < 1.0:  # new operator becomes old operator (swap buffers)
            sub_o, sub_n = sub_n, sub_o
            diag_o, diag_n = diag_n, diag_o
            sup_o, sup_n = sup_n, sup_o
            left_o = left_n

        q, q_new = q_new, q
        t = t_new
        n += 1
        ts[n] = t
        Ss[n] = s * dx
        fs[n] = -J_left

    return ts[:n + 1].copy(), Ss[:n + 1].copy(), fs[:n + 1].copy(), q, t


@njit(cache=True)
def _log_survival_kernel(alpha_, mu, sigma2, tau, a, T, t0, N, dt, x_left, x_right):
    """log S(T) with renormalization every step (backward Euler)."""
    if T <= t0:
        return 0.0
    A = a
    m = mu - alpha_ / (2.0 * a)
    lambda0 = -(alpha_ * alpha_) / (4.0 * a)
    D = 0.5 * sigma2
    dx = (x_right - x_left) / N

    q = _gaussian_ic(N, x_left, 1.0, dx, mu, 1.0)
    q_new = np.empty(N); rhs = np.empty(N); cp = np.empty(N); dp = np.empty(N)
    beta = np.empty(N); alpha = np.empty(N)
    sub = np.empty(N); diag = np.empty(N); sup = np.empty(N)

    log_S = 0.0
    t = t0
    while t < T - 1e-12:
        dt_eff = min(dt, T - t)
        t += dt_eff
        _assemble(t, A, m, lambda0, t0, tau, D, x_left, 1.0, dx,
                  sub, diag, sup, beta, alpha, _TOL_TIPPING)
        _theta_step(q, q_new, rhs, cp, dp, sub, diag, sup, 0.0,
                    sub, diag, sup, 0.0, dt_eff, 1.0)
        s = _sum(q_new) * dx
        if s <= 0.0:
            return -np.inf
        log_S += math.log(s)
        for i in range(N):
            q[i] = q_new[i] / s
    return log_S


@njit(cache=True, parallel=True)
def _log_survival_many_kernel(thetas, T, t0, N, dt, x_left, x_right):
    n = thetas.shape[0]
    out = np.empty(n)
    for j in prange(n):
        out[j] = _log_survival_kernel(thetas[j, 0], thetas[j, 1], thetas[j, 2],
                                      thetas[j, 3], thetas[j, 4],
                                      T[j], t0[j], N, dt, x_left, x_right)
    return out


@dataclass
class Solution:
    t: np.ndarray
    S: np.ndarray
    f: np.ndarray
    q_last: np.ndarray
    grid: Grid
    p: Params
    reached_t_end: bool
    residual_mass: float


def initial_condition(grid: Grid, p: Params, t_start: float,
                      mean_x: Optional[float] = None, std_x: Optional[float] = None) -> np.ndarray:
    lam_start = float(lam(t_start, p))
    if mean_x is None:
        mean_x = p.m + np.sqrt(max(-lam_start, 0.0) / p.A)
    if std_x is None:
        curv = 2.0 * p.A * np.sqrt(max(-lam_start, 0.0) / p.A)
        std_x = 3.0 * p.sigma / np.sqrt(curv) if curv > 0 else 3.0 * p.sigma
    return _gaussian_ic(grid.N, p.border, 1.0, grid.dx, float(mean_x), float(std_x))


def solve(p: Params, t_end: float, N: int = 600, dt: float = 0.01, t_start: float = 0.0,
          theta: float = 1.0, S_tol: float = 1e-8,
          q0: Optional[np.ndarray] = None, max_steps: Optional[int] = None,
          stop_on_S_tol: bool = False) -> Solution:
    """Integrate the Fokker-Planck equation on [t_start, t_end].
    Set stop_on_S_tol=True to stop early once S(t) < S_tol."""
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be larger than t_start ({t_start}).")
    grid = Grid.make(N, p)
    q = initial_condition(grid, p, t_start) if q0 is None else np.ascontiguousarray(q0, dtype=float)
    if max_steps is None:
        max_steps = int(np.ceil((t_end - t_start) / dt)) + 1

    ts, S, f, q_last, t = _integrate(
        q, float(t_start), float(t_end), float(dt), float(theta),
        *_model_args(p), float(p.border), float(grid.dx),
        int(max_steps), float(S_tol), bool(stop_on_S_tol))

    return Solution(t=ts, S=S, f=f, q_last=q_last, grid=grid, p=p,
                    reached_t_end=bool(t >= t_end - 1e-12), residual_mass=float(S[-1]))


def solve_from_t0(theta, t0, T, N=FP_GRID_N, dt=FP_DT, ic_above_unstable=False):
    """Solve from t0 to T, initial condition N(mu, 1) (optionally cut below the unstable point)."""
    p = theta_to_fp_params(theta, t0)
    grid = Grid.make(N, p)
    q0 = initial_condition(grid, p, t_start=t0, mean_x=theta[1], std_x=1.0)
    if ic_above_unstable:
        x_unstable = p.m - np.sqrt(-p.lambda0 / p.A)
        q0 = q0 * (grid.x_centers > x_unstable)
        q0 /= np.sum(q0) * grid.dx
    return solve(p, t_end=T, N=N, dt=dt, theta=1.0, S_tol=1e-10, t_start=t0, q0=q0)


def tipping_curve_fp(theta, t0: float, T: float, N: int = FP_GRID_N, dt: float = FP_DT,
                     ic_above_unstable: bool = FP_IC_ABOVE_UNSTABLE):
    sol = solve_from_t0(theta, t0, T, N, dt, ic_above_unstable)
    return sol.t, np.clip(1.0 - sol.S, 0.0, 1.0)


def proba_tip_before_fp(theta, T: float, t0: float,
                        N: int = FP_GRID_N, dt: float = FP_DT, necc: bool = False) -> float:
    if necc:
        print("Deterministic bifurcation time t_c = t0 + tau:", theta[3] + t0)
    if T <= t0:
        return 0.0
    t, P = tipping_curve_fp(theta, t0, T, N=N, dt=dt)
    return float(P[-1])


def survival_fp(theta, T: float, t0: float,
                N: int = FP_GRID_N, dt: float = FP_DT) -> float:
    if T <= t0:
        return 1.0
    sol = solve_from_t0(theta, t0, T, N, dt)
    return float(np.clip(sol.S[-1], 0.0, 1.0))


def log_survival_fp(theta, T, t0, N=FP_GRID_N, dt=FP_DT):
    alpha, mu, sigma2, tau, a = (float(v) for v in theta)
    return _log_survival_kernel(alpha, mu, sigma2, tau, a, float(T), float(t0),
                                int(N), float(dt), float(border), float(FP_R))


def log_survival_fp_many(thetas, T, t0, N=FP_GRID_N, dt=FP_DT):
    """log P(T_tip > T | theta) for many theta at once, in parallel.

    thetas : array (n, 5) of (alpha, mu, sigma2, tau, a)
    T, t0  : scalars or arrays of length n
    """
    thetas = np.ascontiguousarray(thetas, dtype=float)
    n = thetas.shape[0]
    T = np.broadcast_to(np.asarray(T, dtype=float), (n,)).copy()
    t0 = np.broadcast_to(np.asarray(t0, dtype=float), (n,)).copy()
    return _log_survival_many_kernel(thetas, T, t0, int(N), float(dt),
                                     float(border), float(FP_R))


# =============================================================================
# Transition: p_theta(x_k | x_{k-1}) on one window per transition
# =============================================================================

@njit(cache=True)
def _nan_min(a, b):   # np.minimum semantics (NaN propagates)
    if a != a or b != b:
        return np.nan
    return a if a < b else b


@njit(cache=True)
def _nan_max(a, b):   # np.maximum semantics (NaN propagates)
    if a != a or b != b:
        return np.nan
    return a if a > b else b


@njit(cache=True)
def _lna_one(x0, t0_, t1, A, m, lambda0, tr0, tau_r, s2, n_sub, x_floor):
    """RK4 for xbar' = b(xbar,t), V' = 2 b_x(xbar,t) V + sigma^2, one transition."""
    h = (t1 - t0_) / n_sub
    x = x0
    V = 0.0
    t = t0_
    xmin = x
    xmax = x
    Vmax = V
    for _ in range(n_sub):
        k1x = _drift(x, t, A, m, lambda0, tr0, tau_r)
        k1V = 2.0 * (-2.0 * A * (x - m)) * V + s2
        x2 = x + 0.5 * h * k1x
        V2 = V + 0.5 * h * k1V
        k2x = _drift(x2, t + 0.5 * h, A, m, lambda0, tr0, tau_r)
        k2V = 2.0 * (-2.0 * A * (x2 - m)) * V2 + s2
        x3 = x + 0.5 * h * k2x
        V3 = V + 0.5 * h * k2V
        k3x = _drift(x3, t + 0.5 * h, A, m, lambda0, tr0, tau_r)
        k3V = 2.0 * (-2.0 * A * (x3 - m)) * V3 + s2
        x4 = x + h * k3x
        V4 = V + h * k3V
        k4x = _drift(x4, t + h, A, m, lambda0, tr0, tau_r)
        k4V = 2.0 * (-2.0 * A * (x4 - m)) * V4 + s2
        x = x + h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        V = V + h / 6.0 * (k1V + 2 * k2V + 2 * k3V + k4V)
        t = t + h
        x = _nan_max(x, x_floor)
        # np.clip(np.nan_to_num(V, nan=1e30, posinf=1e30), 0, 1e30)
        if V != V or V > 1e30:
            V = 1e30
        elif V < 0.0:
            V = 0.0
        xmin = _nan_min(xmin, x)
        xmax = _nan_max(xmax, x)
        Vmax = V if V > Vmax else Vmax
    return xmin, xmax, Vmax, x, V


@njit(cache=True)
def _lna_all(x0, t0_, t1, A, m, lambda0, tr0, tau_r, s2, n_sub, x_floor):
    n = x0.shape[0]
    xmin = np.empty(n); xmax = np.empty(n); Vmax = np.empty(n)
    xT = np.empty(n); VT = np.empty(n)
    for k in range(n):
        xmin[k], xmax[k], Vmax[k], xT[k], VT[k] = _lna_one(
            x0[k], t0_[k], t1[k], A, m, lambda0, tr0, tau_r, s2, n_sub, x_floor)
    return xmin, xmax, Vmax, xT, VT


def _lna_path(x0, t0_, t1, p: Params, n_sub: int, x_floor: float):
    """Linear noise approximation of every transition: (xmin, xmax, Vmax, x(t1), V(t1))."""
    x0 = np.ascontiguousarray(np.atleast_1d(x0), dtype=float)
    t0_ = np.ascontiguousarray(np.broadcast_to(np.asarray(t0_, float), x0.shape))
    t1 = np.ascontiguousarray(np.broadcast_to(np.asarray(t1, float), x0.shape))
    A, m, lambda0, tr0, tau_r, sigma = _model_args(p)
    return _lna_all(x0, t0_, t1, A, m, lambda0, tr0, tau_r, sigma * sigma,
                    int(n_sub), float(x_floor))


@njit(cache=True)
def _solve_one(x_prev, t_prev, t_next, x_lo, x_hi, eps,
               A, m, lambda0, tr0, tau_r, sigma,
               n_steps, theta, R, q_out):
    """Advance one transition from the regularized delta to t_next.
    Writes q (density in y, mass 1 - escaped) into q_out; returns escaped."""
    N = q_out.shape[0]
    dy = 1.0 / N
    Lw = x_hi - x_lo
    Dloc = 0.5 * sigma * sigma / (Lw * Lw)

    # regularized delta: one Euler-Maruyama step of length eps
    mu0 = x_prev + _drift(x_prev, t_prev, A, m, lambda0, tr0, tau_r) * eps
    s0 = sigma * math.sqrt(eps)
    q = _gaussian_ic(N, x_lo, Lw, dy, mu0, s0)

    q_new = np.empty(N); rhs = np.empty(N); cp = np.empty(N); dp = np.empty(N)
    beta = np.empty(N); alpha = np.empty(N)
    sub_o = np.empty(N); diag_o = np.empty(N); sup_o = np.empty(N)
    sub_n = np.empty(N); diag_n = np.empty(N); sup_n = np.empty(N)

    tl = t_prev + eps
    dt_blk = (t_next - tl) / n_steps
    left_o = _assemble(tl, A, m, lambda0, tr0, tau_r, Dloc, x_lo, Lw, dy,
                       sub_o, diag_o, sup_o, beta, alpha, _TOL_TRANSITION)
    escaped = 0.0

    n_total = 2 * R + max(n_steps - R, 0)
    for s in range(n_total):
        if s < 2 * R:            # Rannacher start-up: half steps of backward Euler
            frac = 0.5
            th = 1.0
        else:
            frac = 1.0
            th = theta
        dt_eff = frac * dt_blk
        t_new = tl + dt_eff
        if t_new < tr0:
            # before the ramp lambda(t) = lambda0, so L(t_new) == L(t_old)
            # exactly: reuse it instead of re-assembling
            J_left = _theta_step(q, q_new, rhs, cp, dp,
                                 sub_o, diag_o, sup_o, left_o,
                                 sub_o, diag_o, sup_o, left_o, dt_eff, th)
        else:
            left_n = _assemble(t_new, A, m, lambda0, tr0, tau_r, Dloc, x_lo, Lw, dy,
                               sub_n, diag_n, sup_n, beta, alpha, _TOL_TRANSITION)
            J_left = _theta_step(q, q_new, rhs, cp, dp,
                                 sub_o, diag_o, sup_o, left_o,
                                 sub_n, diag_n, sup_n, left_n, dt_eff, th)
            sub_o, sub_n = sub_n, sub_o
            diag_o, diag_n = diag_n, diag_o
            sup_o, sup_n = sup_n, sup_o
            left_o = left_n
        escaped += -J_left * dt_eff

        q, q_new = q_new, q
        tl = t_new

    for i in range(N):
        q_out[i] = q[i]
    return escaped


@njit(cache=True)
def _solve_all(x_prev, t_prev, t_next, x_lo, x_hi, eps,
               A, m, lambda0, tr0, tau_r, sigma, n_steps, theta, R, q_out, escaped):
    for k in range(x_prev.shape[0]):
        escaped[k] = _solve_one(x_prev[k], t_prev[k], t_next[k], x_lo[k], x_hi[k], eps[k],
                                A, m, lambda0, tr0, tau_r, sigma, n_steps, theta, R, q_out[k])


def escaped_mass(q, dx):
    """Mass missing from each row of the density q (one row per transition)."""
    return np.clip(1.0 - np.sum(q, axis=1) * dx, 0.0, 1.0)


def bhattacharyya_distance(p_pos, p_esc, q, q_escaped, dx):
    """D_B(p, q) for every transition, the escaped masses being atoms on a cemetery state."""
    bc = np.sum(np.sqrt(p_pos * q), axis=1) * dx
    bc = bc + np.sqrt(p_esc * q_escaped)
    return np.maximum(-np.log(np.clip(bc, 1e-300, 1.0)), 0.0)


@dataclass
class TransitionSolution:
    x: np.ndarray          # (n, N) cell centers of each block's window
    pdf_grid: np.ndarray   # (n, N) p_theta(x | x_{k-1}) on those centers
    dx: np.ndarray         # (n,)  cell width
    x_lo: np.ndarray       # (n,)  window
    x_hi: np.ndarray       # (n,)
    mass: np.ndarray       # (n,)  int p dx  (= 1 - escaped, up to roundoff)
    escaped: np.ndarray    # (n,)  mass absorbed at x_lo during the transition
    eps: np.ndarray        # (n,)  length of the regularizing Euler-Maruyama step
    init_cells: np.ndarray # (n,)  cells per std of the regularized delta
    x_prev: np.ndarray
    t_prev: np.ndarray
    t_next: np.ndarray
    p: Params

    def pdf(self, xq: np.ndarray) -> np.ndarray:
        """p_theta(xq_k | x_{k-1}) for one query point per transition,
        by linear interpolation on the uniform cell-center grid (0 outside)."""
        xq = np.asarray(xq, dtype=float)
        n, N = self.pdf_grid.shape
        s = (xq - self.x[:, 0]) / self.dx
        i = np.floor(s).astype(int)
        inside = (s >= 0) & (i < N - 1)
        i = np.clip(i, 0, N - 2)
        w = s - i
        rows = np.arange(n)
        val = (1 - w) * self.pdf_grid[rows, i] + w * self.pdf_grid[rows, i + 1]
        return np.where(inside, np.maximum(val, 0.0), 0.0)

    def bhattacharyya(self, q_pdf: Callable[[np.ndarray], np.ndarray],
                      q_escaped: Optional[np.ndarray] = None) -> np.ndarray:
        """D_B(p_theta(.|x_{k-1}), q(.|x_{k-1})) for every transition."""
        q = np.maximum(np.asarray(q_pdf(self.x), dtype=float), 0.0)
        if q_escaped is None:
            q_escaped = escaped_mass(q, self.dx)
        return bhattacharyya_distance(np.maximum(self.pdf_grid, 0.0), np.clip(self.escaped, 0.0, 1.0),
                                      q, np.asarray(q_escaped, dtype=float), self.dx)


def transition_densities(p: Params, x_prev, t_prev, t_next,
                         N: int = 200, n_steps: int = 100, K: float = 8.0,
                         theta: float = 0.5, rannacher_steps: int = 4,
                         init_cells: float = 4.0, eps_frac_max: float = 0.05,
                         ) -> TransitionSolution:
    """Solve the Fokker-Planck equation for all transitions x_prev[k] at
    t_prev[k]  ->  t_next[k]."""
    x_prev = np.ascontiguousarray(np.atleast_1d(np.asarray(x_prev, dtype=float)))
    t_prev = np.broadcast_to(np.asarray(t_prev, dtype=float), x_prev.shape).copy()
    t_next = np.broadcast_to(np.asarray(t_next, dtype=float), x_prev.shape).copy()
    if not (np.all(np.isfinite(x_prev)) and np.all(np.isfinite(t_prev)) and np.all(np.isfinite(t_next))):
        raise ValueError("non-finite x_prev / t_prev / t_next")
    if np.any(t_next <= t_prev):
        raise ValueError("t_next must be > t_prev for every transition")
    n = x_prev.size
    grid = Grid.make(N)
    Dt = t_next - t_prev

    # windows
    x_floor = min(x_escape(p), float(np.min(x_prev)) - 1.0)
    xmin, xmax, Vmax, _, _ = _lna_path(x_prev, t_prev, t_next, p, n_sub=64, x_floor=x_floor)
    sd = np.sqrt(np.maximum(Vmax, 1e-4 * p.sigma ** 2 * Dt))
    x_lo = np.maximum(xmin - K * sd, x_floor)
    x_hi = xmax + K * sd
    Lw = x_hi - x_lo
    dx = Lw * grid.dx

    # regularized delta: length of the Euler-Maruyama step
    eps = np.minimum((init_cells * dx / p.sigma) ** 2, eps_frac_max * Dt)
    s0 = p.sigma * np.sqrt(eps)

    # time stepping, one transition after the other
    R = int(rannacher_steps) if theta < 1.0 else 0
    q = np.empty((n, N))
    escaped = np.empty(n)
    _solve_all(x_prev, t_prev, t_next, x_lo, x_hi, eps,
               *_model_args(p), int(n_steps), float(theta), R, q, escaped)

    xc = x_lo[:, None] + Lw[:, None] * grid.x_centers[None, :]
    pdf_grid = q / Lw[:, None]
    mass = np.sum(q, axis=1) * grid.dx
    return TransitionSolution(x=xc, pdf_grid=pdf_grid, dx=dx, x_lo=x_lo, x_hi=x_hi,
                              mass=mass, escaped=escaped, eps=eps,
                              init_cells=s0 / dx, x_prev=x_prev, t_prev=t_prev,
                              t_next=t_next, p=p)


def transition_densities_theta(theta, x_obs, t_obs, t0: float, **kw) -> TransitionSolution:
    """All n-1 transitions of an observed path (x_obs[k], t_obs[k]), k=0..n-1."""
    x_obs = np.asarray(x_obs, dtype=float)
    t_obs = np.asarray(t_obs, dtype=float)
    p = theta_to_fp_params(theta, t0)
    return transition_densities(p, x_obs[:-1], t_obs[:-1], t_obs[1:], **kw)


def lna_gaussian_pdf(p: Params, x_prev, t_prev, t_next, n_sub: int = 200):
    """Linear-noise Gaussian approximation of the transition densities (testing only)."""
    x_prev = np.atleast_1d(np.asarray(x_prev, dtype=float))
    x_floor = min(x_escape(p), float(np.min(x_prev)) - 1.0)
    _, _, _, xT, VT = _lna_path(x_prev, t_prev, t_next, p, n_sub, x_floor)

    def q(x):
        s2 = VT[:, None]
        return np.exp(-0.5 * (x - xT[:, None]) ** 2 / s2) / np.sqrt(2 * np.pi * s2)
    return q
