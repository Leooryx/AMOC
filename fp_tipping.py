"""
Numba-accelerated version of the fold-tipping Fokker-Planck solver.

Same model, same scheme (Scharfetter-Gummel / Chang-Cooper in space,
theta-method in time), same public interface:

    solve, tipping_curve_fp, proba_tip_before_fp, survival_fp, log_survival_fp

plus a parallel batch helper, log_survival_fp_many, for evaluating many
parameter vectors at once (e.g. inside MCMC / likelihood evaluation).

Where the speed comes from
--------------------------
1. The whole time loop runs inside one @njit function, so there is no
   Python overhead per step (in the original, each step makes ~30 small
   numpy calls plus a scipy call, and with N=200 that overhead is most of
   the run time).
2. B(w) and B(-w) share one expm1 call (exponentials are the main cost
   once the loop is compiled).
3. scipy.special.exprel and scipy.linalg.solve_banded can't be called from
   Numba, so they are replaced by a scalar Bernoulli function and a
   Thomas (tridiagonal) solver. Thomas needs no pivoting here: the matrix
   I - theta*dt*L is an M-matrix and column diagonally dominant (the
   scheme is conservative).
4. Assembly works in place on preallocated arrays: nothing is allocated
   inside the loop.
5. log_survival_fp_many spreads independent theta vectors across cores
   with prange.

The first call compiles (a few seconds); cache=True stores the compiled
code on disk so later Python sessions skip that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numba import njit, prange

from constants import *


# --------------------------------------------------------------------------
# Model parameters (unchanged)
# --------------------------------------------------------------------------

@dataclass
class Params:
    A: float = 1.0
    m: float = 1.0
    lambda0: float = -0.5
    t0: float = 5.0
    tau_r: float = 20.0
    sigma: float = 0.2
    r: float = 3.0
    border: float = border

    @property
    def t_c(self) -> float:
        return self.t0 + self.tau_r


def lam(t, p: Params):
    t = np.asarray(t, dtype=float)
    return np.where(t < p.t0, p.lambda0, p.lambda0 * (1.0 - (t - p.t0) / p.tau_r))


@dataclass
class Grid:
    N: int
    dx: float
    x_centers: np.ndarray
    x_faces: np.ndarray

    @staticmethod
    def make(N: int, p: Params) -> "Grid":
        if p.r <= p.border:
            raise ValueError(f"r ({p.r}) must be larger than border ({p.border}).")
        dx = (p.r - p.border) / N
        xc = p.border + (np.arange(N) + 0.5) * dx
        xf = p.border + np.arange(N + 1) * dx
        return Grid(N=N, dx=dx, x_centers=xc, x_faces=xf)


# --------------------------------------------------------------------------
# Numba kernels
# --------------------------------------------------------------------------

@njit(cache=True)
def _bernoulli(w):
    """B(w) = w / (exp(w) - 1), B(0) = 1. Equal to 1/exprel(w)."""
    if abs(w) < 1e-10:
        return 1.0 - 0.5 * w
    # expm1 overflows to inf for w > ~709, giving B -> 0 (the correct limit);
    # for very negative w, expm1 -> -1 and B -> -w (the upwind limit).
    return w / math.expm1(w)


@njit(cache=True)
def _bernoulli_pair(w):
    """(B(w), B(-w)) from a single expm1, using B(w) = B(-w) * exp(-w).
    Avoids the cancellation in B(-w) = B(w) + w."""
    if abs(w) < 1e-10:
        return 1.0 - 0.5 * w, 1.0 + 0.5 * w
    if w > 0.0:
        em = math.expm1(-w)          # in (-1, 0)
        b_neg = -w / em              # B(-w)
        return b_neg * (1.0 + em), b_neg
    ep = math.expm1(w)               # in (-1, 0)
    b_pos = w / ep                   # B(w)
    return b_pos, b_pos * (1.0 + ep)


@njit(cache=True)
def _lam(t, lambda0, t0, tau_r):
    if t < t0:
        return lambda0
    return lambda0 * (1.0 - (t - t0) / tau_r)


@njit(cache=True)
def _assemble(t, A, m, lambda0, t0, tau_r, D, x_left, dx,
              sub, diag, sup, beta, alpha):
    """Fill sub, diag, sup in place with the generator L(t).
    Returns left_flux_coeff (J_left = left_flux_coeff * q[0])."""
    N = diag.shape[0]
    lam_t = _lam(t, lambda0, t0, tau_r)

    for k in range(N):
        x = x_left + k * dx                       # face k
        v = -(A * (x - m) * (x - m) + lam_t)      # drift at face k
        h = 0.5 * dx if k == 0 else dx
        w = v * h / D
        b_pos, b_neg = _bernoulli_pair(w)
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
    """Solve (I - c*L) out = rhs for tridiagonal L = (sub, diag, sup)."""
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
    q_new = np.empty(N)
    rhs = np.empty(N)
    cp = np.empty(N)
    dp = np.empty(N)
    beta = np.empty(N)
    alpha = np.empty(N)
    sub_n = np.empty(N); diag_n = np.empty(N); sup_n = np.empty(N)
    sub_o = np.empty(N); diag_o = np.empty(N); sup_o = np.empty(N)

    t = t_start
    ts[0] = t
    Ss[0] = q.sum() * dx
    fs[0] = 0.0

    left_o = 0.0
    if theta < 1.0:
        left_o = _assemble(t, A, m, lambda0, t0, tau_r, D, x_left, dx,
                           sub_o, diag_o, sup_o, beta, alpha)

    n = 0
    for _ in range(max_steps):
        if t >= t_end - 1e-12:
            break
        if stop_on_S_tol and Ss[n] < S_tol:
            break

        dt_eff = min(dt, t_end - t)
        t_new = t + dt_eff
        left_n = _assemble(t_new, A, m, lambda0, t0, tau_r, D, x_left, dx,
                           sub_n, diag_n, sup_n, beta, alpha)

        # rhs = (I + (1-theta) dt L_old) q
        if theta < 1.0:
            cexp = (1.0 - theta) * dt_eff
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

        _thomas_implicit(sub_n, diag_n, sup_n, theta * dt_eff, rhs, q_new, cp, dp)

        s = 0.0
        for i in range(N):
            if q_new[i] < 0.0:
                q_new[i] = 0.0
            s += q_new[i]

        J_left = theta * left_n * q_new[0] + (1.0 - theta) * left_o * q[0]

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
def _gaussian_ic(N, x_left, dx, mean_x, std_x):
    q = np.empty(N)
    s = 0.0
    for i in range(N):
        x = x_left + (i + 0.5) * dx
        z = (x - mean_x) / std_x
        q[i] = math.exp(-0.5 * z * z)
        s += q[i]
    s *= dx
    for i in range(N):
        q[i] /= s
    return q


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

    q = _gaussian_ic(N, x_left, dx, mu, 1.0)
    q_new = np.empty(N)
    cp = np.empty(N); dp = np.empty(N)
    beta = np.empty(N); alpha = np.empty(N)
    sub = np.empty(N); diag = np.empty(N); sup = np.empty(N)

    log_S = 0.0
    t = t0
    while t < T - 1e-12:
        dt_eff = min(dt, T - t)
        t += dt_eff
        _assemble(t, A, m, lambda0, t0, tau, D, x_left, dx, sub, diag, sup, beta, alpha)
        _thomas_implicit(sub, diag, sup, dt_eff, q, q_new, cp, dp)
        s = 0.0
        for i in range(N):
            if q_new[i] < 0.0:
                q_new[i] = 0.0
            s += q_new[i]
        s *= dx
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


# --------------------------------------------------------------------------
# Python-level interface (same signatures as before)
# --------------------------------------------------------------------------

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
    return _gaussian_ic(grid.N, p.border, grid.dx, float(mean_x), float(std_x))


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
        float(p.A), float(p.m), float(p.lambda0), float(p.t0), float(p.tau_r),
        float(p.sigma), float(p.border), float(grid.dx),
        int(max_steps), float(S_tol), bool(stop_on_S_tol))

    return Solution(t=ts, S=S, f=f, q_last=q_last, grid=grid, p=p,
                    reached_t_end=bool(t >= t_end - 1e-12), residual_mass=float(S[-1]))


FP_GRID_N = 200
FP_DT = 0.1
FP_R = 3.0
FP_IC_ABOVE_UNSTABLE = False


def theta_to_fp_params(theta, t0: float) -> Params:
    alpha, mu, sigma2, tau, a = theta
    m = mu - alpha / (2.0 * a)
    lambda0 = -(alpha ** 2) / (4.0 * a)
    sigma = np.sqrt(sigma2)
    return Params(A=a, m=m, lambda0=lambda0, t0=t0, tau_r=tau, sigma=sigma,
                  r=FP_R, border=border)


def tipping_curve_fp(theta, t0: float, T: float, N: int = FP_GRID_N, dt: float = FP_DT,
                     ic_above_unstable: bool = FP_IC_ABOVE_UNSTABLE):
    p = theta_to_fp_params(theta, t0)
    grid = Grid.make(N, p)
    q0 = initial_condition(grid, p, t_start=t0, mean_x=theta[1], std_x=1.0)
    if ic_above_unstable:
        x_unstable = p.m - np.sqrt(-p.lambda0 / p.A)
        q0 = q0 * (grid.x_centers > x_unstable)
        q0 /= np.sum(q0) * grid.dx
    sol = solve(p, t_end=T, N=N, dt=dt, theta=1.0, S_tol=1e-10, t_start=t0, q0=q0)
    return sol.t, np.clip(1.0 - sol.S, 0.0, 1.0)


def proba_tip_before_fp(theta, T: float, t0: float,
                        N: int = FP_GRID_N, dt: float = FP_DT, necc: bool = False) -> float:
    alpha, mu, sigma2, tau, a = theta
    if necc:
        print("Deterministic bifurcation time t_c = t0 + tau:", tau + t0)
    if T <= t0:
        return 0.0
    t, P = tipping_curve_fp(theta, t0, T, N=N, dt=dt)
    return float(P[-1])


def survival_fp(theta, T: float, t0: float,
                N: int = FP_GRID_N, dt: float = FP_DT) -> float:
    if T <= t0:
        return 1.0
    p = theta_to_fp_params(theta, t0)
    grid = Grid.make(N, p)
    q0 = initial_condition(grid, p, t_start=t0, mean_x=theta[1], std_x=1.0)
    sol = solve(p, t_end=T, N=N, dt=dt, theta=1.0, S_tol=1e-10, t_start=t0, q0=q0)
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