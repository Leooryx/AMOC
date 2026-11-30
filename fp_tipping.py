"""
Numerical solution of the time-inhomogeneous Fokker-Planck equation for the
saddle-node ("fold") tipping model

    dX_t = -[A (X_t - m)^2 + lambda(t)] dt + sigma dW_t,

    lambda(t) = lambda0 * (1 - 1{t >= t0} * (t - t0) / tau_r),

with an absorbing boundary at the FIXED position x = border, and a
reflecting (no-flux) boundary at x = r (the right edge of the numerical
domain, physically far from the dynamics).

The equation is solved on a time interval [t_start, t_end]. The output
is the survival probability S(t) = P(T_tip > t) and the first-passage-time
density f(t) = -dS/dt, i.e. the full distribution of the tipping time
T_tip = inf{t : X_t = border}.

Numerics. Because the absorbing boundary is fixed, the domain [border, r]
does not move and the Fokker-Planck equation is solved directly in x, in
conservative (flux-divergence) form

    p_t = -d_x [ b(x,t) p - D p_x ],     D = sigma^2 / 2,

with p(border, t) = 0 and zero flux at x = r. The first-passage-time density
is read directly off the flux through x = border. Space is discretized with
the Scharfetter-Gummel / Chang-Cooper exponential finite-volume scheme
(positivity preserving and conservative at any grid Peclet number, which
matters here because the drift becomes very large far from m, e.g. near
the border), and time with an implicit theta-method (default backward
Euler), so the linear system solved at each step is an M-matrix. lambda(t)
keeps following its linear ramp for the whole interval; there is no
special treatment of the bifurcation time t_c = t0 + tau_r.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import solve_banded


# --------------------------------------------------------------------------
# User settings
# --------------------------------------------------------------------------

border = -14.0      # fixed position of the absorbing boundary (tipping threshold)


# --------------------------------------------------------------------------
# Model parameters
# --------------------------------------------------------------------------

@dataclass
class Params:
    A: float = 1.0
    m: float = 1.0
    lambda0: float = -0.5
    t0: float = 5.0
    tau_r: float = 20.0
    sigma: float = 0.2
    r: float = 3.0          # right (reflecting) edge of the numerical domain
    border: float = border  # left (absorbing) edge of the numerical domain

    @property
    def t_c(self) -> float:
        """Bifurcation time: lambda(t_c) = 0, the two fixed points merge (diagnostic only)."""
        return self.t0 + self.tau_r


def lam(t: np.ndarray, p: Params) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return np.where(t < p.t0, p.lambda0, p.lambda0 * (1.0 - (t - p.t0) / p.tau_r))


def drift(x: np.ndarray, t: float, p: Params) -> np.ndarray:
    """b(x,t) = -(A (x-m)^2 + lambda(t))."""
    return -(p.A * (x - p.m) ** 2 + lam(t, p))


# --------------------------------------------------------------------------
# Scharfetter-Gummel / Chang-Cooper machinery
# --------------------------------------------------------------------------

def _bernoulli(w: np.ndarray) -> np.ndarray:
    """B(w) = w / (exp(w) - 1), evaluated in a numerically stable way.

    B(0) = 1. For very negative w, B(w) -> -w (upwind limit); for very
    positive w, B(w) -> w*exp(-w) -> 0.
    """
    w = np.asarray(w, dtype=float)
    out = np.empty_like(w)

    small = np.abs(w) < 1e-8
    out[small] = 1.0 - 0.5 * w[small] + (w[small] ** 2) / 12.0

    big_pos = w > 700
    out[big_pos] = w[big_pos] * np.exp(-w[big_pos])

    big_neg = w < -700
    out[big_neg] = -w[big_neg]

    reg = ~(small | big_pos | big_neg)
    out[reg] = w[reg] / np.expm1(w[reg])
    return out


@dataclass
class Grid:
    N: int
    dx: float
    x_centers: np.ndarray
    x_faces: np.ndarray  # length N+1, x_faces[0]=border, x_faces[N]=r

    @staticmethod
    def make(N: int, p: Params) -> "Grid":
        if p.r <= p.border:
            raise ValueError(f"r ({p.r}) must be larger than border ({p.border}).")
        dx = (p.r - p.border) / N
        xc = p.border + (np.arange(N) + 0.5) * dx
        xf = p.border + np.arange(N + 1) * dx
        return Grid(N=N, dx=dx, x_centers=xc, x_faces=xf)


def assemble_operator(t: float, p: Params, grid: Grid):
    """Build the tridiagonal generator L(t) such that dq/dt = L(t) q,
    for the conservative flux form  q_t = -d_x[ b(x,t) q - D q_x ],
    with q(border,t)=0 (Dirichlet, absorbing) and zero flux at x=r (reflecting).

    Returns (sub, diag, super, left_flux_coeff) where left_flux_coeff is the
    coefficient such that the absorbing-boundary flux (and hence the
    first-passage-time density) is J_left = left_flux_coeff * q[0].
    """
    N = grid.N
    dx = grid.dx
    D = 0.5 * p.sigma ** 2

    # Faces k = 0, ..., N-1 (face N carries zero flux by the reflecting
    # condition and needs no formula).
    v = drift(grid.x_faces[:N], t, p)

    h = np.full(N, dx)
    h[0] = dx / 2.0  # absorbing face sits half a cell from the first center

    w = v * h / D
    beta = -(D / h) * _bernoulli(w)  # coefficient of q_k in J_k (its own cell)

    alpha = np.zeros(N)  # coefficient of q_{k-1} in J_k (k=0 has no left cell: Dirichlet 0)
    alpha[1:] = (D / dx) * _bernoulli(-w[1:])

    sub = np.zeros(N)
    diag = np.zeros(N)
    sup = np.zeros(N)

    # cells 0..N-2: dq_i/dt = (J_i - J_{i+1}) / dx
    if N > 1:
        diag[:-1] = (beta[:-1] - alpha[1:]) / dx
        sup[:-1] = -beta[1:] / dx
        sub[1:] = alpha[1:] / dx
    # last cell N-1 (right flux is exactly zero: reflecting)
    diag[N - 1] = beta[N - 1] / dx

    left_flux_coeff = beta[0]  # J_{1/2} = beta[0] * q[0]  (Dirichlet value at border is 0)

    return sub, diag, sup, left_flux_coeff


def _tridiag_matvec(sub, diag, sup, q):
    out = diag * q
    out[1:] += sub[1:] * q[:-1]
    out[:-1] += sup[:-1] * q[1:]
    return out


# --------------------------------------------------------------------------
# Time integration
# --------------------------------------------------------------------------

@dataclass
class Solution:
    t: np.ndarray
    S: np.ndarray            # survival probability S(t) = P(T_tip > t)
    f: np.ndarray            # FPT density f(t) = -dS/dt, same length as t (f[0] is undefined/0)
    q_last: np.ndarray       # final density on the x-grid (diagnostic)
    grid: Grid
    p: Params
    reached_t_end: bool      # False if stopped because S < S_tol (or max_steps) before t_end
    residual_mass: float     # probability mass still surviving at the last time step


def initial_condition(grid: Grid, p: Params, t_start: float,
                      mean_x: Optional[float] = None, std_x: Optional[float] = None) -> np.ndarray:
    """Default initial density: a narrow Gaussian around the stable fixed
    point x_+(t_start) (or around m if there is no fixed point at t_start).
    """
    lam_start = float(lam(t_start, p))
    if mean_x is None:
        mean_x = p.m + np.sqrt(max(-lam_start, 0.0) / p.A)
    if std_x is None:
        curv = 2.0 * p.A * np.sqrt(max(-lam_start, 0.0) / p.A)
        std_x = 3.0 * p.sigma / np.sqrt(curv) if curv > 0 else 3.0 * p.sigma  # rough Kramers width

    x = grid.x_centers
    q0 = np.exp(-0.5 * ((x - mean_x) / std_x) ** 2)
    q0 /= np.sum(q0) * grid.dx  # normalize discretely so S(t_start) = 1 exactly
    return q0


def solve(p: Params, t_end: float, N: int = 600, dt: float = 0.01, t_start: float = 0.0,
          theta: float = 1.0, S_tol: float = 1e-8,
          q0: Optional[np.ndarray] = None, max_steps: Optional[int] = None) -> Solution:
    """Integrate the Fokker-Planck equation forward in time on [t_start, t_end].

    theta = 1.0 -> backward Euler (default: unconditionally stable and
                   positivity preserving).
    theta = 0.5 -> Crank-Nicolson (2nd order in time, but can lose
                   positivity for large steps -- use a smaller dt if so).

    Stops at t_end, or earlier if the surviving mass S(t) drops below
    `S_tol` (everything has tipped: S stays ~0 afterwards).
    """
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be larger than t_start ({t_start}).")

    grid = Grid.make(N, p)
    q = initial_condition(grid, p, t_start) if q0 is None else q0.copy()

    if max_steps is None:
        max_steps = int(np.ceil((t_end - t_start) / dt)) + 1

    ts = [t_start]
    Ss = [float(np.sum(q) * grid.dx)]
    fs = [0.0]

    t = t_start
    old_op = assemble_operator(t, p, grid) if theta < 1.0 else None

    for _ in range(max_steps):
        #if Ss[-1] < S_tol or t >= t_end - 1e-12:
            #break

        dt_eff = min(dt, t_end - t)
        t_new = t + dt_eff

        sub_n, diag_n, sup_n, left_n = assemble_operator(t_new, p, grid)

        # (I - theta*dt*L_new) q_new = (I + (1-theta)*dt*L_old) q_old
        ab = np.zeros((3, grid.N))
        ab[0, 1:] = -theta * dt_eff * sup_n[:-1]
        ab[1, :] = 1.0 - theta * dt_eff * diag_n
        ab[2, :-1] = -theta * dt_eff * sub_n[1:]

        rhs = q.copy()
        if old_op is not None:
            sub_o, diag_o, sup_o, left_o = old_op
            rhs += (1.0 - theta) * dt_eff * _tridiag_matvec(sub_o, diag_o, sup_o, q)
        else:
            left_o = 0.0

        q_new = solve_banded((1, 1), ab, rhs)
        q_new = np.maximum(q_new, 0.0)  # guard against roundoff-level negative values

        J_left = theta * left_n * q_new[0] + (1.0 - theta) * left_o * q[0]
        f_new = -J_left  # rate of absorption = FPT density

        if theta < 1.0:
            old_op = (sub_n, diag_n, sup_n, left_n)

        q = q_new
        t = t_new
        ts.append(t)
        Ss.append(float(np.sum(q) * grid.dx))
        fs.append(float(f_new))

    S = np.array(Ss)
    return Solution(t=np.array(ts), S=S, f=np.array(fs), q_last=q, grid=grid, p=p,
                    reached_t_end=bool(t >= t_end - 1e-12), residual_mass=float(S[-1]))


# --------------------------------------------------------------------------
# Interface used by the inference script
# --------------------------------------------------------------------------

FP_GRID_N = 300     # cells on [border, FP_R]; dx ~ 0.03 for border=-14, FP_R=3
FP_DT = 0.05
FP_R = 3.0          # right (reflecting) edge


def theta_to_fp_params(theta, t0: float) -> Params:
    """theta = (alpha, mu, sigma2, tau, a) -> Params.

    Same reparametrization as hazard_rate():
        m       = mu - alpha / (2*a)
        lambda0 = -alpha**2 / (4*a)
    theta[2] is sigma2 (variance); Params.sigma is the standard deviation.
    """
    alpha, mu, sigma2, tau, a = theta
    m = mu - alpha / (2.0 * a)
    lambda0 = -(alpha ** 2) / (4.0 * a)
    sigma = np.sqrt(sigma2)
    return Params(A=a, m=m, lambda0=lambda0, t0=t0, tau_r=tau, sigma=sigma,
                  r=FP_R, border=border)


# If True, the initial Gaussian is restricted to x > x_-(t0) = m - sqrt(-lambda0/A)
# (the unstable equilibrium at t0), which reproduces the initial condition of the
# previous moving-boundary version. If False, the Gaussian covers the whole domain
# [border, r]; any initial mass below x_-(t0) then tips almost immediately after t0.
FP_IC_ABOVE_UNSTABLE = False 


def tipping_curve_fp(theta, t0: float, T: float, N: int = FP_GRID_N, dt: float = FP_DT,
                     ic_above_unstable: bool = FP_IC_ABOVE_UNSTABLE):
    """Return (t, P(T_tip < t | theta)) on [t0, T], from one solve integrated up to T."""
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
    """P(T_tip < T | theta), solved directly from the Fokker-Planck
    equation, integrated from t0 up to T only. Drop-in replacement for:
        r = hazard_rate(t_grid, theta)
        H = cumulative_trapezoid(r, t_grid, initial=0)
        proba = 1.0 - np.exp(-H[-1])
    theta unpacks as (alpha, mu, sigma2, tau, a).
    """
    alpha, mu, sigma2, tau, a = theta

    if necc:
        print("Deterministic bifurcation time t_c = t0 + tau:", tau + t0)

    if T <= t0:
        return 0.0     # negligible pre-ramp noise-induced tipping
    
    t, P = tipping_curve_fp(theta, t0, T, N=N, dt=dt)
    return float(P[-1])

    # maybe need to delete this
    """try:
        t, P = tipping_curve_fp(theta, t0, T, N=N, dt=dt)
        # The solve ends exactly at T, unless it stopped earlier because
        # S < S_tol (everything has tipped): then P[-1] ~ 1 is the answer.
        return float(P[-1])
    except Exception:
        # Nelder-Mead can transiently probe pathological corners of theta.
        # Rather than crash the whole optimization, report "no tipping" for
        # that one evaluation -- it will never be the maximizer of
        # possibility, which is all that matters for the supremum search.
        return 0.0"""