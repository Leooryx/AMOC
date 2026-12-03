"""
Post-processing of the files written by run_experiments.py.

Per experiment (written in the experiment folder `<exp>/`):
    <exp>_hist_box<size>.png             increase of credibility / necessity per bin
    <exp>_credibility_intervals.txt      95% credibility interval of every parameter (+ t_c)
    <exp>_tipping_density_M<M>.png       M simulations at the MLE + empirical / EK / FP
                                         densities of the tipping time

Across experiments (written in `outputs/`):
    Baseline_vs_Widened_possTip.png      cumulative credibility / necessity (Widened dotted)
    <exp>_MC_trajectories.png            Monte Carlo trajectories for several parameter sets
    <exp>_MC_param_sets.txt              parameter sets, possibility values and colors used
"""

import os
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from utils import *
from likelihoods import *
from constants import *


EXPERIMENT_NAMES = ["Baseline", "Widened", "FP_transition"]
params = ["alpha", "mu", "sigma2", "tau", "a"]
ORIGIN_YEAR = 1924          # t_c = tau + ORIGIN_YEAR
CI_LEVEL = 0.95             # credibility level of the intervals
OUTPUTS_DIR = "outputs"


# =============================================================================
# Paths of the files written by run_experiments.py
# =============================================================================

def experiment_paths(exp_name):
    p = lambda suffix: os.path.join(exp_name, f"{exp_name}_{suffix}")
    return {
        "dir": exp_name,
        "mle": p("mle.json"),
        "profiles": p("marginal_profiles.txt"),
        "poss_nec": p("poss_nec.txt"),
    }


def experiment_is_complete(exp_name):
    paths = experiment_paths(exp_name)
    return all(os.path.exists(paths[k]) for k in ("mle", "profiles", "poss_nec"))


# =============================================================================
# Loaders
# =============================================================================

def load_mle(exp_name):
    with open(experiment_paths(exp_name)["mle"]) as f:
        return json.load(f)


def load_poss_nec(exp_name):
    """Returns a dict: T, poss, nec, <param>, marg_<param>."""
    data = np.loadtxt(experiment_paths(exp_name)["poss_nec"], comments="#", ndmin=2)
    cols = ["T", "poss", "nec"] + params + [f"marg_{p}" for p in params]
    return {c: data[:, k] for k, c in enumerate(cols)}


def load_profiles(exp_name):
    """Returns (profiles, grids), two dicts indexed by parameter name."""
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


# =============================================================================
# 1) Histograms of credibility / necessity
# =============================================================================

def plot_histograms(exp_name, box_size, t_c=None):
    """Bars of width `box_size` (years). The height of a bar is the increase of the
    cumulative curve P(T_tip < t) (resp. N(T_tip < t)) over that bin, read off the
    saved curve by linear interpolation.
    Note: the curve is saved on 50 points only, so a box smaller than the grid
    spacing does not bring extra information."""
    d = load_poss_nec(exp_name)
    T = d["T"]

    edges = np.append(np.arange(T[0], T[-1], box_size), T[-1])
    widths = np.diff(edges)
    d_poss = np.diff(np.interp(edges, T, d["poss"]))
    d_nec = np.diff(np.interp(edges, T, d["nec"]))

    plt.figure(figsize=(8, 5))
    plt.bar(edges[:-1], d_poss, width=widths, align="edge", color="blue", alpha=0.35,
            edgecolor="blue", linewidth=0.6, label=r"Credibility $\bar{P}$")
    plt.bar(edges[:-1], d_nec, width=widths, align="edge", color="yellow", alpha=0.5,
            edgecolor="goldenrod", linewidth=0.6, label=r"Necessity $N$")
    if t_c is not None:
        plt.axvline(t_c, color="red", linestyle="--", alpha=0.7, label=f"$t_c$ from MLE (~ {t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel(f"Increase over {box_size:g} years")
    plt.title(f"{exp_name}: tipping credibility / necessity per {box_size:g}-year bin")
    plt.grid(alpha=0.3)
    plt.legend()

    path = os.path.join(exp_name, f"{exp_name}_hist_box{box_size:g}.png")
    plt.savefig(path)
    plt.close()
    return path


# =============================================================================
# 2) Credibility intervals
# =============================================================================

def credibility_interval(grid, profile, level=CI_LEVEL):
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


def write_credibility_intervals(exp_name, level=CI_LEVEL):
    profiles, grids = load_profiles(exp_name)
    best = load_mle(exp_name)["best_params"]

    rows = []
    for p in params:
        lo, up, lo_t, up_t = credibility_interval(grids[p], profiles[p], level)
        rows.append((p, best[p], lo, up, lo_t, up_t))

    # t_c = tau + ORIGIN_YEAR
    _, tau_mle, lo, up, lo_t, up_t = rows[params.index("tau")]
    rows.append(("t_c", tau_mle + ORIGIN_YEAR, lo + ORIGIN_YEAR, up + ORIGIN_YEAR, lo_t, up_t))

    path = os.path.join(exp_name, f"{exp_name}_credibility_intervals.txt")
    with open(path, "w") as f:
        f.write(f"# {exp_name}: {level:.0%} credibility intervals "
                f"(alpha-cut of the marginal possibility at {1 - level:.2f})\n")
        f.write(f"# t_c = tau + {ORIGIN_YEAR}\n")
        f.write("# '*' = the possibility is still above the threshold at the edge of the grid:\n")
        f.write("#       the true bound lies beyond the grid (widen intervals[p] in constants.py)\n")
        f.write("# param\tMLE\tlower\tupper\n")
        for p, mle, lo, up, lo_t, up_t in rows:
            f.write(f"{p}\t{mle:.6g}\t{lo:.6g}{'*' if lo_t else ''}\t{up:.6g}{'*' if up_t else ''}\n")
    return path


# =============================================================================
# 3) M simulations at the MLE + densities of the tipping time
# =============================================================================

def plot_tipping_time_density(exp_name, M=1000, n_draw=50, seed=0, t_end=2500.0):
    """Runs M trajectories with the MLE parameters of `exp_name` (x_traj, absorbed
    at `border`) and plots on one figure:
      - n_draw of the M trajectories (grey; all M are used for the empirical density)
      - stable m + sqrt(|lambda|/A) (solid blue) and unstable m - sqrt(|lambda|/A)
        (dotted blue) positions, drawn while lambda(t) < 0
      - t_c (dotted red) and t_star_MLE (dotted green)
      - tipping-time densities on a second y-axis: empirical KDE (dotted black),
        Eyring-Kramers (dashed black), Fokker-Planck (solid black).
    Simulations start at t0 with X0 ~ N(mu, 1), the same initial law as the FP
    solver (tipping_curve_fp), so that the three densities are comparable.
    The empirical density is multiplied by the fraction of paths that tipped
    before t_end, so it has the same normalisation as the FP density."""
    import fp_tipping as fp
    from scipy.stats import gaussian_kde

    if seed is not None:
        np.random.seed(seed)  # x_traj uses np.random

    mle = load_mle(exp_name)
    best = mle["best_params"]
    theta = [best[p] for p in params]
    p_full = {**mle["other_params"], **best}
    p_full["t0"] = t0
    p_full["t_c"] = best["tau"] + t0
    a, m, lambda0, tau = p_full["a"], p_full["m"], p_full["lambda0"], p_full["tau"]
    t_c = p_full["t_c"]
    scale = (tau / (a * abs(lambda0))) ** (1.0 / 3.0)
    t_star_MLE = t_c + 2.33811 * scale - (1.0 / border) * scale

    # --- M simulations --------------------------------------------------------
    tips, drawn = [], []
    for j in range(M):
        X0 = best["mu"] + np.random.normal(0, 1)
        res = X_traj(p_full, X0, border, t_start=t0, t_end=t_end, delta_t=delta_t)
        if res["tipped"]:
            tips.append(res["tip"])
        if j < n_draw:
            drawn.append(res["X"])
    tips = np.asarray(tips)
    frac_tipped = tips.size / M

    # time window of the plot
    t_hi = max(t_star_MLE, np.quantile(tips, 0.995) if tips.size else t_c) + 15.0
    t_hi = min(t_hi, t_end)
    t_grid = np.linspace(t0, t_hi, 2000)

    # --- densities --------------------------------------------------------------
    emp = gaussian_kde(tips)(t_grid) * frac_tipped if tips.size > 1 else None

    ek = proba_tipping_threshold(t_hi, best, work_density=True)["density"](t_grid)

    p_fp = fp.theta_to_fp_params(theta, t0)
    grid = fp.Grid.make(fp.FP_GRID_N, p_fp)
    q0 = fp.initial_condition(grid, p_fp, t_start=t0, mean_x=best["mu"], std_x=1.0)
    sol = fp.solve(p_fp, t_end=t_hi, N=fp.FP_GRID_N, dt=fp.FP_DT, theta=1.0,
                   t_start=t0, q0=q0)

    # --- stable / unstable positions -------------------------------------------
    lam_t = np.where(t_grid < t0, lambda0, lambda0 * (1.0 - (t_grid - t0) / tau))
    root = np.where(lam_t < 0, np.sqrt(np.abs(lam_t) / a), np.nan)
    stable, unstable = m + root, m - root

    # --- figure -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, X in enumerate(drawn):
        ax.plot(t0 + np.arange(len(X)) * delta_t, X, color="grey", lw=0.5, alpha=0.3,
                label=f"Simulated paths ({len(drawn)} of {M})" if k == 0 else None)
    ax.plot(t_grid, stable, color="blue", lw=1.5, label=r"Stable state $m+\sqrt{|\lambda|/A}$")
    ax.plot(t_grid, unstable, color="blue", lw=1.5, ls=":",
            label=r"Unstable state $m-\sqrt{|\lambda|/A}$")
    ax.axvline(t_c, color="red", ls=":", lw=1.5, label=f"$t_c$ (~ {t_c:.1f})")
    ax.axvline(t_star_MLE, color="green", ls=":", lw=1.5,
               label=f"$t^*_{{MLE}}$ (~ {t_star_MLE:.1f})")
    ax.set_ylim(-4, 1.5)
    ax.set_xlim(t0, t_hi)
    ax.set_xlabel("Year")
    ax.set_ylabel("$X_t$ State")
    ax.grid(True, ls=":", alpha=0.4)

    ax2 = ax.twinx()
    if emp is not None:
        ax2.plot(t_grid, emp, color="black", ls=":", lw=1.8, label=f"Empirical density (M = {M})")
    ax2.plot(t_grid, ek, color="black", ls="--", lw=1.5, label="EK density")
    ax2.plot(sol.t, sol.f, color="black", ls="-", lw=1.5, label="FP density")
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("Tipping-time density")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.set_title(f"{exp_name}: {M} simulations at the MLE and tipping-time densities")
    fig.tight_layout()

    path = os.path.join(exp_name, f"{exp_name}_tipping_density_M{M}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"[{exp_name}] {tips.size}/{M} paths tipped before {t_end:g}; "
          f"mean tipping time {tips.mean() if tips.size else np.nan:.2f}, "
          f"t_c = {t_c:.2f}, t*_MLE = {t_star_MLE:.2f}")
    return path


def analyse_experiment(exp_name, box_sizes):
    if not experiment_is_complete(exp_name):
        print(f"[{exp_name}] files missing, skipped.")
        return
    best = load_mle(exp_name)["best_params"]
    t_c = best["tau"] + ORIGIN_YEAR
    for box in box_sizes:
        print(f"[{exp_name}] wrote {plot_histograms(exp_name, box, t_c)}")
    print(f"[{exp_name}] wrote {write_credibility_intervals(exp_name)}")
    print(f"[{exp_name}] wrote {plot_tipping_time_density(exp_name, M=1000)}")


# =============================================================================
# outputs/ 1) Cumulative credibility / necessity of several experiments
# =============================================================================

def plot_compare_possTip(exp_names=("Baseline", "Widened"), linestyles=("-", ":")):
    plt.figure(figsize=(8, 5))
    for exp_name, ls in zip(exp_names, linestyles):
        if not experiment_is_complete(exp_name):
            print(f"[{exp_name}] files missing, not in the comparison plot.")
            continue
        d = load_poss_nec(exp_name)
        t_c = load_mle(exp_name)["best_params"]["tau"] + ORIGIN_YEAR
        plt.plot(d["T"], d["poss"], ls, lw=2, color="blue", label=rf"{exp_name}: credibility $\bar{{P}}$")
        plt.plot(d["T"], d["nec"], ls, lw=2, color="orange", label=rf"{exp_name}: necessity $N$")
        plt.axvline(t_c, color="red", linestyle=ls, alpha=0.7, label=f"{exp_name}: $t_c$ (~ {t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title("OMP of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)

    path = os.path.join(OUTPUTS_DIR, f"{'_vs_'.join(exp_names)}_possTip.png")
    plt.savefig(path)
    plt.close()
    return path


def plot_compare_marginals(exp_names=("Baseline", "Widened"), linestyles=("-", ":"),
                           mle_colors=("black", "grey"), text_heights=(0.4, 0.75)):
    """Marginal possibility functions of several experiments on the same graph, in
    the style of plot_profiles: one panel per parameter (same colors), one line
    style per experiment (Widened dotted), MLE of each experiment as a vertical line."""
    n_params = len(params)
    labels = ['alpha', 'mu', 'sigma2', 'tau', 'a']
    default_colors = ['#204878', '#3870b0', '#6098d8', '#cc4c02', '#ec7014', '#8c510a']
    colors = default_colors[:n_params]
 
    fig, axes = plt.subplots(1, n_params, figsize=(3.6 * n_params, 4), sharey=True)
 
    for exp_name, ls, mle_c, h in zip(exp_names, linestyles, mle_colors, text_heights):
        if not experiment_is_complete(exp_name):
            print(f"[{exp_name}] files missing, not in the marginals plot.")
            continue
        profiles, grids = load_profiles(exp_name)
        estimates = load_mle(exp_name)["best_params"]
 
        for idx, key in enumerate(params):
            ax = axes[idx]
            ax.plot(grids[key], profiles[key], color=colors[idx], linestyle=ls, linewidth=2.5,
                    label=rf'$\pi(\theta|X)$ {exp_name}')
 
            x = estimates[key]
            ax.axvline(x, color=mle_c, linestyle=':', label=f'MLE {exp_name}')
            ax.text(x, h, f"{x:.3g}", rotation=90, ha='left', va='top', fontsize=9, color=mle_c)
 
    for idx, key in enumerate(params):
        ax = axes[idx]
        ax.set_title(labels[idx], fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=':', alpha=0.5)
 
        if idx == 0:
            ax.set_ylabel('Possibility ', fontsize=12)
            ax.legend(loc='upper right', fontsize=8)
 
    plt.suptitle(f"Marginalized possibilities: {' vs '.join(exp_names)}", fontsize=10, fontweight='bold')
    plt.tight_layout()
 
    path = os.path.join(OUTPUTS_DIR, f"{'_vs_'.join(exp_names)}_marginals.png")
    plt.savefig(path)
    plt.close(fig)
    return path




# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    BOX_SIZES = [5]   # bin of years

    # --- per experiment -----------------------------------------------------
    for exp_name in EXPERIMENT_NAMES:
        analyse_experiment(exp_name, BOX_SIZES)

    # --- outputs/ -----------------------------------------------------------
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    print(f"wrote {plot_compare_possTip(('Baseline', 'Widened'))}")

    # Monte Carlo: one list [alpha, mu, sigma2, tau, a] per parameter set, e.g.
    #   PARAM_SETS = [[alpha1, m1, s1, t1, a1], [alpha2, m2, s2, t2, a2], ...
    # Default example: the MLE, and the MLE with tau at each bound of its 95% interval.
    
    # careful, this MC experiments depend on the chosen liklihood!
    MC_EXPERIMENT = "Baseline"
    if experiment_is_complete(MC_EXPERIMENT):
        best = load_mle(MC_EXPERIMENT)["best_params"]
        profiles, grids = load_profiles(MC_EXPERIMENT)
        tau_lo, tau_up, _, _ = credibility_interval(grids["tau"], profiles["tau"])
        
        print(f"wrote {plot_compare_marginals(('Baseline', 'Widened'))}")

        # old code for printing simulations with diff poss values. 
        mle_set = [best[p] for p in params]
        PARAM_SETS = [
            mle_set,
            [3.06, 0.25, 0.55, 140.63, 0.86]
        ]
        