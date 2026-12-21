"""Every figure of the experiments. The functions only plot: their inputs are computed elsewhere."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from constants import params, intervals, t0, delta_t


PARAM_COLORS = ["#204878", "#3870b0", "#6098d8", "#cc4c02", "#ec7014"]
PARAM_LABELS = {"alpha": r"$\alpha$", "mu": r"$\mu$", "sigma2": r"$\sigma^2$", "tau": r"$\tau$", "a": r"$a$"}


# =============================================================================
# Marginal possibility profiles
# =============================================================================

def _draw_profiles(axes, profiles, grids, estimates, label, ls="-", mle_color="black",
                   mle_label="MLE Global", text_height=0.4):
    for idx, key in enumerate(params):
        ax = axes[idx]
        ax.plot(grids[key], profiles[key], color=PARAM_COLORS[idx], linestyle=ls, linewidth=2.5, label=label)
        if key in estimates:
            x = estimates[key]
            ax.axvline(x, color=mle_color, linestyle=":", label=mle_label)
            ax.text(x, text_height, f"{x:.2f}", rotation=90, ha="left", va="top", fontsize=9, color=mle_color)


def _finish_profiles(fig, axes, pic_name, title, legend_fontsize=None):
    for idx, key in enumerate(params):
        ax = axes[idx]
        ax.set_title(key, fontsize=14, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.set_ylabel("Possibility ", fontsize=12)
            ax.legend(loc="upper right", fontsize=legend_fontsize)

    plt.suptitle(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(pic_name)
    plt.close(fig)


def plot_profiles(profiles, estimates, pic_name, grids=None):
    """One row with the 1D marginal possibility of each parameter."""
    grids = intervals if grids is None else grids
    fig, axes = plt.subplots(1, len(params), figsize=(3.6 * len(params), 4), sharey=True)
    _draw_profiles(axes, profiles, grids, estimates, r"$\pi(\theta|X)$")
    _finish_profiles(fig, axes, pic_name, "Marginalized possibilities")


def plot_compare_marginals(experiments, pic_name, linestyles=("-", ":"),
                           mle_colors=("black", "darklategrey"), text_heights=(0.4, 0.75)):
    """Marginal possibilities of several experiments on the same graph, one line style per experiment.
    experiments: list of (exp_name, profiles, grids, estimates)."""
    fig, axes = plt.subplots(1, len(params), figsize=(3.6 * len(params), 4), sharey=True)
    for (exp_name, profiles, grids, estimates), ls, mle_c, h in zip(experiments, linestyles, mle_colors, text_heights):
        _draw_profiles(axes, profiles, grids, estimates, rf"$\pi(\theta|X)$ {exp_name}", ls=ls,
                       mle_color=mle_c, mle_label=f"MLE {exp_name}", text_height=h)
    names = [e[0] for e in experiments]
    _finish_profiles(fig, axes, pic_name, f"Marginalized possibilities: {' vs '.join(names)}", legend_fontsize=8)


def plot_profiles_matrix(profiles, estimates, pic_name, grids, axis2d, Z2d, levels=(0.2, 0.5, 0.9)):
    """5x5 matrix. Diagonal: 1D marginal possibility of each parameter. Off-diagonal
    (row i, col j): level curves of the joint marginal possibility of (theta_j on x,
    theta_i on y), Z2d[(i, j)] for i < j on the grids axis2d."""
    n_params = len(params)
    levels = sorted(levels)
    low = levels[0]

    # displayed range of each parameter: where its 1D marginal >= 0.5 * lowest level, plus one step
    zoom = {}
    for k in params:
        g, prof = np.asarray(grids[k], float), np.asarray(profiles[k], float)
        inside = np.flatnonzero(prof >= 0.5 * low)
        lo, hi = (0, len(g) - 1) if inside.size == 0 else (max(inside[0] - 1, 0), min(inside[-1] + 1, len(g) - 1))
        zoom[k] = (g[lo], g[hi])

    level_colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(levels)))[::-1]
    fig, axes = plt.subplots(n_params, n_params, figsize=(2.6 * n_params, 2.6 * n_params),
                             sharex="col", squeeze=False)

    for r in range(n_params):
        for c in range(n_params):
            ax = axes[r, c]
            kr, kc = params[r], params[c]

            if r == c:
                ax.plot(grids[kc], profiles[kc], color=PARAM_COLORS[c], linewidth=2)
                for lev, col in zip(levels, level_colors):
                    ax.axhline(lev, color=col, linestyle="--", linewidth=0.8)
                if kc in estimates:
                    ax.axvline(estimates[kc], color="black", linestyle=":")
                ax.set_ylim(-0.05, 1.05)
                ax.yaxis.tick_right()
                ax.tick_params(axis="y", labelsize=7)
                ax.set_title(kc, fontsize=12, fontweight="bold")
            else:
                Z = Z2d[(r, c)] if r < c else Z2d[(c, r)].T   # rows = y = theta_r
                X, Y = np.meshgrid(axis2d[kc], axis2d[kr])
                if np.nanmax(Z) >= low:
                    ax.contour(X, Y, Z, levels=levels, colors=level_colors, linewidths=1.5)
                if kr in estimates and kc in estimates:
                    ax.plot(estimates[kc], estimates[kr], marker="*", color="black", markersize=8)
                ax.set_ylim(*zoom[kr])
                if c == 0:
                    ax.set_ylabel(kr, fontsize=12)
                else:
                    ax.tick_params(labelleft=False)

            ax.set_xlim(*zoom[kc])
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.tick_params(axis="both", labelsize=7)
            if r == n_params - 1:
                ax.set_xlabel(kc, fontsize=12)
                ax.tick_params(axis="x", labelrotation=45)

    handles = [Line2D([], [], color=col, linewidth=1.5, label=fr"$\pi = {lev:g}$")
               for lev, col in zip(levels, level_colors)]
    handles.append(Line2D([], [], color="black", marker="*", linestyle=":", label="MLE Global"))
    fig.legend(handles=handles, loc="upper right", fontsize=10, frameon=True)

    fig.suptitle("Marginalized possibilities (diagonal: 1D, off-diagonal: joint level curves)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    fig.savefig(pic_name)
    plt.close(fig)


def plot_credibility_intervals(all_intervals, all_best_params, pic_name):
    """all_intervals[func][param] = (lower, upper), all_best_params[func][param] = MLE."""
    colors = {"OU_negloglik": "#204878", "pseudo_negloglik": "#3870b0", "joint": "#cc4c02", "product": "#ec7014"}

    params_ = list(next(iter(all_intervals.values())).keys())
    functions = list(all_intervals.keys())

    fig, axes = plt.subplots(len(params_), 1, figsize=(7, 1.3 * len(params_)), constrained_layout=True)
    if len(params_) == 1:
        axes = [axes]

    for ax, param in zip(axes, params_):
        y = np.arange(len(functions))[::-1]
        for i, func in enumerate(functions):
            lb, ub = all_intervals[func][param]
            ax.hlines(y=y[i], xmin=lb, xmax=ub, color=colors.get(func, "steelblue"), linewidth=4)
            ax.scatter(all_best_params[func][param], y[i], color="black", s=35, zorder=3)

        ax.set_yticks(y)
        ax.set_yticklabels(functions)
        ax.set_title(param, fontsize=12, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.4)
    plt.savefig(pic_name)
    plt.close(fig)


# =============================================================================
# Possibility / necessity of tipping
# =============================================================================

def plot_poss_nec(exp_name, T_values, poss_values, nec_values, t_c, path):
    plt.figure(figsize=(8, 5))
    plt.plot(T_values, poss_values, lw=2, color="blue", label=r"Credibility $\bar{P}(T_{tip} < t)$")
    plt.plot(T_values, nec_values, lw=2, color="orange", label=r"Necessity $N(T_{tip} < t)$")
    plt.axvline(x=t_c, color="red", linestyle="--", alpha=0.7, label=f"$t_c$ from MLE (~{t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title(f"{exp_name}: OPM of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(path)
    plt.close()


def plot_compare_possTip(curves, path):
    """curves: list of (exp_name, linestyle, T, poss, nec, t_c)."""
    plt.figure(figsize=(8, 5))
    for exp_name, ls, T, poss, nec, t_c in curves:
        plt.plot(T, poss, ls, lw=2, color="blue", label=rf"{exp_name}: credibility $\bar{{P}}$")
        plt.plot(T, nec, ls, lw=2, color="orange", label=rf"{exp_name}: necessity $N$")
        plt.axvline(t_c, color="red", linestyle=ls, alpha=0.7, label=f"{exp_name}: $t_c$ (~ {t_c:.1f})")
    plt.xlabel("Year")
    plt.ylabel("Credibility / Necessity")
    plt.title("OPM of observing AMOC collapse before time t")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.savefig(path)
    plt.close()


def plot_evol_params(exp_name, T_values, opt, profiles, grids, t_c, path):
    """Optimal parameters of the possibility, colored by their marginal possibility."""
    cmap_byr = LinearSegmentedColormap.from_list("BlueYellowRed", ["blue", "yellow", "red"])

    fig, axes = plt.subplots(nrows=len(params), ncols=1, figsize=(6, 8), sharex=True, layout="constrained")
    axes[0].set_title("Credibility (Possibility)")

    line = None
    for ax, p_name in zip(axes, params):
        y_data = opt[p_name]
        marginal_values = np.interp(y_data, grids[p_name], profiles[p_name])

        points = np.array([T_values, y_data]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        lc = LineCollection(segments, cmap=cmap_byr, norm=plt.Normalize(0, 1))
        lc.set_array((marginal_values[:-1] + marginal_values[1:]) / 2)
        lc.set_linewidth(2)
        line = ax.add_collection(lc)
        ax.autoscale()

        ax.axvline(x=t_c, color="red", linestyle="--", alpha=0.7)
        ax.set_ylabel(PARAM_LABELS[p_name])
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Year")
    fig.suptitle(exp_name)
    if line is not None:
        fig.colorbar(line, ax=axes, orientation="vertical").set_label("Marginal Possibility")

    plt.savefig(path)
    plt.close()


def plot_histograms(exp_name, T, poss, nec, box_size, path, t_c=None):
    """Bars of width `box_size` (years): increase of the cumulative curve P(T_tip < t)
    (resp. N(T_tip < t)) over each bin, by linear interpolation of the saved curve."""
    edges = np.append(np.arange(T[0], T[-1], box_size), T[-1])
    widths = np.diff(edges)
    d_poss = np.diff(np.interp(edges, T, poss))
    d_nec = np.diff(np.interp(edges, T, nec))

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
    plt.savefig(path)
    plt.close()


# =============================================================================
# Simulations
# =============================================================================

def plot_tipping_time_density(exp_name, res, path):
    """Simulated paths, stable / unstable states and tipping-time densities
    (empirical, Eyring-Kramers, Fokker-Planck). `res` comes from
    run_experiments.tipping_time_densities."""
    t_grid, M, drawn, t_c = res["t_grid"], res["M"], res["drawn"], res["t_c"]

    fig, ax = plt.subplots(figsize=(11, 5))
    for k, X in enumerate(drawn):
        ax.plot(t0 + np.arange(len(X)) * delta_t, X, color="grey", lw=0.5, alpha=0.3,
                label=f"Simulated paths ({len(drawn)} of {M})" if k == 0 else None)
    ax.plot(t_grid, res["stable"], color="blue", lw=1.5, label=r"Stable state $m+\sqrt{|\lambda|/A}$")
    ax.plot(t_grid, res["unstable"], color="blue", lw=1.5, ls=":", label=r"Unstable state $m-\sqrt{|\lambda|/A}$")
    ax.axvline(t_c, color="red", ls=":", lw=1.5, label=f"$t_c$ (~ {t_c:.1f})")
    ax.set_ylim(-4, 1.5)
    ax.set_xlim(t0, t_grid[-1])
    ax.set_xlabel("Year")
    ax.set_ylabel("$X_t$ State")
    ax.grid(True, ls=":", alpha=0.4)

    ax2 = ax.twinx()
    if res["emp"] is not None:
        ax2.plot(t_grid, res["emp"], color="black", ls=":", lw=1.8, label=f"Empirical density (M = {M})")
    ax2.plot(t_grid, res["ek"], color="black", ls="--", lw=1.5, label="EK density")
    ax2.plot(res["fp_t"], res["fp_f"], color="black", ls="-", lw=1.5, label="FP density")
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("Tipping-time density")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.set_title(f"{exp_name}: {M} simulations at the MLE and tipping-time densities")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
