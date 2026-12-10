import numpy as np
from constants import *
from scipy.optimize import minimize
from scipy.integrate import cumulative_trapezoid
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from scipy.interpolate import interp1d
from scipy.optimize import minimize 
from matplotlib.lines import Line2D


"""def plot_profiles(profiles, estimates, pic_name, grids=None):
    
    if grids is None:
        grids = intervals

    keys = list(intervals.keys())
    n_params = len(keys)

    labels = ['alpha', 'mu', 'sigma2', 'tau', 'a']
    default_colors = ['#204878', '#3870b0', '#6098d8', '#cc4c02', '#ec7014', '#8c510a']
    colors = default_colors[:n_params]

    fig, axes = plt.subplots(1, n_params, figsize=(3.6 * n_params, 4), sharey=True)


    for idx, key in enumerate(keys):
        ax = axes[idx]
        param_label = labels[idx]
        x_vals = grids[key]

        ax.plot(x_vals, profiles[key], color=colors[idx], linewidth=2.5, label=r'$\pi(\theta|X)$')

    
        if key in estimates:
            x = estimates[key]
            ax.axvline(x, color='black', linestyle=':', label='MLE Global')
            ax.text(x, 0.4, f"{estimates[key]:.3g}",rotation=90,ha='left',va='top',fontsize=9,color='black')

        ax.set_title(param_label, fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=':', alpha=0.5)


        if idx == 0:
            ax.set_ylabel('Possibility ', fontsize=12)
            ax.legend(loc='upper right')

    plt.suptitle("Marginalized possibilities", fontsize=10, fontweight='bold')
    plt.tight_layout()
    #plt.show()
    plt.savefig(f"{pic_name}")
"""

def plot_credibility_intervals(all_intervals, all_best_params):

    colors = {
        "OU_negloglik": "#204878",
        "pseudo_negloglik": "#3870b0",
        "joint": "#cc4c02",
        "product": "#ec7014",
    }

    params = list(next(iter(all_intervals.values())).keys())
    functions = list(all_intervals.keys())

    fig, axes = plt.subplots(
        len(params),
        1,
        figsize=(7, 1.3*len(params)),
        constrained_layout=True
    )

    if len(params) == 1:
        axes = [axes]

    for ax, param in zip(axes, params):

        y = np.arange(len(functions))[::-1]

        for i, func in enumerate(functions):

            lb, ub = all_intervals[func][param]
            mle = all_best_params[func][param]

            ax.hlines(
                y=y[i],
                xmin=lb,
                xmax=ub,
                color=colors.get(func, "steelblue"),
                linewidth=4
            )

            ax.scatter(
                mle,
                y[i],
                color="black",
                s=35,
                zorder=3
            )

        ax.set_yticks(y)
        ax.set_yticklabels(functions)

        ax.set_title(param, fontsize=12, fontweight="bold")

        ax.grid(axis="x", linestyle=":", alpha=0.4)
    plt.savefig("images/credibility_intervals.png")



# -----------------------------------------------------------------------------
# Worker for the 2D joint marginal possibilities (must stay at module level so
# that it can be sent to the worker processes).
# -----------------------------------------------------------------------------

def _joint_profile_row_worker(args):
    """One row of the joint marginal possibility of the pair (ia, ib):
    parameter `ia` is fixed at `val_a`, parameter `ib` runs over `vals_b`
    and the 3 other parameters are maximised (Nelder-Mead, as in the 1D profiles).

    The row is swept outward from j0 (the point nearest the MLE of `ib`), each
    point starting from the optimum of its neighbour. On each side the sweep stops
    once the value is below `stop_below` AND decreasing (we are past the ridge):
    the points farther out keep the value 0."""
    from scipy.optimize import minimize

    (likelihood, max_loglik_global, ia, val_a, ib, vals_b, j0, todo,
     free_idx, free_bounds, x_init, n_par, stop_below, row) = args

    def solve(val_b, x0):
        def obj(free):
            theta = np.empty(n_par)
            theta[free_idx] = free
            theta[ia] = val_a
            theta[ib] = val_b
            return likelihood(list(theta))

        res = minimize(obj, x0, method="Nelder-Mead", bounds=free_bounds,
                       options=dict(xatol=1e-3, fatol=1e-3))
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
    return row, out


def plot_profiles(profiles, estimates, pic_name, grids=None,
                  matrix=False, likelihood=None, max_loglik_global=None, bounds_dict=None,
                  levels=(0.2, 0.5, 0.9), n_grid_2d=25, n_workers=None, cache_path=None,
                  enriched_intervals=None):
    """Marginal possibility plots.

    matrix=False : original figure, one row with the 5 1D marginal possibilities.
    matrix=True  : 5x5 matrix. Diagonal = 1D marginal possibility of the parameter
                   (already computed, optimisation over the 4 others). Off-diagonal
                   (row i, col j) = level curves `levels` of the joint marginal
                   possibility of (theta_j on x, theta_i on y), maximised over the
                   3 other parameters.

    Extra arguments, only used when matrix=True:
        likelihood         negative log-likelihood, same as in the experiment
        max_loglik_global  so that possibility = exp(-likelihood - max_loglik_global)
        bounds_dict        {param: (low, high)} for Nelder-Mead (the `bounds` dict)
        levels             possibility levels of the contour lines
        enriched_intervals {param: points} x-values of the 2D grids (e.g. dense around
                           the MLE, sparse in the tails). The 1D diagonal curves keep
                           using `grids`.
        n_grid_2d          only if enriched_intervals is None: number of evenly spaced
                           points per parameter over the whole predefined interval
        n_workers          number of worker processes (default: os.cpu_count())
        cache_path         .npz checkpoint of the 2D grids (default: <pic_name>_2d.npz).
                           Every finished pair is saved, so an interrupted run resumes
                           and replotting does not recompute.
    """
    if grids is None:
        grids = intervals

    keys = list(intervals.keys())
    n_params = len(keys)

    labels = ['alpha', 'mu', 'sigma2', 'tau', 'a']
    default_colors = ['#204878', '#3870b0', '#6098d8', '#cc4c02', '#ec7014', '#8c510a']
    colors = default_colors[:n_params]

    # A valid 1D marginal possibility reaches ~1 at the MLE (the MLE is a grid point).
    # If one does not, the profiles were not computed / loaded correctly: the 2D part,
    # which relies on them, would be empty, so fall back to the 1-row figure.
    if matrix:
        bad = [k for k in keys if np.nanmax(np.asarray(profiles[k], float)) < 0.5]
        if bad:
            print(f"WARNING plot_profiles: the 1D marginal(s) of {bad} never exceed 0.5 "
                  f"(max should be ~1 at the MLE). Check the marginal profiles file. "
                  f"Matrix skipped, 1-row figure drawn instead.")
            matrix = False

    # =========================================================================
    # Original figure: 1 row of 1D marginals
    # =========================================================================
    if not matrix:
        fig, axes = plt.subplots(1, n_params, figsize=(3.6 * n_params, 4), sharey=True)

        for idx, key in enumerate(keys):
            ax = axes[idx]
            param_label = labels[idx]
            x_vals = grids[key]

            ax.plot(x_vals, profiles[key], color=colors[idx], linewidth=2.5, label=r'$\pi(\theta|X)$')

            if key in estimates:
                x = estimates[key]
                ax.axvline(x, color='black', linestyle=':', label='MLE Global')
                ax.text(x, 0.4, f"{estimates[key]:.3g}", rotation=90, ha='left', va='top', fontsize=9, color='black')

            ax.set_title(param_label, fontsize=14, fontweight='bold')
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, linestyle=':', alpha=0.5)

            if idx == 0:
                ax.set_ylabel('Possibility ', fontsize=12)
                ax.legend(loc='upper right')

        plt.suptitle("Marginalized possibilities", fontsize=10, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{pic_name}")
        plt.close(fig)
        return

    # =========================================================================
    # Matrix figure
    # =========================================================================
    if likelihood is None or max_loglik_global is None or bounds_dict is None:
        raise ValueError("matrix=True needs likelihood, max_loglik_global and bounds_dict")

    levels = sorted(levels)
    low = levels[0]
    # The joint marginal is <= each 1D marginal, so any grid point where a 1D
    # marginal is clearly below the lowest level is below it too: not computed.
    prune = 0.5 * low
    marg1d = {k: (lambda v, k=k: np.interp(v, grids[k], profiles[k])) for k in keys}

    # 2D axis of each parameter: the enriched intervals (dense around the MLE) if
    # given, else n_grid_2d evenly spaced points over the whole predefined interval.
    if enriched_intervals is not None:
        axis2d = {k: np.sort(np.asarray(enriched_intervals[k], float)) for k in keys}
    else:
        axis2d = {k: np.linspace(np.min(grids[k]), np.max(grids[k]), n_grid_2d) for k in keys}

    # Displayed range of each parameter (display only, the 2D grids are not changed):
    # the zone where its 1D marginal >= zoom_thr, plus one grid step on each side.
    zoom_thr = prune  # = 0.05; lower it (e.g. 0.01) for a wider zoom
    zoom = {}
    for k in keys:
        g, prof = np.asarray(grids[k], float), np.asarray(profiles[k], float)
        inside = np.flatnonzero(prof >= zoom_thr)
        lo, hi = (0, len(g) - 1) if inside.size == 0 else (max(inside[0] - 1, 0), min(inside[-1] + 1, len(g) - 1))
        zoom[k] = (g[lo], g[hi])

    pairs = [(a, b) for a in range(n_params) for b in range(a + 1, n_params)]
    pname = lambda a, b: f"{keys[a]}__{keys[b]}"

    # ---- checkpoint -----------------------------------------------------------
    if cache_path is None:
        cache_path = os.path.splitext(str(pic_name))[0] + "_2d.npz"

    Z2d = {}
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as d:
                same_mle = ("max_loglik_global" in d.files
                            and np.isclose(float(d["max_loglik_global"]), max_loglik_global)
                            # the 2D grids and the pruning come from the 1D profiles:
                            # if those changed, everything is recomputed
                            and all(f"profile__{k}" in d.files
                                    and d[f"profile__{k}"].shape == np.shape(profiles[k])
                                    and np.allclose(d[f"profile__{k}"], profiles[k])
                                    for k in keys))
                for a, b in pairs:
                    n = pname(a, b)
                    if (same_mle and f"{n}__Z" in d.files
                            and d[f"{n}__xa"].shape == axis2d[keys[a]].shape
                            and d[f"{n}__xb"].shape == axis2d[keys[b]].shape
                            and np.allclose(d[f"{n}__xa"], axis2d[keys[a]])
                            and np.allclose(d[f"{n}__xb"], axis2d[keys[b]])):
                        Z2d[(a, b)] = np.array(d[f"{n}__Z"])
        except Exception as e:
            print(f"Could not read {cache_path} ({e}): 2D marginals recomputed.")
            Z2d = {}

    def _save_cache():
        d = {"max_loglik_global": np.array(max_loglik_global)}
        for k in keys:
            d[f"profile__{k}"] = np.asarray(profiles[k], float)
        for (a, b), Z in Z2d.items():
            n = pname(a, b)
            d[f"{n}__xa"], d[f"{n}__xb"], d[f"{n}__Z"] = axis2d[keys[a]], axis2d[keys[b]], Z
        tmp = cache_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **d)
        os.replace(tmp, cache_path)

    # ---- computation of the missing pairs ------------------------------------
    todo_pairs = [pq for pq in pairs if pq not in Z2d]
    if not todo_pairs:
        print(f"2D marginals loaded from {cache_path}")
    else:
        tasks, remaining, partial = [], {}, {}
        for a, b in todo_pairs:
            ka, kb = keys[a], keys[b]
            xa, xb = axis2d[ka], axis2d[kb]
            free = [i for i in range(n_params) if i not in (a, b)]
            free_bounds = [tuple(bounds_dict[keys[i]]) for i in free]
            x_init = [estimates[keys[i]] for i in free]
            todo_b = marg1d[kb](xb) >= prune
            j0 = int(np.argmin(np.abs(xb - estimates[kb])))
            partial[(a, b)] = np.zeros((len(xa), len(xb)))
            rows = [i for i in range(len(xa)) if marg1d[ka](xa[i]) >= prune]
            remaining[(a, b)] = len(rows)
            for i in rows:
                tasks.append(((a, b), (likelihood, max_loglik_global, a, float(xa[i]), b, xb, j0, todo_b,
                                       free, free_bounds, x_init, n_params, prune, i)))
            if not rows:
                Z2d[(a, b)] = partial.pop((a, b))

        if n_workers is None:
            n_workers = os.cpu_count() or 1
        print(f"Computing 2D marginals: {len(todo_pairs)} pairs, {len(tasks)} rows of "
              f"up to {max(len(v) for v in axis2d.values())} points on {n_workers} worker processes (checkpoint: {cache_path})")

        try:
            from tqdm import tqdm
            pbar = tqdm(total=len(tasks), desc="2D marginals")
        except ImportError:
            pbar = None

        def _collect(pair, row, out):
            partial[pair][row] = out
            remaining[pair] -= 1
            if remaining[pair] == 0:
                Z2d[pair] = partial.pop(pair)
                _save_cache()
            if pbar is not None:
                pbar.update(1)

        if n_workers == 1:
            for pair, args in tasks:
                _collect(pair, *_joint_profile_row_worker(args))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                futs = {ex.submit(_joint_profile_row_worker, args): pair for pair, args in tasks}
                for fut in as_completed(futs):
                    _collect(futs[fut], *fut.result())
        if pbar is not None:
            pbar.close()
        _save_cache()

    # ---- figure ---------------------------------------------------------------
    level_colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(levels)))[::-1]

    fig, axes = plt.subplots(n_params, n_params, figsize=(2.6 * n_params, 2.6 * n_params),
                             sharex="col", squeeze=False)

    for r in range(n_params):
        for c in range(n_params):
            ax = axes[r, c]
            kr, kc = keys[r], keys[c]

            if r == c:
                # 1D marginal (optimisation over the 4 other parameters)
                ax.plot(grids[kc], profiles[kc], color=colors[c], linewidth=2)
                for lev, col in zip(levels, level_colors):
                    ax.axhline(lev, color=col, linestyle='--', linewidth=0.8)
                if kc in estimates:
                    ax.axvline(estimates[kc], color='black', linestyle=':')
                ax.set_ylim(-0.05, 1.05)
                ax.yaxis.tick_right()
                ax.tick_params(axis='y', labelsize=7)
                ax.set_title(labels[c], fontsize=12, fontweight='bold')
            else:
                # Joint marginal of (theta_c on x, theta_r on y), optimisation over the 3 others
                Z = Z2d[(r, c)] if r < c else Z2d[(c, r)].T   # rows = y = theta_r
                X, Y = np.meshgrid(axis2d[kc], axis2d[kr])
                if np.nanmax(Z) >= low:
                    ax.contour(X, Y, Z, levels=levels, colors=level_colors, linewidths=1.5)
                if kr in estimates and kc in estimates:
                    ax.plot(estimates[kc], estimates[kr], marker='*', color='black', markersize=8)
                ax.set_ylim(*zoom[kr])
                if c == 0:
                    ax.set_ylabel(labels[r], fontsize=12)
                else:
                    ax.tick_params(labelleft=False)

            ax.set_xlim(*zoom[kc])
            ax.grid(True, linestyle=':', alpha=0.5)
            ax.tick_params(axis='both', labelsize=7)
            if r == n_params - 1:
                ax.set_xlabel(labels[c], fontsize=12)
                ax.tick_params(axis='x', labelrotation=45)

    handles = [Line2D([], [], color=col, linewidth=1.5, label=fr"$\pi = {lev:g}$")
               for lev, col in zip(levels, level_colors)]
    handles.append(Line2D([], [], color='black', marker='*', linestyle=':', label='MLE Global'))
    fig.legend(handles=handles, loc='upper right', fontsize=10, frameon=True)

    fig.suptitle("Marginalized possibilities (diagonal: 1D, off-diagonal: joint level curves)",
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    fig.savefig(f"{pic_name}")
    plt.close(fig)



"""
time_for_tau_noise = short_time[short_time < t_c]
plt.figure(figsize=(10, 6))
plt.plot(time_for_tau_noise, tau_noise_values[:len(time_for_tau_noise)], 'b-', label='$\\tau_{noise}$', linewidth=2)
plt.title('Evolution of $ \\tau_{n}$ over time conditionally on the estimated $t_c$', fontsize=14)
plt.axvline(t_c, color="red", linestyle=":", label="t_c")
plt.axvline(assumpt_break_down, color="green", linestyle=":", label=f"potential break down of EF approx = {np.round(assumpt_break_down)}")
plt.xlabel('Time from 1924', fontsize=12)
plt.ylabel('$\\tau_{n}$', fontsize=12)
plt.yscale('log') # bc tau_noise is HUGE at lambda0 unsurprinsingly
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend(fontsize=12)
plt.savefig("images/mean_tau_noise_evolution.png")
plt.close()


plt.figure(figsize=(8,5))
sns.histplot(n_tipping, bins=80, kde=True, stat="density", label="Monte Carlo estimation", alpha=0.5) 
plt.axvline(t_c, color="red", linewidth=2, label=f"Estimated deterministic bifurcation t_c (about {nsim - len(n_tipping)} samples)", linestyle=":")
plt.axvline(assumpt_break_down, color="green", lw=2, linestyle=":", label=f"potential break down of EK law = {np.round(assumpt_break_down)}")
plt.plot(short_time, density(short_time), color="red",lw=1,label="Quasi-static Eyring-Kramers")
plt.xlabel("Tipping year")
plt.ylabel("Density")
plt.title(f"Conditional empirical (Monte Carlo) VS theoretical (EK law) densities of n-tippings ({nsim} simulations)")
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("images/MC_tip.png")
plt.close()



plt.figure(figsize=(10, 3))

# Small vertical jitter for visualization only
y = np.random.uniform(0, 0.02, size=len(Ttip))
plt.scatter(Ttip, y,s=10,alpha=0.6,color="steelblue")
plt.axvline(t_c, color="red", linestyle=":", linewidth=1,label=r"$t_c$")
plt.xlim(2050, 2062)
plt.ylim(-0.05, 0.05)
plt.yticks([])
plt.xlabel("Tipping year")
plt.title("Individual tipping times near the bifurcation")
plt.grid(axis="x", alpha=0.4)
plt.legend()
plt.tight_layout()
#plt.show()
plt.close()





t = t_c
info = proba_tipping_threshold(t, best_params, work_density=True)

cdf = info["cdf"]
density = info["density"]
proba = cdf(t)
print(proba)



plt.figure(figsize=(8,5))
plt.axvline(t_c, color="red", linewidth=2, label="Deterministic bifurcation", linestyle=":")
plt.axvline(assumpt_break_down, color="green", lw=2, linestyle=":", label=f"potential break down of EK law = {np.round(assumpt_break_down)}")
plt.plot(short_time, cdf(short_time), color="blue",lw=2,label="Quasi-static Eyring-Kramers cdf")
#plt.plot(short_time, density(short_time), color='red', lw=2, label="Density")
plt.xlabel("Tipping year")
plt.ylabel("CDF")
plt.title("Conditional quasi-static EK approx")
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("images/cdf_EK.png")
plt.show()
plt.close()


plt.figure(figsize=(8,5))
plt.plot(short_time, potential_barrier / sigma2)
plt.xlabel("Time")
plt.ylabel("potential barrier / sigma2 for EK approx")
plt.axvline(assumpt_break_down, color="green", lw=2, linestyle=":", label=f"potential break down of EK law = {np.round(assumpt_break_down)}")
plt.axvline(t_c, color="red", linewidth=2, label="Deterministic bifurcation", linestyle=":")
plt.grid(True)
plt.title("Evolution of the ratio potential barrier / sigma2 for EK approx")
plt.savefig("images/evo_pot_bar.png")
plt.close()
"""