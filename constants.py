"""Variables shared by every experiment: data, time grids, parameter space and resolutions."""

from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# Paths
# =============================================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUTS_DIR = RESULTS_DIR / "outputs"      # figures comparing several experiments


# =============================================================================
# Data and time grids
# =============================================================================

df = pd.read_csv(DATA_DIR / "AMOC.txt", sep=" ")
n = len(df)

delta_t = 1 / 12
start_year = 1870
t0 = 1924.0          # start of the ramp of lambda(t)
end_year = 2300      #TODO: modify for possibility-necessity graph!
border = -14         # absorbing boundary of the simulations and of the tipping FP solver

full_time_seq = start_year + delta_t * np.arange(n)
data_end_year = full_time_seq[-1]
idx_t0 = np.searchsorted(full_time_seq, t0)
start_to_t0 = full_time_seq[: idx_t0 + 1]
future_time_seq = np.arange(data_end_year + delta_t, end_year + delta_t, delta_t)
from_t0 = np.concatenate([full_time_seq[idx_t0:], future_time_seq])
all_time = np.concatenate([full_time_seq, future_time_seq])

df_stat = df[df["time"] < t0].copy()
df_nonstat = df[df["time"] >= t0].copy()

# data from DD23
full_data = df["AMOC2"].values
statio_data = df_stat["AMOC2"].values
nonstatio_data = df_nonstat["AMOC2"].values

# observed path used by the Fokker-Planck likelihoods (one point every 3 months)
X_OBS = full_data[::3]
T_OBS = full_time_seq[::3]


# =============================================================================
# Parameter space  theta = (alpha, mu, sigma2, tau, a)
# =============================================================================

params = ["alpha", "mu", "sigma2", "tau", "a"]

bounds = {
    "alpha":  (1.0, 5.0),
    "mu":     (0.0, 1.0),
    "sigma2": (0.01, 1.0),
    "tau":    (100.0, 1000),   # (100.0, 220.0) previously
    "a":      (0.01, 2.0),     # (0.1, 2.0) previously
}

grid_points = 50
intervals = {p: np.linspace(*bounds[p], grid_points) for p in params}

# starting points of the MLE (MLE of earlier runs, for faster computations)
INIT_PARAMS = {
    "Baseline":      [3.0454761739373595, 0.2335009682985372, 0.2797887859563628, 128.2461442288979, 0.9999999989915622],  # Baseline no pen
    "Widened":       [2.893057666061213, 0.24334405914888377, 0.2786213721440235, 160.76727795303714, 0.689758183155577],    # Widened pen
    "FP_transition": [2.509293988487569, 0.24628604442137256, 0.24206991534138944, 163.42645161400844, 0.5786670703952472],
}


# =============================================================================
# Likelihoods
# =============================================================================

penalty = True       # penalty on small a in the Strang pseudo-likelihood

# max log-likelihood of joint` used by the chi2 validification
MAX_LOGLIK_JOINT = {True: 2682.973216054774, False: 2683.733594608748}

gamma = 30000        # scaling of the Bhattacharyya distance in the widened likelihood

T_SWITCH = 1924.0    # approximate density switches from linearized (q) to Strang (s) 
N_STAT, N_NONSTAT = 20, 50   # transitions entering the Bhattacharyya distance (before / after t0)

m_sim = 500          # Monte Carlo samples for validification


# =============================================================================
# Fokker-Planck solvers
# =============================================================================

# tipping solver (lower precision for experiments)
FP_GRID_N = 100
FP_time_steps = 80
FP_DT = 1 / FP_time_steps
FP_R = 3.0                     # reflecting right boundary
FP_IC_ABOVE_UNSTABLE = False

# transition solver
FP_N, FP_STEPS = 100, 80       # TODO: resolution halved for speed, increase for accuracy


# =============================================================================
# Experiments
# =============================================================================

N_T_POINTS = 50                                    # T grid of possibility / necessity
T_VALUES = np.linspace(2020, end_year, num=N_T_POINTS)
FREEZE_THRESHOLD = 0.99        # possibility / necessity no longer computed once above

PROFILE_THRESHOLD = 0.01       # marginal profiles cut off below this value
NO_CUTOFF_PARAMS = {"a"}       # TEST

N_ENRICHED, Z_MAX = 50, 3.0    # 2D grids of the matrix of marginals
CI_LEVEL = 0.95                # credibility level of the intervals

NM_OPTIONS = {"xatol": 1e-3, "fatol": 1e-3}   # Nelder-Mead tolerances
