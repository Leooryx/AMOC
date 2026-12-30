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
end_year = 3000      #TODO: modify for possibility-necessity graph!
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
    "alpha":  (1.5, 4.0),
    "mu":     (0.1, 0.4),
    "sigma2": (0.2, 0.4),
    "tau":    (100, 1500),   #tau cannot be lower than 100 otherwise tip could occur before end of observations!
    "a":      (0.01, 2.0),     
}

grid_points = 50
intervals = {p: np.linspace(*bounds[p], grid_points) for p in params}

# starting points of the MLE (MLE of earlier runs, for faster computations)
INIT_PARAMS = { True: 
    {"Baseline":      [3.0454761739373595, 0.2335009682985372, 0.2797887859563628, 128.2461442288979, 0.9999999989915622],  # Baseline pen
    "Widened":       [2.8477, 0.2432, 0.2786, 177.7242, 0.6005],    # Widened pen
    "FP_transition": [2.509293988487569, 0.24628604442137256, 0.24206991534138944, 163.42645161400844, 0.5786670703952472],
    },
    False: 
    {"Baseline": [2.828055268992978, 0.23607121615519877, 0.27853762037780394, 168.88100117738594, 0.6444488075370922],
    "valid_chi": [3.0826309832593957, 0.23915169173136178, 0.28286646260188286, 131.34970091923725, 0.9541999990377488],
    "valid_MC": [3.1231358163727623, 0.23478522362417917, 0.2804882579212537, 128.95149802215684, 1.0054999989860158]
    }
}


# =============================================================================
# Likelihoods
# =============================================================================

penalty = False       # penalty on small A in the Strang pseudo-likelihood

# max log-likelihood of joint` used by the chi2 validification
MAX_LOGLIK_JOINT = {True: 2682.973216054773, False: 2682.9966963458833}

gamma = 50000        # scaling of the Bhattacharyya distance in the widened likelihood

N_STAT, N_NONSTAT = 20, 50   # transitions entering the Bhattacharyya distance (before / after t0)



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
LB_OPTIONS = {"ftol": 1e-6, "gtol": 1e-6}
