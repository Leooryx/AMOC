# AMOC tipping: possibilistic inference

Estimation of a saddle-node tipping model of the AMOC,

    dX_t = -[a (X_t - m)^2 + lambda(t)] dt + sigma dW_t,   lambda(t) = lambda0 (1 - 1{t >= t0} (t - t0) / tau),

and possibility / necessity of a collapse before time T. The theory is in `paper/`.

## Layout

    constants.py          variables shared by every experiment: data, time grids, bounds, resolutions
    utils.py              reparametrization of theta, Eyring-Kramers law, simulators, MLE, profiles
    fp_solver.py          Fokker-Planck solvers: tipping (survival, P(T_tip < T)) and transition densities
    likelihoods.py        Baseline (joint), Widened (widened), FP_transition (joint_true),
                          validified (approx_chi2) + LIKELIHOODS registry
    plot_functions.py     every figure
    run_experiments.py    parallel pipeline: MLE, marginal profiles, possibility / necessity, analysis
    gamma_calibration.py  calibration of the gamma of the widened likelihood by simulation
    data/                 AMOC.txt (observed series), SimulatedTraces.csv
    results/<exp>/        outputs of each experiment (results/outputs/: comparisons)
    paper/                .tex sources, compiled pdf and figures
    notebooks/            exploration notebooks
    old/                  archived scripts, not maintained

## Usage

    pip install -r requirements.txt
    python run_experiments.py                    # experiments listed in EXPERIMENTS
    python run_experiments.py Baseline Widened   # given experiments
    python run_experiments.py --analyse          # histograms, credibility intervals, simulations, comparisons
    python gamma_calibration.py

Every stage is checkpointed in `results/<exp>/`: an interrupted run resumes where it stopped.
