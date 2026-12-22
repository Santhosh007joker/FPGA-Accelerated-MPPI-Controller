# LQR — Task A: Balance and Recovery

This folder is self-contained. Extract it separately and run commands from this folder.

Install dependencies if needed:
```
py -m pip install -r requirements.txt
```

Compare original and tuned LQR on the protocol tuning starts:
```
py benchmark_controllers_v2.py --task A --controllers lqr --extra tuned_lqr=frozen_lqr:make_controller --out balance_pilot
```

Add `--suite all` and choose a new output folder for the complete development stress sweep.

Reproduce tuning:
```
py tune_lqr.py --workers 4 --out tuning_reproduction
```

The frozen parameters are in `frozen_lqr.py` and `tuning_results_lqr/best_parameters.json`.
The results are development/tuning results, not independent test results. Do not run a final test until the team agrees and freezes its controllers. The shared simulator has the first-rail-contact termination option. No source or existing results were changed during this reorganization.

## Implementation and results


The controller computes standard discrete LQR, using the Jacobian of the
existing RK4 step, DARE, and clipped state feedback. The controller law is
unchanged; only Q and R were tuned. Q_angle=100 removes the redundant
common scaling of Q and R.

The tuning grid had eight nominal starts and six corner starts retained by
the shared linear feasibility screening (the two excluded starts are logged;
this is not proof of nonlinear impossibility).

| Parameter | Original | Tuned (lqr_049) |
|---|---:|---:|
| Q_x | 30 | 31.9603347 |
| Q_v | 2 | 0.8545407 |
| Q_angle | 100 | 100 |
| Q_omega | 3 | 0.8817808 |
| R | 0.1 | 0.1838375 |

| Training metric | Original LQR | Tuned LQR |
|---|---:|---:|
| Nominal success | 8/8 | 8/8 |
| Screened corner success | 6/6 | 6/6 |
| Rail contacts | 0 | 0 |
| Contiguous all-start delay margin | 30 ms | 45 ms |
| Nominal at-limit saturation | 0.300% | 0.125% |
| Mean full position/angle settling | 1.530 s | 1.544 s |

The 60 distinct candidates each ran all 14 core starts (840 episodes).
The primary objective was max min(nominal,corner success). Among ties,
candidates passing the contiguous 45 ms delay threshold were preferred,
then those meeting the 5% nominal saturation threshold, then fastest mean
full position/angle settling (failure penalized as 5 s). The winning LQR
is slightly slower at the main grid but meets the delay robustness target.
In the stress sweep both LQRs pass all 8 starts at ±0.35, ±0.40 and ±0.50 m;
6/8 at ±0.30 and ±0.25 m (unfiltered sweep), and 8/8 for both push directions.
Tuned LQR passes all eight at each delay 0–45 ms, but fails all eight at 50 ms.

Candidate search: 24 broad candidates, followed by 24 and 12 refinements.
Delay gate was verified by testing 45 ms first and, if that passed, checking
every lower 5 ms delay. All candidate core and applicable delay trials
are logged. Exact contiguous margins were computed for original and winner.

