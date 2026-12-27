# MPPI — Task A: Balance and Recovery

**Status: implementation improved, NOT tuned.** There is no frozen controller and
no `best_parameters.json` in this folder, because no candidate has yet met the
protocol's success box. LQR and the energy swing-up controller are tuned and
frozen; this one is not. Do not quote MPPI numbers as tuning results.

Run commands from the repository root (the controller imports the shared
`simulator/` package).

```
py -m pip install -r mppi/requirements.txt
py mppi/tune_mppi.py --budget 60        # resumable; appends every candidate
py run_tests.py                         # MPPI alongside linear MPC
```

## Implementation

MPPI samples `samples` force sequences around the current plan, rolls each one
through the simulator's own cart-pole dynamics with RK4, and updates the plan
with a softmax-weighted average of the sampled noise.

Two things changed from the first version.

**Rollout grid.** The plan is a sequence of `horizon` force knots spaced
`plan_dt` apart rather than one knot per 5 ms control tick, and the dynamics are
inlined rather than called through `cartpole.plant` once per RK4 stage. A
tick-by-tick rollout over 0.75 s cost 52 ms per `act()`; `plan_dt = 0.02` with
`horizon = 40` gives 0.80 s of lookahead for 7.4 ms. Setting `plan_dt = dt`
recovers the original tick-by-tick rollout.

**Softmax scaling.** Raw costs here span about `5e5`, because a rollout that
touches the rail collects `1e5` for every remaining step while the informative
part of the cost is of order 10. Exponentiating that directly gave an effective
sample size of **1.0 of 128** — the plan was set by a single random rollout on
every tick, and the commanded force chattered with a standard deviation of
5.8 N against a 10 N actuator. The pole survived because the chatter averaged
out; the cart drifted because nothing was regulating position. The softmax is
now taken over a cost normalised by the spread of the better half of the
rollouts, which keeps the weighting informative and scale-free. `act()` records
the realised effective sample size in `self.ess`.

## Measured state

Shared case list, `MPPI(PARAMS)` defaults, 5 s runs, judged over the last 1 s:

| Case | Rail contact | end abs theta | end abs x | force std | ESS |
|---|---|---:|---:|---:|---:|
| small_tilt | no | 0.0320 | 0.2037 | 2.18 | 97.8 |
| medium_tilt | no | 0.0805 | 0.2218 | 2.43 | 94.6 |
| off_centre | no | 0.0610 | 0.0739 | 2.36 | 94.1 |
| delay_20ms | no | 0.0543 | 0.2029 | 2.51 | 98.6 |

Before these changes every one of these cases ended in rail contact at
1.9–3.3 s, with end abs theta between 0.42 and 3.14 rad. The controller now
keeps the pole up and stays off the rail, but it does not meet the protocol's
box (abs theta < 0.02 rad and abs x < 0.05 m over the last second), so its
success rate under `tune_mppi.py` is still 0.

## Why it is not tuned yet

The remaining gap is not a parameter choice. Started *exactly* at the target
(x = 0, theta = 0, at rest), the controller cannot stay there: steady-state
abs theta settles at 0.030–0.110 rad depending on the exploration noise, rising
monotonically with it. Exploration noise is injected into the applied control,
so it puts a floor under steady-state error, and reducing it far enough to clear
the 0.02 rad box leaves too little exploration to recover from the
theta0 = +-0.2 rad starts.

Tried and rejected, all still 0 successes:

- `noise_sigma` from 0.2 to 2.5, `temperature` from 0.1 to 300
- moving-average smoothing of the plan (cuts force std to 0.66 N but the pole falls)
- fine rollout grid (`plan_dt = dt`, `horizon = 150`) instead of the decimated one
- an LQR terminal cost-to-go from the discrete Riccati solution, to cure horizon myopia
- state-dependent annealing of `noise_sigma` (self-defeating: the noise sustains
  the error that keeps the noise high)

Closing the gap needs a design change rather than a sweep. The most promising
options are a control-affine terminal controller that MPPI hands off to near the
target, or sampling in a smoothed/coloured-noise basis so the applied force is
not a per-tick random walk.

## Tuning driver

`tune_mppi.py` implements the shared protocol: nominal and hard-corner regimes,
the 8 tuning starts, the corner feasibility filter, 5 s runs judged over the last
1 s, a 60-candidate budget, and the documented tie-breaker chain (delay margin
>= 9 steps, then nominal saturation <= 5%, then mean settling). It is resumable
and logs every candidate.

The feasibility filter is computed from a numerical Jacobian of the simulator's
own `plant`, so this folder no longer depends on `osqp` through `linear_mpc`. It
independently reproduces the screening the other controllers report: 8 nominal
starts and 6 of 8 corner starts.
