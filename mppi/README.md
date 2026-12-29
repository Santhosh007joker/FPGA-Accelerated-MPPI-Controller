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

Full experiment log with raw output: [`experiments/`](experiments/).

**The failure is cart position, not pole angle.** At 1024 samples, 7 of the 8
nominal starts hold `abs theta < 0.02` over the final second. Every one of them
fails on position, at `abs x = 0.09–0.23` against a 0.05 m limit. The pole
balances; the cart parks in the wrong place.

An earlier version of this file attributed the gap to a steady-state noise floor
at the equilibrium. That was only half right, and the half that mattered was
wrong. The floor is real and scales as predicted — started exactly at the target,
`abs theta` falls 0.035 → 0.014 → 0.010 as samples go 128 → 512 → 2048, entering
the box at 512 — but fixing it does not pass the protocol, because holding the
target and *reaching* it are different problems.

Hypotheses tested since, each over the full screened start set, all still 0
successes on at least one regime:

- more samples (128 → 2048): fixes the hold, best on the real starts is 1 of 8
- `Q_x` from 8 to 80 to 300, with matching `Q_xdot`
- horizon 40 → 75, i.e. 0.8 s → 1.5 s of lookahead
- correlated AR(1) exploration noise at beta = 0.85 / 0.95 / 0.98 — this makes
  the command smooth (saturation falls to 0.00%) and still fails, which rules
  out chatter as the cause
- LQR cost-to-go from the discrete Riccati solution as a terminal cost, at
  `P x1` and `P x10`, with and without coloured noise, at horizon 40 and 75
- `noise_sigma` 0.2–2.5, `temperature` 0.1–300, fine rollout grid
  (`plan_dt = dt`, `horizon = 150`), plan smoothing, annealed `noise_sigma`

Hypotheses 4 and 5 were the two routes this file previously named as most
promising. Both are now tested and rejected.

What has *not* been tried is changing the architecture so that position
regulation is not left to random search — handing off to the already-tuned LQR
inside a neighbourhood of the target and using MPPI only outside it. That is a
published construction (MPPI with an ancillary controller), but the final
regulation would be LQR's, not MPPI's, and it must be reported that way rather
than as a tuned MPPI.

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
