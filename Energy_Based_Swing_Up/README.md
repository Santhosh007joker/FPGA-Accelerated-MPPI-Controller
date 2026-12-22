# Rail-aware swing-up V3 — development milestone

## Start here

Unzip into a **new folder**; do not replace your team's project files. This
package is self-contained and includes the previously supplied plant,
controllers and integrator, the teammate's latest simulator with the
first-contact termination option, and the agreed Task B protocol. If the
team changes the plant/sensor parameters or simulator, rerun the comparison.

Install dependencies if necessary:
```
py -m pip install numpy scipy matplotlib
```

Run the frozen V2 and V3 on the tuning grid:
```
py benchmark_controllers_v2.py --task B --controllers energy --extra v3=frozen_v3:make_controller --out compare_pilot
```

Run the full development stress sweep:
```
py benchmark_controllers_v2.py --task B --controllers energy --extra v3=frozen_v3:make_controller --suite all --out compare_stress
```

Reproduce the entire V3 parameter search (60 candidates; use 1 worker if
multiprocessing has problems; the tuning ranking does not use CPU timing):
```
py tune_controllers_v3.py --workers 4 --out tuning_reproduction
```

## Files

- `rail_aware_controller.py`: measured-state V3 control law, returning a plain
  float from act(y); reset(x0) resets all histories/filter state.
- `tune_controllers_v3.py`: deterministic 60-candidate search and winner selection.
- `frozen_v3.py`: frozen development winner v3_004; verifies the rail-controller
  source hash before constructing it.
- `benchmark_controllers_v2.py`: shared evaluation harness for controller comparisons.
- `simulator_stop_on_rail.py`: teammate's simulator, with optional first-contact
  termination; quantization, delay, disturbance and plant equations retained.
- `tuning_results_v3/`: every candidate, all 720 tuning episodes, fixed V2
  reference, delay tie-break checks, frozen parameters, and matched trajectories.
- `robustness_v2_v3/`: 186 development stress cases per controller, settings,
  scenario manifest, and aggregate metrics.
- `figures/`: plots made directly from the CSV results.
- `plot_v3_results.py`: rebuilds the two figures from those CSVs.

## How V3 works

The original energy shaping and LQR catch remain. A signed braking-speed
envelope models the available stopping distance to either rail.

For each boundary, the controller computes clearance d to a buffered
rail position. It limits the outward speed so that

    v * guard_delay + v^2 / (2 * brake_accel) <= d.

For d >= 0 this gives

    v_max = sqrt((brake_accel * guard_delay)^2 + 2 * brake_accel * d)
            - brake_accel * guard_delay.

It converts the resulting left/right speed bounds into acceleration bounds
and clamps the acceleration request in both energy and LQR modes. A nonlinear
force conversion and motor saturation then produce the command. The angular
velocity uses a low-pass filter because the sensor estimates it by finite
differences of quantized angle. The catch thresholds can also be tuned.

This is a heuristic rail guard, not a formal safety guarantee; measurement
errors, long delays, limited braking force, and pendulum coupling can still
cause rail contact. V3 changes the guard, velocity filtering and catch
thresholds together, so the observed improvement is not a guard-only
ablation.

## Training results (not an independent test)

6 hanging starts per regime, 10 s, final 2 s below angle and position
tolerances, contact = failure. Nominal rail ±0.4 m, motor limit 10 N, delay
5 ms; corner ±0.3 m, 6 N, delay 15 ms, +4 N push for 50 ms at t=2 s.

| Metric | Fixed V2 | Selected V3 |
|---|---:|---:|
| Nominal success | 0/6 | 4/6 |
| Corner success | 0/6 | 4/6 |
| Minimum regime success | 0% | 66.7% |
| Contacts across 12 trials | 12 | 0 |
| Successful mean angle-only swing-up time | unavailable | 3.411 s |
| Successful mean full position/angle settling | unavailable | 3.731 s |
| Mean episode motor RMS | 3.330 N | 2.675 N |
| Mean motor at-limit fraction | 1.809% | 1.196% |
| All-start contiguous delay margin | none | none |

Force averages cover the available trajectory; early V2 contact truncates
its runs, so these are not duration-matched energy-consumption comparisons.
CPU timings in multiprocessing tuning logs are not hardware benchmarks.
Use a dedicated same-machine sequential timing experiment for latency claims.

The selected v3_004 retained the V2 Q, R, energy and centering gains. Catch
angle changed from 0.39738 to 0.28 rad, catch speed from 3.627307 to 2.7 rad/s.
Guard parameters: brake acceleration 5 m/s², buffer 0.035 m, assumed guard
delay 0.025 s (fixed independently of the actual simulator delay), response
0.055 s, angular velocity filter alpha 0.65, catch rail fraction 0.86.

The search evaluated 24 broad candidates and 24 + 12 local refinements.
All 60 distinct sets ran all 12 starts; no additional candidate trials
were used. Final selection maximized min(nominal success, corner success);
only the highest-primary candidates required the delay tie-break, and there
was one. The proposed 45 ms delay requirement was NOT achieved: both
controllers already fail at least one nominal start at zero delay.
At 10 ms V3 happens to pass all six starts; that alone is not a continuous
delay margin. Smaller rails can prevent successful pumping even without
contact. At ±0.25 m V3 scores 0/6 without collisions. At nominal rail and
6 N without corner disturbance/delay, V2 actually succeeds 6/6 vs V3 4/6.
Therefore V3 is an improvement on the specified training objective, not
uniformly better under every condition.

