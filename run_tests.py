"""Run every test case on every controller, judge PASS/FAIL and log the trajectories.

  python run_tests.py                  run everything
  python run_tests.py --case push      only cases whose name contains "push"
  python run_tests.py --case push --show    ...and plot + animate them
"""
import argparse, csv, json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
for folder in reversed(("simulator", "LQR", "Energy_Based_Swing_Up", "linear_mpc", "visualizer")):
    sys.path.insert(0, str(ROOT / folder))

import numpy as np

from cartpole import DEFAULT_PARAMS as PARAMS
from simulator import simulate, Disturbance
from linear_mpc import LinearMPC
from mppi.mppi import MPPI
from frozen_lqr import make_controller as build_lqr
from frozen_v3 import make_controller as build_energy

# Add controllers here. A fresh one is built for every case.
CONTROLLERS = {
    "linear_mpc": lambda: LinearMPC(PARAMS),
    "mppi": lambda: MPPI(PARAMS),
    "lqr": lambda: build_lqr(PARAMS, DT),
    "energy_swingup": lambda: build_energy(PARAMS, DT),
}

# Add test cases here. theta: initial tilt (rad), x: initial position (m),
# delay: input delay (steps), push: Disturbance settings, params: TRUE plant changes.
CASES = {
    "small_tilt": dict(theta=0.05),
    "medium_tilt": dict(theta=0.2),
    "large_tilt": dict(theta=0.4),
    "too_large_tilt": dict(theta=0.5),
    "off_centre": dict(x=0.3),
    "delay_20ms": dict(theta=0.1, delay=4),
    "push_5N": dict(push=dict(t_push=1.0, magnitude=5.0)),
    "noisy_sensor": dict(theta=0.1, params=dict(enc_x_noise=1e-4, enc_th_noise=1e-3)),
    "heavier_pole": dict(theta=0.1, params=dict(m=0.3)),
}

DURATION, DT = 5.0, 0.005



def evaluate(time, states, forces, info, controller):
    tail = time >= time[-1] - 1.0                      # judge the last second
    theta = (states[:, 2] + np.pi) % (2 * np.pi) - np.pi
    m = dict(
        max_x=float(np.abs(states[:, 0]).max()),
        end_theta=float(np.abs(theta[tail]).max()),
        end_x=float(np.abs(states[tail, 0]).max()),
        effort=float(np.sum(forces**2) * DT),
        at_limit=float(np.mean(np.abs(forces) >= PARAMS["F_max"] - 1e-3)),
        solver_fails=getattr(controller, "n_fail", 0),
    )
    reasons = []
    if info["contact_time"] is not None:
        reasons.append(f"hit rail at {info['contact_time']:.2f}s")
    if m["end_theta"] > 0.05:
        reasons.append("pole not upright")
    if m["end_x"] > 0.05:
        reasons.append("cart not centred")
    return m, reasons


def run_case(build, cfg, seed):
    controller = build()                                # designed on nominal PARAMS
    true_params = {**PARAMS, **cfg.get("params", {})}
    push = Disturbance(**cfg["push"], seed=seed) if "push" in cfg else None
    x0 = [cfg.get("x", 0.0), 0.0, cfg.get("theta", 0.0), 0.0]
    result = simulate(x0, controller, true_params, DURATION, DT,
                      delay_steps=cfg.get("delay", 0), disturbance=push, seed=seed)
    return controller, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    run_dir = Path("logs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)

    for case, cfg in CASES.items():
        if args.case not in case:
            continue
        results = {}
        for name, build in CONTROLLERS.items():
            controller, (time, states, forces, info) = run_case(build, cfg, args.seed)
            results[name] = (time, states, forces, info)

            metrics, reasons = evaluate(time, states, forces, info, controller)
            verdict = "FAIL" if reasons else "PASS"
            print(f"{verdict}  {name:12s} {case:16s} {', '.join(reasons)}")

            # full trajectory: one row per time step
            with open(run_dir / f"{name}__{case}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x", "x_dot", "theta", "theta_dot", "force", "raw_cmd"])
                for k in range(len(forces)):
                    w.writerow([time[k], *states[k], forces[k], info["raw_cmds"][k]])
                w.writerow([time[-1], *states[-1], "", ""])

            # history across all runs: one line per test
            with open("logs/history.jsonl", "a") as f:
                f.write(json.dumps(dict(run=run_dir.name, controller=name, case=case,
                                        seed=args.seed, config=cfg, verdict=verdict,
                                        reasons=reasons, **metrics)) + "\n")

        if args.show:
            import matplotlib.pyplot as plt
            from visualization import plot_results, animate_cartpole
            print(f"showing: {case}")
            plot_results(results, PARAMS)
            anim = animate_cartpole(results, PARAMS)
            plt.show()

    print(f"trajectories saved in {run_dir}")


if __name__ == "__main__":
    main()
