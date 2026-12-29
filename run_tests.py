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
