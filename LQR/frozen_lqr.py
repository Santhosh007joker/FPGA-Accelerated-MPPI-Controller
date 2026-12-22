"""Frozen Task A LQR development winner; no swing-up/catch changes."""
from pathlib import Path
import hashlib
import numpy as np
import controllers

SELECTED_CANDIDATE = 'lqr_049'
FROZEN_CONFIG = {'Q': [31.9603347, 0.8545407, 100.0, 0.8817808], 'R': 0.1838375}
EXPECTED_CONTROLLER_HASH = 'ec2141df11aee9f31cae8e14b26452192e427e40fd0019829e01a9828b9e779c'

def make_controller(params, dt):
    if hashlib.sha256(Path(controllers.__file__).read_bytes()).hexdigest() != EXPECTED_CONTROLLER_HASH:
        raise RuntimeError("Original controller implementation changed after LQR tuning")
    return controllers.LQRController(params, dt=dt, Q=np.diag(FROZEN_CONFIG["Q"]), R=FROZEN_CONFIG["R"])
