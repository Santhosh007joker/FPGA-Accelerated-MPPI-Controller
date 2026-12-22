"""Frozen development winner for the shared benchmark.
Use: py benchmark_controllers_v2.py --task B --controllers energy --extra v3=frozen_v3:make_controller --out compare_v2_v3
Do not modify after the team freezes its final controllers.
"""
from pathlib import Path
import hashlib
import rail_aware_controller as rail

SELECTED_CANDIDATE = 'v3_004'
FROZEN_CONFIG = {'Q': [53.994962, 1.662142, 100.0, 2.560198],
 'R': 0.087483,
 'acceleration_max': 5.476585,
 'brake_accel': 5.0,
 'catch_angle': 0.28,
 'catch_rail_fraction': 0.86,
 'catch_speed': 2.7,
 'guard_delay': 0.025,
 'guard_response': 0.055,
 'k_energy': 3.5326,
 'k_position': 54.184228,
 'k_velocity': 1.865014,
 'omega_alpha': 0.65,
 'rail_buffer': 0.035}
EXPECTED_RAIL_SOURCE_HASH = '9d24705ceea29f145c1665335b820c03573299fbd3ee974763871354f0b32b62'

def make_controller(params, dt):
    if hashlib.sha256(Path(rail.__file__).read_bytes()).hexdigest() != EXPECTED_RAIL_SOURCE_HASH:
        raise RuntimeError("Rail-aware controller code changed after the V3 candidate was selected")
    return rail.RailAwareSwingUpController(params, dt, **FROZEN_CONFIG)
