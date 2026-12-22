import numpy as np
import json
import sys

from pathlib import Path
from cartpole import DEFAULT_PARAMS
from simulator import simulate, Disturbance, SIM_VERSION


class ReferenceController:

    def reset(self, x0):
        pass

    def act(self, y):
        return float(
            4*y[2] - 1.5*y[1] - 0.25*y[0]
        )


params = DEFAULT_PARAMS.copy()

params["enc_x_noise"] = 1e-5
params["enc_th_noise"] = 2e-4


disturbance = Disturbance(
    t_push=0.04,
    magnitude=0.5,
    width=0.03,
    random_sign=True,
    t_jitter=0.005
)


time, states, forces, info = simulate(
    x0=[0, 0, 0.25, 0],
    controller=ReferenceController(),
    params=params,
    duration=0.15,
    dt=0.005,
    delay_steps=2,
    disturbance=disturbance,
    seed=42
)


if info["failed_rail"]:
    raise RuntimeError("Unexpected rail failure")


path = Path(__file__).with_name(
    "golden_trajectory.npz"
)


result = {
    "time": time,
    "states": states,
    "forces": forces,
    "raw_cmds": info["raw_cmds"],
    "sat_fraction": info["sat_fraction"],
    "settings": json.dumps(
        info["settings"],
        sort_keys=True
    ),
    "sim_version": SIM_VERSION
}


if "--record" in sys.argv:

    if path.exists():
        raise FileExistsError(
            "Golden trajectory already exists"
        )

    np.savez(path, **result)

    print("Golden trajectory recorded.")

else:

    with np.load(path, allow_pickle=False) as golden:

        for key in [
            "time",
            "states",
            "forces",
            "raw_cmds",
            "sat_fraction"
        ]:

            np.testing.assert_allclose(
                result[key],
                golden[key],
                rtol=1e-10,
                atol=1e-12
            )

        for key in ["settings", "sim_version"]:

            np.testing.assert_array_equal(
                result[key],
                golden[key]
            )

    print("Golden trajectory test PASSED.")
