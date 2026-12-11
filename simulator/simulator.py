import numpy as np

from cartpole import plant
from integrator import rk4_step
from collections import deque         //for delay

class DelayLine:
    """Returns the value pushed `d` calls ago (zeros until the line fills)."""
    def __init__(self, d, fill=0.0):
        if d < 0:
            raise ValueError("delay_steps must be >= 0")
        self.d = int(d)
        self.buf = deque([fill] * self.d)

    def push(self, u):
        if self.d == 0:
            return u
        self.buf.append(u)
        return self.buf.popleft()


def simulate(x0, controller, params, duration, dt=0.005, delay_steps=0):
    """
    Closed-loop cart-pole simulation.

    Parameters
    ----------
    x0 : ndarray, shape (4,)
        Initial state.

    controller : object
        Must implement reset(x0) and act(y).

    params : dict
        TRUE plant parameters.

    duration : float
        Simulation duration in seconds.

    dt : float
        Integration timestep.

    Returns
    -------
    time : ndarray
        Time values.

    states : ndarray
        State history.

    forces : ndarray
        Applied control forces.
    """

    steps = int(round(duration / dt))

    time = np.arange(steps + 1) * dt

    states = np.zeros((steps + 1, len(x0)))
    forces = np.zeros(steps)

    # Initialise system
    states[0] = np.asarray(x0, dtype=float)

    # Reset controller
    controller.reset(states[0].copy())

    # Create the delay belt (once per run)
    delay = DelayLine(delay_steps)

    F_max = params["F_max"]
    x_max = params["x_max"]

    # Simulation loop
    for k in range(steps):

        # Current observed state
        y = states[k].copy()

        # Controller calculates desired force
        u = controller.act(y)

        # Require a scalar force
        u = float(np.asarray(u))

        # Motor force saturation
        u_cmd = np.clip(u, -F_max, F_max)

        # Delay: the plant gets the command from d steps ago
        u_applied = delay.push(u_cmd)

        # Log what the plant actually received
        forces[k] = u_applied

        # Advance plant using generic RK4
        x_next = rk4_step(plant, y, u_applied, params, dt)

        # Apply rail limits
        if x_next[0] > x_max:
            x_next[0] = x_max
            x_next[1] = 0.0

        elif x_next[0] < -x_max:
            x_next[0] = -x_max
            x_next[1] = 0.0

        states[k + 1] = x_next

    return time, states, forces
