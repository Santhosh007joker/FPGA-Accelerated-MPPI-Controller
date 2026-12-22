"""Teammate's supplied simulator with an opt-in stop_on_rail=True option.

Original sensor, actuator, RK4, disturbance and collision equations retained.
The pinned-plant import is deferred until required, so a stop-on-contact run
also works with the older shared cartpole.py. Continuing after contact still
requires the team's newer cartpole.py containing plant_pinned.
"""
import numpy as np

from cartpole import plant
from integrator import rk4_step
from collections import deque         #for delay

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

class Sensor:
    """Encoder quantisation + velocity estimated by finite difference."""
    def __init__(self, params, dt, rng=None):
        self.dt = dt
        self.th_res = 2 * np.pi / params.get("enc_cpr", 4000)   # rad per tick
        self.x_res = params.get("enc_x_res", 1e-4)              # m per tick
        self.prev = None
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.x_noise = params.get("enc_x_noise", 0.0)
        self.th_noise = params.get("enc_th_noise", 0.0)

    def reset(self):
        self.prev = None

    def measure(self, s):
        x_n = s[0] + (self.rng.normal(0.0, self.x_noise) if self.x_noise > 0 else 0.0)
        th_n = s[2] + (self.rng.normal(0.0, self.th_noise) if self.th_noise > 0 else 0.0)
        x_q = np.round(x_n / self.x_res) * self.x_res
        th_q = np.round(th_n / self.th_res) * self.th_res
        if self.prev is None:
            xd, thd = 0.0, 0.0
        else:
            xd = (x_q - self.prev[0]) / self.dt
            thd = (th_q - self.prev[1]) / self.dt
        self.prev = (x_q, th_q)
        return np.array([x_q, xd, th_q, thd])

class Disturbance:
    """A force pulse added to the cart: starts at t_push, lasts `width` seconds."""
    def __init__(self, t_push=None, magnitude=0.0, width=0.05,
                 random_sign=False, t_jitter=0.0, seed=0):
        rng = np.random.default_rng(seed)
        self.magnitude = magnitude
        if random_sign:
            self.magnitude *= rng.choice([-1.0, 1.0])
        self.t_push = t_push
        if t_push is not None and t_jitter > 0:
            self.t_push += rng.uniform(-t_jitter, t_jitter)
        self.width = width

    def force_at(self, t):
        if self.t_push is None:
            return 0.0
        if self.t_push <= t < self.t_push + self.width:
            return self.magnitude
        return 0.0


def simulate(x0, controller, params, duration, dt=0.005, delay_steps=0, disturbance=None, seed=0, stop_on_rail=False):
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

    if stop_on_rail and abs(states[0, 0]) >= params["x_max"]:
        raise ValueError("Initial state must be strictly inside rail limits")

    # Create the delay belt (once per run)
    delay = DelayLine(delay_steps)

    # Sensor with rng
    ss = np.random.SeedSequence(seed)
    sensor_ss, dist_ss = ss.spawn(2)
    sensor = Sensor(params, dt, rng=np.random.default_rng(sensor_ss))

    # For Rail limits
    e = params.get("e_rail", 0.0)
    contact_time = None

    # For logging
    raw_cmds = np.zeros(steps)

    F_max = params["F_max"]
    x_max = params["x_max"]

    # Simulation loop
    for k in range(steps):

        # True state (used by the physics) and measured state (seen by the controller)
        x_true = states[k].copy()
        y = sensor.measure(x_true)

        # Controller calculates desired force
        u = controller.act(y)

        # Logging
        raw_cmds[k] = u

        # Require a scalar force
        u = float(np.asarray(u))

        # Motor force saturation
        u_cmd = np.clip(u, -F_max, F_max)

        # Delay: the plant gets the command from d steps ago
        u_applied = delay.push(u_cmd)

        # Log what the plant actually received
        forces[k] = u_applied

        # External push (not from the motor, so not clipped and not delayed)
        d_force = disturbance.force_at(time[k]) if disturbance is not None else 0.0
        u_total = u_applied + d_force

        # Rail handling and advanced plant using generic RK4  
        
        x_ddot_free = plant(x_true, u_total, params)[1]
        pressed = (x_true[0] >= x_max and x_true[1] >= 0 and x_ddot_free > 0) or \
                  (x_true[0] <= -x_max and x_true[1] <= 0 and x_ddot_free < 0)

        if pressed:
            if contact_time is None:
                contact_time = time[k]
            from cartpole import plant_pinned
            x_next = rk4_step(plant_pinned, x_true, u_total, params, dt)
            x_next[0] = np.clip(x_next[0], -x_max, x_max)
            x_next[1] = 0.0
        else:
            x_next = rk4_step(plant, x_true, u_total, params, dt)
            if abs(x_next[0]) >= x_max:
                J = params["I"] + params["m"] * params["l"]**2
                x_hit = x_next[1]
                x_next[3] += params["m"] * params["l"] * np.cos(x_next[2]) * (1 + e) * x_hit / J
                x_next[0] = np.clip(x_next[0], -x_max, x_max)
                x_next[1] = -e * x_hit
                if contact_time is None:
                    contact_time = time[k + 1]

        states[k + 1] = x_next
        if stop_on_rail and contact_time is not None:
            time = time[:k + 2]
            states = states[:k + 2]
            forces = forces[:k + 1]
            raw_cmds = raw_cmds[:k + 1]
            break

    sat_fraction = float(np.mean(np.abs(raw_cmds) > F_max))

    info = {
        "raw_cmds": raw_cmds,
        "sat_fraction": sat_fraction,
        "contact_time": contact_time,
        "seed": seed,
         }

    return time, states, forces, info
