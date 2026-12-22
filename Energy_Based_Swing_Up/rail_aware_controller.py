"""Rail-aware energy shaping + LQR catch (V3); measured-state feedback only.

Uses the existing controller interface: reset(x0), act(y) -> float.
No access to simulator true states, future disturbance, or actual delay.
A braking-distance speed envelope limits acceleration in BOTH modes.
Not a formal safety guarantee: limited forces, estimation error and delay can
make even a maximum-braking command insufficient.
"""
import math
import numpy as np
from cartpole import DEFAULT_PARAMS
from controllers import LQRController

V2 = dict(Q=[53.994962, 1.662142, 100., 2.560198], R=.087483,
          k_energy=3.5326, k_position=54.184228, k_velocity=1.865014,
          acceleration_max=5.476585, catch_angle=.39738, catch_speed=3.627307)
BASE_V3 = dict(V2, brake_accel=5., rail_buffer=.035, guard_delay=.025,
               guard_response=.055, omega_alpha=.65, catch_rail_fraction=.86)


def wrap(theta):
    return (theta + math.pi) % (2 * math.pi) - math.pi


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


class RailAwareSwingUpController:
    def __init__(self, params=None, dt=.005, **config):
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.dt = float(dt)
        self.config = dict(BASE_V3, **config)
        if set(self.config) != set(BASE_V3):
            raise ValueError("Unknown V3 parameters: " + str(set(self.config)-set(BASE_V3)))
        c = self.config
        self.lqr = LQRController(self.params, dt, Q=np.diag(c["Q"]), R=c["R"])
        self.K = tuple(float(k) for k in self.lqr.K)
        p = self.params
        self.total_mass = p["M"] + p["m"]
        self.ml = p["m"] * p["l"]
        self.J = p["I"] + p["m"] * p["l"]**2
        self.mgl = self.ml * p["g"]
        self.bx, self.bt = p["bx"], p["btheta"]
        self.force_limit = p["F_max"]
        self.safe_rail = p["x_max"] - c["rail_buffer"]
        if self.safe_rail <= 0 or min(c["brake_accel"], c["guard_response"]) <= 0:
            raise ValueError("Invalid braking-envelope parameters")
        if not 0 < c["omega_alpha"] <= 1 or not 0 < c["catch_rail_fraction"] <= 1:
            raise ValueError("Invalid filter/catch fraction")
        self.reset(np.zeros(4))

    def reset(self, x0):
        self.lqr.reset(x0)
        self.balancing = False
        self.steps = 0
        self.mode_history = []
        self.guard_history = []
        self.omega = float(x0[3])
        theta = wrap(float(x0[2]))
        self.kick_steps = round(.05/self.dt) if abs(abs(theta)-math.pi) < .02 and abs(x0[3]) < .05 else 0
        # Kick inwards if a cart is off-centre.
        self.kick_dir = -1. if x0[0] > 0 else 1.

    def safe_speed(self, remaining):
        """Outward speed satisfying v*t_delay + v²/(2*b) <= clearance."""
        c = self.config
        if remaining <= 0:
            # Outside the buffer: recover inwards rather than demand v=0.
            return max(-.55, remaining / c["guard_response"])
        b, lag = c["brake_accel"], c["guard_delay"]
        return math.sqrt((b*lag)**2 + 2*b*remaining) - b*lag

    def act(self, y):
        x, v, theta, omega_measured = map(float, y)
        c = self.config
        # Quantized angle finite differences can jump in ~0.314 rad/s increments.
        self.omega += c["omega_alpha"] * (omega_measured - self.omega)
        w = self.omega
        angle = wrap(theta)
        co, si = math.cos(theta), math.sin(theta)
        coupling = self.ml*co
        effective_mass = self.total_mass - coupling*coupling/self.J
        r2 = self.mgl*si - self.bt*w
        bias = coupling*r2/self.J + self.bx*v - self.ml*w*w*si

        if self.balancing:
            self.balancing = abs(angle) < .55 and abs(w) < 5.
        else:
            self.balancing = (abs(angle) < c["catch_angle"]
                              and abs(w) < c["catch_speed"]
                              and abs(x) < c["catch_rail_fraction"]*self.params["x_max"])
        if self.balancing:
            # Convert the saturated upright LQR command to desired acceleration.
            f0 = clamp(-sum(k*z for k,z in zip(self.K,(x,v,angle,w))),
                       -self.force_limit,self.force_limit)
            a0 = (f0-bias)/effective_mass
        else:
            e = .5*self.J*w*w + self.mgl*(co-1.)
            a0 = c["k_energy"]*e*w*co - c["k_position"]*x - c["k_velocity"]*v
            a0 = clamp(a0,-c["acceleration_max"],c["acceleration_max"])
            if self.steps < self.kick_steps:
                a0 = 3.*self.kick_dir

        # Signed velocity bounds for the left and right rail. The acceleration
        # guard recomputes both at every measured control update.
        vmax = self.safe_speed(self.safe_rail-x)
        vmin = -self.safe_speed(self.safe_rail+x)
        response = c["guard_response"]
        a_upper = (vmax-v)/response
        a_lower = (vmin-v)/response
        a_safe = clamp(a0,a_lower,a_upper)
        force = clamp(effective_mass*a_safe+bias,-self.force_limit,self.force_limit)
        self.guard_history.append(abs(a_safe-a0)>1e-9)
        self.mode_history.append("LQR" if self.balancing else "energy")
        self.steps += 1
        return float(force)


def make_controller(params, dt, config=None):
    """Explicit config factory used by the V3 tuner."""
    return RailAwareSwingUpController(params, dt, **(BASE_V3 if config is None else config))
