"""Classical cart-pole controllers for the team's existing simulation API."""
import numpy as np
from scipy.linalg import solve_discrete_are
from cartpole import plant, DEFAULT_PARAMS
from integrator import rk4_step


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class LQRController:
    def __init__(self, params=None, dt=0.005, Q=None, R=0.1):
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.dt = dt
        self.Q = np.diag([30., 2., 100., 3.]) if Q is None else np.asarray(Q, dtype=float)
        self.R = np.array([[float(R)]])
        # Differentiate the discrete RK4 model at the upright equilibrium.
        x0 = np.zeros(4)
        eps = 1e-5
        def step(x, u):
            return rk4_step(plant, x, u, self.params, dt)
        self.A = np.column_stack([(step(x0 + eps*d, 0.) - step(x0 - eps*d, 0.))/(2*eps) for d in np.eye(4)])
        self.B = ((step(x0, eps) - step(x0, -eps))/(2*eps))[:, None]
        P = solve_discrete_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.solve(self.R + self.B.T @ P @ self.B, self.B.T @ P @ self.A).ravel()

    def reset(self, x0):
        pass

    def act(self, y):
        error = np.asarray(y, dtype=float).copy()
        error[2] = wrap_angle(error[2])
        return float(np.clip(-self.K @ error, -self.params['F_max'], self.params['F_max']))


class EnergySwingUpController:
    def __init__(self, params=None, dt=0.005, k_energy=3.6, k_position=63., k_velocity=2.75,
                 acceleration_max=6.9, catch_angle=0.32, catch_speed=3.75):
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.dt = dt
        self.k_energy = k_energy
        self.k_position = k_position
        self.k_velocity = k_velocity
        self.acceleration_max = acceleration_max
        self.catch_angle = catch_angle
        self.catch_speed = catch_speed
        self.lqr = LQRController(self.params, dt)
        self.reset(np.zeros(4))

    def reset(self, x0):
        self.lqr.reset(x0)
        self.balancing = False
        self.steps = 0
        self.mode_history = []
        # Energy feedback alone is zero at exact hanging rest. Seed motion.
        self.kick_steps = int(round(0.05/self.dt)) if abs(abs(wrap_angle(x0[2]))-np.pi)<0.02 and abs(x0[3])<0.05 else 0

    def energy_error(self, y):
        p = self.params
        theta, omega = y[2], y[3]
        J = p['I'] + p['m']*p['l']**2
        return 0.5*J*omega**2 + p['m']*p['g']*p['l']*(np.cos(theta)-1)

    def act(self, y):
        p = self.params
        x, v, theta, omega = map(float, y)
        angle = wrap_angle(theta)
        if self.balancing:
            # Hysteresis avoids immediate switching back near the catch threshold.
            self.balancing = abs(angle)<0.55 and abs(omega)<5.
        else:
            self.balancing = (abs(angle)<self.catch_angle and abs(omega)<self.catch_speed
                              and abs(x)<0.86*p['x_max'])
        if self.balancing:
            force = self.lqr.act(y)
        else:
            # Energy shaping chooses a desired cart acceleration.
            a = (self.k_energy*self.energy_error(y)*omega*np.cos(theta)
                 - self.k_position*x - self.k_velocity*v)
            a = np.clip(a, -self.acceleration_max, self.acceleration_max)
            if self.steps < self.kick_steps:
                a = 3.
            # Convert desired acceleration to force using the nonlinear plant equations.
            J = p['I'] + p['m']*p['l']**2
            ml = p['m']*p['l']
            c = ml*np.cos(theta)
            r2 = ml*p['g']*np.sin(theta) - p['btheta']*omega
            force = (p['M']+p['m']-c*c/J)*a + c*r2/J + p['bx']*v - ml*omega**2*np.sin(theta)
        self.mode_history.append('LQR' if self.balancing else 'energy')
        self.steps += 1
        return float(np.clip(force, -p['F_max'], p['F_max']))


class ConstantForceController:
    def __init__(self, force=1.):
        self.force = float(force)
    def reset(self, x0):
        pass
    def act(self, y):
        return self.force
