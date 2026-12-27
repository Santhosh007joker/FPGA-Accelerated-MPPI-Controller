"""Sampling based Model Predictive Path Integral controller for cart-pole balance."""
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulator'))
from cartpole import plant


class MPPI:
    """MPPI controller; state order [x, x_dot, theta, theta_dot], upright theta=0."""

    def __init__(self, params, dt=0.005, horizon=30, samples=256, temperature=1.0,
                 noise_sigma=2.0, Q=(8.0, 0.3, 100.0, 0.5), R=0.1,
                 seed=0, inner_steps=2):
        self.params = dict(params)
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.samples = int(samples)
        self.temperature = float(temperature)
        self.noise_sigma = float(noise_sigma)
        self.Q = np.asarray(Q, dtype=float)
        self.R = float(R)
        self.inner_steps = int(inner_steps)
        self.rng = np.random.default_rng(seed)
        self.F_max = float(params['F_max'])
        self.x_max = float(params['x_max'])
        self.plan = np.zeros(self.horizon)
        self.n_fail = 0

    def reset(self, x0):
        self.plan.fill(0.0)
        self.n_fail = 0

    def _rollout_cost(self, states, actions):
        # Vectorized RK4 plant integration over independent sampled trajectories.
        n = len(states)
        cost = np.zeros(n)
        s = states.copy()
        h = self.dt / self.inner_steps
        for u in actions.T:
            for _ in range(self.inner_steps):
                k1 = plant(s, u, self.params)
                k2 = plant(s + 0.5*h*k1, u, self.params)
                k3 = plant(s + 0.5*h*k2, u, self.params)
                k4 = plant(s + h*k3, u, self.params)
                s += (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            th = (s[:, 2] + np.pi) % (2*np.pi) - np.pi
            cost += np.sum(self.Q * s*s, axis=1) + self.R*u*u
            cost += 2e4 * np.maximum(np.abs(s[:, 0]) - (self.x_max - 0.02), 0.0)**2
            cost += 1e5 * (np.abs(s[:, 0]) >= self.x_max)
            # Balance controller scope: large excursions get a strong terminal penalty.
            cost += 2e4 * np.maximum(np.abs(th) - 0.5, 0.0)**2
        return cost

    def act(self, y):
        x = np.asarray(y, dtype=float).copy()
        x[2] = (x[2] + np.pi) % (2*np.pi) - np.pi
        noise = self.rng.normal(0.0, self.noise_sigma, (self.samples, self.horizon))
        candidates = np.clip(self.plan[None, :] + noise, -self.F_max, self.F_max)
        initial = np.repeat(x[None, :], self.samples, axis=0)
        costs = self._rollout_cost(initial, candidates)
        delta = candidates - self.plan[None, :]
        costs += np.sum(self.plan[None, :] * delta, axis=1) * self.R / max(self.noise_sigma**2, 1e-9)
        logits = -(costs - np.min(costs)) / max(self.temperature, 1e-9)
        weights = np.exp(np.clip(logits, -80.0, 0.0))
        weights /= weights.sum()
        self.plan = np.clip(self.plan + weights @ noise, -self.F_max, self.F_max)
        out = float(self.plan[0])
        self.plan[:-1] = self.plan[1:]
        self.plan[-1] = 0.0
        return out
