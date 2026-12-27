"""Sampling based Model Predictive Path Integral controller for cart-pole balance."""
import numpy as np


class MPPI:
    """MPPI controller; state order [x, x_dot, theta, theta_dot], upright theta=0.

    The plan is a sequence of `horizon` force knots spaced `plan_dt` apart. Rolling
    the model out on a coarser grid than the 5 ms control tick buys lookahead at a
    fraction of the cost; plan_dt == dt reproduces a tick-by-tick rollout.
    """

    def __init__(self, params, dt=0.005, horizon=40, samples=256, temperature=1.0,
                 noise_sigma=2.0, Q=(8.0, 0.3, 100.0, 0.5), R=0.1,
                 seed=0, inner_steps=1, plan_dt=0.02):
        self.params = dict(params)
        self.dt = float(dt)
        self.plan_dt = float(plan_dt)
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
        self.ess = float(self.samples)
        # how many control ticks one plan knot is held for
        self.decim = max(1, int(round(self.plan_dt / self.dt)))
        self._phase = 0
        p = self.params
        self.J = p['I'] + p['m'] * p['l'] ** 2
        self.ml = p['m'] * p['l']
        self.Mm = p['M'] + p['m']
        self.mgl = p['m'] * p['g'] * p['l']
        self.bx, self.bth = p['bx'], p['btheta']
        self.q0, self.q1, self.q2, self.q3 = self.Q

    def reset(self, x0):
        self.plan.fill(0.0)
        self.n_fail = 0
        self._phase = 0

    def _rollout_cost(self, state, actions):
        """Vectorised RK4 over independent sampled force sequences (dynamics inlined)."""
        x, xd = state[:, 0].copy(), state[:, 1].copy()
        th, thd = state[:, 2].copy(), state[:, 3].copy()
        cost = np.zeros(len(x))
        h = self.plan_dt / self.inner_steps
        J, ml, Mm, mgl, bx, bth = self.J, self.ml, self.Mm, self.mgl, self.bx, self.bth
        rail = self.x_max - 0.02
        pi2 = 2 * np.pi

        def deriv(x, xd, th, thd, u):
            s, c = np.sin(th), np.cos(th)
            mlc = ml * c
            R1 = u - bx * xd + ml * thd * thd * s
            R2 = mgl * s - bth * thd
            D = Mm * J - mlc * mlc
            return xd, (J * R1 - mlc * R2) / D, thd, (Mm * R2 - mlc * R1) / D

        for u in actions.T:
            for _ in range(self.inner_steps):
                a1, b1, c1, d1 = deriv(x, xd, th, thd, u)
                a2, b2, c2, d2 = deriv(x + .5*h*a1, xd + .5*h*b1, th + .5*h*c1, thd + .5*h*d1, u)
                a3, b3, c3, d3 = deriv(x + .5*h*a2, xd + .5*h*b2, th + .5*h*c2, thd + .5*h*d2, u)
                a4, b4, c4, d4 = deriv(x + h*a3, xd + h*b3, th + h*c3, thd + h*d3, u)
                x   = x   + (h/6.0)*(a1 + 2*a2 + 2*a3 + a4)
                xd  = xd  + (h/6.0)*(b1 + 2*b2 + 2*b3 + b4)
                th  = th  + (h/6.0)*(c1 + 2*c2 + 2*c3 + c4)
                thd = thd + (h/6.0)*(d1 + 2*d2 + 2*d3 + d4)
            thw = (th + np.pi) % pi2 - np.pi
            ax = np.abs(x)
            cost += (self.q0*x*x + self.q1*xd*xd + self.q2*thw*thw + self.q3*thd*thd
                     + self.R*u*u)
            cost += 2e4 * np.maximum(ax - rail, 0.0)**2
            cost += 1e5 * (ax >= self.x_max)
            # Balance controller scope: large excursions get a strong terminal penalty.
            cost += 2e4 * np.maximum(np.abs(thw) - 0.5, 0.0)**2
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
        # Scale the cost before the softmax. Raw costs span ~5e5 here because a
        # rollout that touches the rail collects 1e5 per remaining step, while the
        # informative part of the cost is O(10). Exponentiating that directly leaves
        # an effective sample size of 1 of `samples`: the plan is then set by a single
        # random rollout each tick and the commanded force chatters. Normalising by the
        # spread of the better half keeps the weighting informative and scale-free.
        shifted = costs - np.min(costs)
        better = shifted[shifted <= np.median(shifted)]
        scale = max(float(better.std()), 1e-9)
        logits = -shifted / (max(self.temperature, 1e-9) * scale)
        weights = np.exp(np.clip(logits, -80.0, 0.0))
        weights /= weights.sum()
        self.ess = float(1.0 / np.sum(weights * weights))
        self.plan = np.clip(self.plan + weights @ noise, -self.F_max, self.F_max)
        out = float(self.plan[0])
        # A knot spans `decim` control ticks; only shift once it has been served.
        self._phase += 1
        if self._phase >= self.decim:
            self._phase = 0
            self.plan[:-1] = self.plan[1:]
            self.plan[-1] = 0.0
        return out
