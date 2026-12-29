import sys, time
from pathlib import Path
ROOT = Path(r"d:/SEM 5/mppi/FPGA-Accelerated-MPPI-Controller-main")
sys.path.insert(0, str(ROOT/'simulator')); sys.path.insert(0, str(ROOT))
import numpy as np
import mppi.tune_mppi as T
from mppi.mppi import MPPI

class ColouredMPPI(MPPI):
    """MPPI with temporally correlated (OU) exploration noise.

    i.i.d. per-knot noise explores fast, local corrections well -- which is why
    pole angle already regulates -- but almost never proposes the sustained,
    coherent force profile needed to walk the cart back to centre. An AR(1)
    noise process with correlation `beta` makes those maneuvers likely while
    keeping the marginal variance at noise_sigma**2.
    """
    def __init__(self, *a, beta=0.0, **kw):
        super().__init__(*a, **kw)
        self.beta = float(beta)

    def _draw(self):
        w = self.rng.normal(0., self.noise_sigma, (self.samples, self.horizon))
        if self.beta <= 0.0:
            return w
        b = self.beta; s = np.sqrt(1.0 - b*b)
        out = np.empty_like(w); out[:, 0] = w[:, 0]
        for k in range(1, self.horizon):
            out[:, k] = b*out[:, k-1] + s*w[:, k]
        return out

    def act(self, y):
        x = np.asarray(y, float).copy(); x[2] = (x[2]+np.pi) % (2*np.pi) - np.pi
        noise = self._draw()
        cand = np.clip(self.plan[None,:]+noise, -self.F_max, self.F_max)
        costs = self._rollout_cost(np.repeat(x[None,:], self.samples, 0), cand)
        s = costs - costs.min(); good = s[s <= np.median(s)]
        scale = max(float(good.std()), 1e-9)
        w = np.exp(np.clip(-s/(max(self.temperature,1e-9)*scale), -80., 0.)); w /= w.sum()
        self.ess = float(1.0/np.sum(w*w))
        self.plan = np.clip(self.plan + w @ noise, -self.F_max, self.F_max)
        out = float(self.plan[0]); self._phase += 1
        if self._phase >= self.decim:
            self._phase = 0; self.plan[:-1] = self.plan[1:]; self.plan[-1] = 0.
        return out

T.MPPI = ColouredMPPI                      # tuner builds this class instead
starts = {'nominal': T.screened_starts(T.NOMINAL), 'corner': T.screened_starts(T.CORNER)}
print(f"{'cfg':<42} {'nom':>7} {'cor':>7} {'rail':>5} {'sat%':>6} {'sec':>5}", flush=True)
base = dict(Q=(80.,3.,100.,.5), samples=512, temperature=1.0, plan_dt=.02, R=0.1)
for beta in (0.0, 0.85, 0.95, 0.98):
    for H in (75,):
        cfg = dict(base, horizon=H, noise_sigma=1.0, beta=beta)
        t0=time.time(); row,_ = T.evaluate(cfg, 'c', starts)
        print(f"beta={beta:<5} H{H} sig1.0{'':<18} {row['nominal_successes']:>4}/{row['nominal_cases']:<2} "
              f"{row['corner_successes']:>4}/{row['corner_cases']:<2} {row['rail_contacts']:>5} "
              f"{row['nominal_saturation_pct']:>6.2f} {time.time()-t0:>5.0f}", flush=True)
