import sys, time
from pathlib import Path
ROOT = Path(r"d:/SEM 5/mppi/FPGA-Accelerated-MPPI-Controller-main")
sys.path.insert(0, str(ROOT/'simulator')); sys.path.insert(0, str(ROOT))
import numpy as np
from cartpole import DEFAULT_PARAMS
from simulator import simulate
from mppi.mppi import MPPI
p = dict(DEFAULT_PARAMS, x_max=.4, F_max=10.)
wrap = lambda a: (a+np.pi)%(2*np.pi)-np.pi

def hold(**kw):
    c = MPPI(p, dt=.005, seed=0, **kw)
    t,X,F,info = simulate([0.,0.,0.,0.], c, p, 4., .005, delay_steps=1, seed=0)
    tl = t >= t[-1]-1.0
    return (np.abs(wrap(X[tl,2])).max(), np.abs(X[tl,0]).max(),
            float(np.std(F[tl[:len(F)]])), getattr(c,'ess',float('nan')))

print("EQUILIBRIUM HOLD  (start exactly at target; box is |th|<0.02, |x|<0.05)")
print(f"{'samples':>8} {'sigma':>6} | {'|th|max':>9} {'|x|max':>8} {'Fstd':>6} {'ESS':>7} {'sec':>6}")
for sig in (0.5, 1.5):
    for ns in (128, 512, 2048):
        t0=time.time()
        th,xx,fs,ess = hold(horizon=40, samples=ns, noise_sigma=sig,
                            temperature=1.0, plan_dt=.02, R=0.1)
        flag = "  <-- IN BOX" if (th<0.02 and xx<0.05) else ""
        print(f"{ns:>8} {sig:>6.1f} | {th:>9.5f} {xx:>8.5f} {fs:>6.2f} {ess:>7.1f} {time.time()-t0:>6.1f}{flag}", flush=True)
