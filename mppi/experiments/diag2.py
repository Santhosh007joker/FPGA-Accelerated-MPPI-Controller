import sys
from pathlib import Path
ROOT = Path(r"d:/SEM 5/mppi/FPGA-Accelerated-MPPI-Controller-main")
sys.path.insert(0, str(ROOT/'simulator')); sys.path.insert(0, str(ROOT))
import numpy as np
from mppi.tune_mppi import run_start, screened_starts, NOMINAL
starts = screened_starts(NOMINAL)
cfg = dict(horizon=40, samples=1024, noise_sigma=1.0, temperature=1.0, plan_dt=.02, R=0.1)
print("per-start breakdown, s1024 sig1.0  (box: |th|<0.02 AND |x|<0.05 over last 1s)")
print(f"{'start(x,th)':>14} {'ok':>5} {'tail|th|':>9} {'tail|x|':>8} {'peak|x|':>8} {'rail':>5}")
for x0, th0 in starts:
    r = run_start(cfg, NOMINAL, x0, th0)
    t, X = r['t'], r['X']
    tail = t >= t[-1]-1.0
    th = (X[:,2]+np.pi)%(2*np.pi)-np.pi
    tth = np.abs(th[tail]).max(); txx = np.abs(X[tail,0]).max()
    print(f"({x0:>5.2f},{th0:>5.2f}) {str(r['ok']):>5} {tth:>9.4f} {txx:>8.4f} "
          f"{r['peak_x']:>8.4f} {str(r['contact']):>5}   "
          f"{'th FAILS' if tth>=0.02 else ''}{' x FAILS' if txx>=0.05 else ''}", flush=True)
