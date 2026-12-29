import sys, time
from pathlib import Path
ROOT = Path(r"d:/SEM 5/mppi/FPGA-Accelerated-MPPI-Controller-main")
sys.path.insert(0, str(ROOT/'simulator')); sys.path.insert(0, str(ROOT))
from mppi.tune_mppi import evaluate, screened_starts, NOMINAL, CORNER
starts = {'nominal': screened_starts(NOMINAL), 'corner': screened_starts(CORNER)}
print(f"{'cfg':<46} {'nom':>7} {'cor':>7} {'rail':>5} {'sat%':>6} {'sec':>5}", flush=True)
grid = [
    dict(Q=(80.,3.,100.,.5),  horizon=40, samples=512, noise_sigma=1.0, temperature=1.0, plan_dt=.02, R=0.1),
    dict(Q=(300.,10.,100.,.5),horizon=40, samples=512, noise_sigma=1.0, temperature=1.0, plan_dt=.02, R=0.1),
    dict(Q=(80.,3.,100.,.5),  horizon=75, samples=512, noise_sigma=1.0, temperature=1.0, plan_dt=.02, R=0.1),
    dict(Q=(300.,10.,100.,.5),horizon=75, samples=512, noise_sigma=1.0, temperature=1.0, plan_dt=.02, R=0.1),
    dict(Q=(300.,10.,200.,2.),horizon=75, samples=512, noise_sigma=1.0, temperature=1.0, plan_dt=.03, R=0.1),
]
for cfg in grid:
    t0=time.time(); row,_ = evaluate(cfg, 'q', starts)
    lab = f"Q{tuple(cfg['Q'])} H{cfg['horizon']} pdt{cfg['plan_dt']}"
    print(f"{lab:<46} {row['nominal_successes']:>4}/{row['nominal_cases']:<2} "
          f"{row['corner_successes']:>4}/{row['corner_cases']:<2} {row['rail_contacts']:>5} "
          f"{row['nominal_saturation_pct']:>6.2f} {time.time()-t0:>5.0f}", flush=True)
