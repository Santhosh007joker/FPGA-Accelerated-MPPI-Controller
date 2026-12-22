"""V3 Task B tuning + frozen V2 comparator, no independent final test.

Run alongside rail_aware_controller.py, benchmark_controllers_v2.py,
simulator_stop_on_rail.py, cartpole.py, integrator.py, controllers.py.
  py tune_controllers_v3.py --workers 4 --out tuning_results_v3
Default exactly 60 distinct V3 candidates; each on the six protocol starts
under BOTH nominal and corner conditions. No extra unlogged gain trials.
Candidate selection: maximize min(nominal,corner) success; then contiguous
delay margin (0..16, nominal starts), then mean angle-only swing-up time
among successful runs. Peak rail excursion is reported, not a final tie-break.
Search proposal heuristic may use total successes and failure counts solely
to choose candidates to explore within the budget. No held-out test is run.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import benchmark_controllers_v2 as bench
import simulator_stop_on_rail as sim
from controllers import EnergySwingUpController, LQRController
from rail_aware_controller import RailAwareSwingUpController, BASE_V3, V2

SEARCH_SEED = 2026122303
# All candidate ranges are fixed before tuning. Q_angle stays at 100 to avoid
# scale redundancy. R and other Q entries are varied jointly.
BOUNDS = dict(k_energy=(1.5,14.),k_position=(12.,90.),k_velocity=(.6,7.),
              acceleration_max=(3.5,14.),catch_angle=(.15,.50),catch_speed=(1.4,4.9),
              brake_accel=(2.5,10.),rail_buffer=(.012,.07),guard_delay=(.012,.065),
              guard_response=(.025,.12),omega_alpha=(.25,1.),catch_rail_fraction=(.65,.98),
              R=(.025,.25))
Q_BOUNDS = [(10.,160.),(.5,10.),(100.,100.),(.75,10.)]


def canonical(c):
    return json.dumps(c,sort_keys=True,separators=(",",":"))


def bounded(c):
    c = dict(c)
    for k,(lo,hi) in BOUNDS.items():
        c[k]=round(float(np.clip(c[k],lo,hi)),7)
    c["Q"]=[round(float(np.clip(v,lo,hi)),7) for v,(lo,hi) in zip(c["Q"],Q_BOUNDS)]
    return c


def first_candidates(n):
    """Deterministic guard-only and gain/guard combinations, then diverse draws."""
    proposals = [
        dict(BASE_V3),
        dict(BASE_V3,brake_accel=3.5,rail_buffer=.045,guard_response=.08),
        dict(BASE_V3,brake_accel=7.,rail_buffer=.025,guard_response=.045),
        dict(BASE_V3,catch_angle=.28,catch_speed=2.7,rail_buffer=.035),
        dict(BASE_V3,k_energy=5.5,k_position=35.,k_velocity=2.5,acceleration_max=8.),
        dict(BASE_V3,k_energy=8.,k_position=30.,k_velocity=3.,acceleration_max=10.,brake_accel=7.),
        dict(BASE_V3,k_energy=7.,k_position=55.,k_velocity=3.,acceleration_max=10.,brake_accel=6.),
        dict(BASE_V3,k_energy=4.5,k_position=25.,k_velocity=3.,acceleration_max=7.,brake_accel=4.),
        dict(BASE_V3,k_energy=10.,k_position=20.,k_velocity=2.,acceleration_max=12.,brake_accel=7.,rail_buffer=.05),
        dict(BASE_V3,k_energy=8.,k_position=75.,k_velocity=3.5,acceleration_max=9.,brake_accel=6.5,catch_speed=4.5),
        dict(BASE_V3,k_energy=5.,k_position=60.,k_velocity=4.,acceleration_max=7.,brake_accel=4.,omega_alpha=.9),
        dict(BASE_V3,k_energy=8.,k_position=42.,k_velocity=2.,acceleration_max=9.,brake_accel=7.,catch_angle=.47,catch_speed=4.7),
    ]
    rng=np.random.default_rng(SEARCH_SEED)
    seen=set(); output=[]
    for c in proposals:
        c=bounded(c); k=canonical(c)
        if k not in seen:
            output.append(c);seen.add(k)
    while len(output)<n:
        c=dict(BASE_V3)
        # Broad but physically plausible log-uniform gain draws.
        for k,(lo,hi) in BOUNDS.items():
            c[k]=float(np.exp(rng.uniform(np.log(lo),np.log(hi))))
        c["Q"]=[float(np.exp(rng.uniform(np.log(lo),np.log(hi)))) if lo!=hi else lo
                 for lo,hi in Q_BOUNDS]
        c=bounded(c); k=canonical(c)
        if k not in seen:
            output.append(c);seen.add(k)
    return output[:n]


def perturb(parent,rng,scale):
    c=dict(parent)
    for k in BOUNDS:
        c[k]=parent[k]*float(np.exp(rng.normal(0,scale)))
    c["Q"]=[v*float(np.exp(rng.normal(0,scale))) for v in parent["Q"]]
    return bounded(c)


def factory(config,name):
    def make(p,dt):
        if name=="V2":
            gains={k:config[k] for k in bench.ENERGY_KEYS}
            h=EnergySwingUpController(p,dt=dt,**gains)
            h.lqr=LQRController(p,dt=dt,Q=np.diag(config["Q"]),R=config["R"])
            return h
        return RailAwareSwingUpController(p,dt,**config)
    return make


def run_cases(task):
    cid,config,cases,name=task
    make=factory(config,name)
    rows=[]
    for c in cases:
        try:
            m,_=bench.run_episode(make,c,sim)
        except Exception as exc:
            m={k:"" for k in bench.METRICS}
            m.update(status="error",success=False,rail_contact=False,error=f"{type(exc).__name__}: {exc}")
        rows.append(dict(candidate=cid,controller=name,**{k:v for k,v in c.items() if k!="x0"},
                         initial_state=json.dumps(c["x0"]),**m))
    return cid,config,rows


def metrics(cid,c,rows):
    groups={k:[r for r in rows if r["condition"]==k] for k in ("nominal","corner")}
    success={k:sum(r["success"] is True for r in v) for k,v in groups.items()}
    wins=[r for r in rows if r["success"] is True]
    def mean(key,data):
        vals=[r[key] for r in data if r[key]!=""]
        return float(np.mean(vals)) if vals else None
    return dict(candidate=cid,config=c,nominal_successes=success["nominal"],corner_successes=success["corner"],
                nominal_cases=len(groups["nominal"]),corner_cases=len(groups["corner"]),
                primary_min_success_pct=100*min(success[k]/len(groups[k]) for k in groups),
                total_successes=len(wins),rail_contacts=sum(r["rail_contact"] is True for r in rows),
                errors=sum(r["status"]=="error" for r in rows),
                mean_successful_angle_time_s=mean("angle_only_time_s",wins),
                mean_successful_settling_s=mean("settling_time_s",wins),
                peak_cart_m=max((r["peak_cart_m"] for r in rows if r["peak_cart_m"]!=""),default=None),
                mean_rms_motor_force_N=mean("rms_motor_force_N",rows),
                mean_motor_saturation_pct=mean("motor_at_limit_pct",rows),
                delay_margin_steps=None)


def search_key(r):
    return (-r["primary_min_success_pct"],-r["total_successes"],r["rail_contacts"],
            r["mean_successful_angle_time_s"] if r["mean_successful_angle_time_s"] is not None else math.inf)


def final_key(r):
    return (-r["primary_min_success_pct"],-r["delay_margin_steps"],
            r["mean_successful_angle_time_s"] if r["mean_successful_angle_time_s"] is not None else math.inf,
            r["candidate"])


def append_csv(path,rows):
    if not rows:return
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if f.tell()==0:w.writeheader()
        w.writerows(rows)


def flatten(row):
    return {**{k:v for k,v in row.items() if k!="config"},
            "parameters_json":json.dumps(row["config"],sort_keys=True)}


def delay_margin(cid,c,nominal,out,name="V3"):
    """Largest contiguous all-start pass from zero delay; no extrapolation."""
    best=-1
    for d in range(17):
        cases=[dict(s,condition=f"delay_{d:02d}",suite="delay",
                    case_id=f"delay_{d:02d}__{s['start_id']}",delay_steps=d) for s in nominal]
        _,_,rows=run_cases((cid,c,cases,name))
        append_csv(out/"delay_cases.csv",rows)
        if not all(r["success"] is True for r in rows):
            break
        best=d
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--budget",type=int,default=60,help="At most 60 candidates; smaller values are development only")
    p.add_argument("--out",type=Path,default=Path("tuning_results_v3"))
    a=p.parse_args()
    if not 1<=a.budget<=60 or a.workers<1:p.error("Budget 1..60, workers >=1")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):p.error("Choose a new output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    cases,_=bench.make_scenarios("pilot",bench.PILOT_SEED,12,False,"core","B")
    assert len(cases)==12
    nominal=[c for c in cases if c["condition"]=="nominal"]
    bench.write_json(a.out/"training_scenarios.json",cases)
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
            ("rail_aware_controller.py","tune_controllers_v3.py","benchmark_controllers_v2.py",
             "simulator_stop_on_rail.py","cartpole.py","controllers.py","integrator.py")}
    bench.write_json(a.out/"search_settings.json",dict(candidate_budget=a.budget,seed=SEARCH_SEED,
                      protocol="Task B; 6 nominal + 6 corner at-rest starts, 10 s, 2 s final dwell",
                      delay_margin="contiguous all nominal starts; stop at first failed delay, tested only for primary ties",
                      primary="min nominal/corner successes",tie_break="delay margin then mean successful angle-only time",
                      bounds=BOUNDS,Q_bounds=Q_BOUNDS,source_sha256=hashes,
                      test_run=False,corner_settings_provisional=True))
    t0=time.perf_counter()
    all_r=[];seen=set()
    rng=np.random.default_rng(SEARCH_SEED+1)
    # Fixed V2 is a separate comparator, not a V3 candidate.
    _,_,v2rows=run_cases(("V2_fixed",V2,cases,"V2"))
    v2=metrics("V2_fixed",V2,v2rows)
    append_csv(a.out/"v2_training_cases.csv",v2rows)
    print("Frozen V2:",v2["nominal_successes"],"/6 nominal,",v2["corner_successes"],"/6 corner",flush=True)
    executor=ProcessPoolExecutor(max_workers=a.workers) if a.workers>1 else None
    def evaluate(configs):
        tasks=[]
        for c in configs:
            cid=f"v3_{len(seen)+1:03d}"
            seen.add(canonical(c))
            tasks.append((cid,c,cases,"V3"))
        results=executor.map(run_cases,tasks) if executor else map(run_cases,tasks)
        for cid,c,rows in results:
            r=metrics(cid,c,rows);all_r.append(r)
            append_csv(a.out/"training_cases.csv",rows)
            append_csv(a.out/"candidate_log.csv",[flatten(r)])
            print(f"{cid} {r['nominal_successes']}/6 nom {r['corner_successes']}/6 corner | contact={r['rail_contacts']} | {time.perf_counter()-t0:.1f}s",flush=True)
    try:
        # 24 broad candidates, then up to 24 local and 12 finer candidates.
        coarse=min(24,a.budget)
        evaluate(first_candidates(coarse))
        for count,scale in ((min(24,a.budget-coarse),.34),(a.budget-min(48,a.budget),.17)):
            if count<=0:continue
            parents=[r["config"] for r in sorted(all_r,key=search_key)[:min(5,len(all_r))]]
            proposals=[]
            while len(proposals)<count:
                c=perturb(parents[len(proposals)%len(parents)],rng,scale)
                if canonical(c) not in seen and all(canonical(c)!=canonical(x) for x in proposals):
                    proposals.append(c)
            evaluate(proposals)
    finally:
        if executor:executor.shutdown()
    assert len(all_r)==a.budget
    # Only candidates tied on the highest primary score require the delay tie-break.
    best_primary=max(r["primary_min_success_pct"] for r in all_r)
    ties=[r for r in all_r if r["primary_min_success_pct"]==best_primary]
    print(f"Checking delay margin for {len(ties)} primary-tied candidates...",flush=True)
    for r in ties:
        r["delay_margin_steps"]=delay_margin(r["candidate"],r["config"],nominal,a.out)
        print(r["candidate"],"delay margin",r["delay_margin_steps"],flush=True)
    selected=min(ties,key=final_key)
    v2["delay_margin_steps"]=delay_margin("V2_fixed",V2,nominal,a.out,"V2")
    # Sort by primary; only top-primary group is fully ranked by official tie-break.
    ranked=sorted(ties,key=final_key)+sorted([r for r in all_r if r["primary_min_success_pct"]!=best_primary],key=search_key)
    bench.write_csv(a.out/"training_ranked.csv",[flatten(r) for r in ranked])
    bench.write_json(a.out/"best_parameters.json",dict(selected=selected["config"],selected_candidate=selected["candidate"],
                      training_summary=selected,baseline_v2=v2,budget=a.budget,final_test_run=False,
                      delay_margin_note="-1 = at least one nominal start fails even at 0 delay; 16 = at least 80 ms"))
    bench.write_csv(a.out/"comparison_training.csv",[flatten(v2),flatten(selected)])
    # Re-run selected training grid (same parameter set, no extra candidate)
    # sequentially to save traces and avoid parallel timing interference.
    traces=a.out/"selected_traces";traces.mkdir()
    for name,row in (("V2",v2),("V3",selected)):
        make=factory(row["config"],name)
        for c in cases:
            m,tr=bench.run_episode(make,c,sim)
            bench.write_trace(traces/f"{name}__{c['case_id']}.csv",tr)
            append_csv(a.out/"comparison_training_cases.csv",[dict(controller=name,case_id=c["case_id"],condition=c["condition"],**m)])
    print("Selected:",selected["candidate"],selected["nominal_successes"],"/6 nominal,",selected["corner_successes"],"/6 corner",flush=True)
    print("No independent team test run; freeze with teammates before using it.",flush=True)


if __name__=="__main__":
    mp.freeze_support()
    main()
