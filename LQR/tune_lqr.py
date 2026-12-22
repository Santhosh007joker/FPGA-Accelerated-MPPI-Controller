"""Standalone discrete LQR tuning for Task A with the team's new simulator.
The controller law and existing implementation are unchanged; tune only Q,R.
Run beside benchmark_controllers_v2.py, simulator_stop_on_rail.py, cartpole.py,
controllers.py and integrator.py.

  py tune_lqr.py --workers 4 --out tuning_results_lqr

Default 60 distinct candidates, all protocol nominal and screened corner
starts. Q_angle=100 to remove common Q/R scaling redundancy. Selection:
  1. Maximize min(nominal, corner) safe success rate.
  2. Prefer verified contiguous all-start delay margin >= 9 steps.
  3. Prefer nominal raw-command-at-limit fraction <=5%.
  4. Minimize mean full position+angle settling time, using 5 s for failures.
If no top-primary candidate meets a proposed threshold, the result is
identified as not meeting it, not presented as a passing result.
No independent test is run.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np

import benchmark_controllers_v2 as bench
import simulator_stop_on_rail as sim
from controllers import LQRController

BASE=dict(Q=[30.,2.,100.,3.],R=.1)
SEED=2026122304
BOUNDS=np.array([[.5,180.],[.15,15.],[.1,15.],[.015,1.5]])
# vector order Q_x,Q_v,Q_omega,R; Q_angle fixed at 100.
DELAY_TARGET=9

def vec(c):return np.array([c["Q"][0],c["Q"][1],c["Q"][3],c["R"]])
def conf(v):
    a=np.round(np.clip(v,BOUNDS[:,0],BOUNDS[:,1]),7)
    return dict(Q=[float(a[0]),float(a[1]),100.,float(a[2])],R=float(a[3]))
def key(c):return json.dumps(c,sort_keys=True)
def factory(c):
    return lambda p,dt:LQRController(p,dt=dt,Q=np.diag(c["Q"]),R=c["R"])

def initial(n):
    rng=np.random.default_rng(SEED)
    seeds=[
      [30,2,3,.1], [53.994962,1.662142,2.560198,.087483],
      [1,.1,1,.1], [5,.5,1,.1], [10,1,2,.15],
      [15,2,2,.3], [30,2,3,.3], [30,2,3,.5], [30,2,3,1.],
      [10,1,1,.5], [10,.5,.4,.15], [20,1,1,.15],
      [60,4,3,.15], [100,3,4,.3], [4,3,1,.4],
      [50,6,6,.5], [15,6,3,.6], [5,2,4,.2]]
    rows=[];seen=set()
    for s in seeds:
        c=conf(s)
        if key(c) not in seen:
            rows.append(c);seen.add(key(c))
    while len(rows)<n:
        c=conf(np.exp(rng.uniform(np.log(BOUNDS[:,0]),np.log(BOUNDS[:,1]))))
        if key(c) not in seen:rows.append(c);seen.add(key(c))
    return rows[:n]

def evaluate_cases(cid,c,cases):
    f=factory(c)
    rows=[]
    for s in cases:
        try:m,_=bench.run_episode(f,s,sim)
        except Exception as e:
            m={k:"" for k in bench.METRICS};m.update(status="error",success=False,rail_contact=False,error=f"{type(e).__name__}: {e}")
        rows.append(dict(candidate=cid,controller="lqr",**{k:v for k,v in s.items() if k!="x0"},
                         initial_state=json.dumps(s["x0"]),**m))
    return rows

def aggregate(cid,c,rows):
    n=[r for r in rows if r["condition"]=="nominal"]
    k=[r for r in rows if r["condition"]=="corner"]
    ns=sum(r["success"] is True for r in n);ks=sum(r["success"] is True for r in k)
    wins=[r for r in rows if r["success"] is True]
    vals=[r["raw_command_at_limit_pct"] for r in n if r["raw_command_at_limit_pct"]!=""]
    sat=float(np.mean(vals)) if vals else None
    return dict(candidate=cid,config=c,nominal_successes=ns,corner_successes=ks,
                nominal_cases=len(n),corner_cases=len(k),primary_min_success_pct=100*min(ns/len(n),ks/len(k)),
                total_successes=len(wins),rail_contacts=sum(r["rail_contact"] is True for r in rows),
                errors=sum(r["status"]=="error" for r in rows),nominal_saturation_pct=sat,
                nominal_sat_ok=bool(sat is not None and sat<=5),
                mean_settling_with_failure_penalty_s=float(np.mean([r["settling_time_s"] if r["success"] else r["duration_s"] for r in rows])),
                mean_successful_settling_s=float(np.mean([r["settling_time_s"] for r in wins])) if wins else None,
                delay_gate_checked=False,delay_gate_pass=None,exact_delay_margin_steps=None)

def core_task(t):
    cid,c,cases=t
    rows=evaluate_cases(cid,c,cases)
    return aggregate(cid,c,rows),rows

def delay_cases(nom,d):
    return [dict(s,condition=f"delay_{d:02d}",suite="delay",
                 case_id=f"delay_{d:02d}__{s['start_id']}",delay_steps=d) for s in nom]

def gate_task(t):
    """Test 9 first; failure there alone disproves >=9. If it passes, test
    0..8 to establish the true contiguous requirement. Log every episode."""
    r,nom=t
    rows=[]
    tested=[]
    for d in (9,*range(9)):
        trial=evaluate_cases(r["candidate"],r["config"],delay_cases(nom,d))
        rows.extend(trial);tested.append(d)
        if not all(x["success"] is True for x in trial):
            return r["candidate"],False,tested,rows
    return r["candidate"],True,tested,rows

def exact_margin(r,nom,out):
    best=-1
    for d in range(17):
        rows=evaluate_cases(r["candidate"],r["config"],delay_cases(nom,d))
        append_csv(out/"exact_delay_cases.csv",rows)
        if not all(x["success"] is True for x in rows):break
        best=d
    return best

def flatten(r):
    return dict(**{k:v for k,v in r.items() if k!="config"},parameters_json=json.dumps(r["config"],sort_keys=True))

def append_csv(path,rows):
    if not rows:return
    import csv
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if f.tell()==0:w.writeheader()
        w.writerows(rows)

def proposal_rank(r):
    # This guides search proposals only; not the official final selection.
    return (-r["primary_min_success_pct"],-r["total_successes"],
            not bool(r["delay_gate_pass"]),not r["nominal_sat_ok"],
            r["mean_settling_with_failure_penalty_s"])

def final_rank(r):
    return (-r["primary_min_success_pct"],not bool(r["delay_gate_pass"]),
            not r["nominal_sat_ok"],r["mean_settling_with_failure_penalty_s"],r["candidate"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--budget",type=int,default=60)
    p.add_argument("--out",type=Path,default=Path("tuning_results_lqr"))
    a=p.parse_args()
    if a.workers<1 or not 1<=a.budget<=60:p.error("workers >=1, budget 1..60")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):p.error("Choose a new output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    cases,screens=bench.make_scenarios("pilot",bench.PILOT_SEED,12,False,"core","A")
    nom=[c for c in cases if c["condition"]=="nominal"]
    corner=[c for c in cases if c["condition"]=="corner"]
    if not nom or not corner:raise RuntimeError("No feasible nominal/corner cases")
    bench.write_json(a.out/"training_scenarios.json",cases)
    bench.write_json(a.out/"corner_feasibility.json",screens)
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in
            ("tune_lqr.py","benchmark_controllers_v2.py","simulator_stop_on_rail.py","cartpole.py","controllers.py","integrator.py")}
    bench.write_json(a.out/"search_settings.json",dict(candidate_budget=a.budget,seed=SEED,nominal_cases=len(nom),
                     screened_corner_cases=len(corner),Q_angle_fixed=100,parameter_order=["Q_x","Q_v","Q_omega","R"],
                     parameter_bounds=BOUNDS.tolist(),delay_target_steps=DELAY_TARGET,saturation_limit_pct=5,
                     rank="min regime success, contiguous delay gate, nominal saturation gate, mean full-state settling (failure=5s)",
                     source_sha256=hashes,independent_test_run=False))
    print(f"Task A: {len(nom)} nominal, {len(corner)} screened corner starts. Budget {a.budget} candidates.",flush=True)
    rng=np.random.default_rng(SEED+1)
    seen=set();all_r=[];start=time.perf_counter()
    ex=ProcessPoolExecutor(max_workers=a.workers) if a.workers>1 else None
    def map_tasks(f,tasks):
        return ex.map(f,tasks) if ex else map(f,tasks)
    def evaluate(cs):
        tasks=[]
        for c in cs:
            cid=f"lqr_{len(seen)+1:03d}";seen.add(key(c));tasks.append((cid,c,cases))
        for r,rows in map_tasks(core_task,tasks):
            all_r.append(r);append_csv(a.out/"training_cases.csv",rows)
            append_csv(a.out/"candidate_log.csv",[flatten(r)])
            print(f"{r['candidate']}: {r['nominal_successes']}/{len(nom)} nominal {r['corner_successes']}/{len(corner)} corner sat={r['nominal_saturation_pct']} | {time.perf_counter()-start:.1f}s",flush=True)
    def check_gates(rows):
        todo=[r for r in rows if not r["delay_gate_checked"]]
        if not todo:return
        print("Checking 45 ms contiguous threshold for",len(todo),"candidates",flush=True)
        byid={r["candidate"]:r for r in todo}
        for cid,passed,tested,detail in map_tasks(gate_task,[(r,nom) for r in todo]):
            r=byid[cid];r["delay_gate_checked"]=True;r["delay_gate_pass"]=passed
            append_csv(a.out/"delay_gate_cases.csv",detail)
            append_csv(a.out/"delay_gate_log.csv",[dict(candidate=cid,passed=passed,tested_steps=json.dumps(tested))])
            print(cid,"45ms gate",passed,flush=True)
    try:
        coarse=min(24,a.budget);evaluate(initial(coarse))
        # Use real delay-gate checks on highest-primary candidates to guide
        # the remaining search. Every parameter set stays within the budget.
        for count,scale in ((min(24,a.budget-coarse),.38),(a.budget-min(48,a.budget),.20)):
            if count<=0:continue
            prim=max(r["primary_min_success_pct"] for r in all_r)
            top=[r for r in all_r if r["primary_min_success_pct"]==prim]
            check_gates(top)
            parents=[r["config"] for r in sorted(top,key=proposal_rank)[:min(6,len(top))]]
            gen=[];keys=set()
            while len(gen)<count:
                c=conf(vec(parents[len(gen)%len(parents)])*np.exp(rng.normal(0,scale,4)))
                k=key(c)
                if k not in seen and k not in keys:gen.append(c);keys.add(k)
            evaluate(gen)
        primary=max(r["primary_min_success_pct"] for r in all_r)
        ties=[r for r in all_r if r["primary_min_success_pct"]==primary]
        check_gates(ties)
    finally:
        if ex:ex.shutdown()
    best=min(ties,key=final_rank)
    baseline=all_r[0]
    assert baseline["config"]==BASE
    for r in (best,baseline):
        if r["exact_delay_margin_steps"] is None:
            r["exact_delay_margin_steps"]=exact_margin(r,nom,a.out)
        r["delay_gate_checked"]=True
        r["delay_gate_pass"]=r["exact_delay_margin_steps"]>=9
    ranked=sorted(ties,key=final_rank)+sorted([r for r in all_r if r["primary_min_success_pct"]!=primary],key=proposal_rank)
    bench.write_csv(a.out/"training_ranked.csv",[flatten(r) for r in ranked])
    bench.write_json(a.out/"best_parameters.json",dict(selected=best["config"],selected_candidate=best["candidate"],
                     training_summary=best,baseline=baseline,budget=a.budget,final_test_run=False,
                     delay_margin_note="-1 means some nominal start fails at zero delay; 16 means at least 80ms"))
    bench.write_csv(a.out/"comparison_training.csv",[dict(controller=name,**flatten(r)) for name,r in (("original_lqr",baseline),("tuned_lqr",best))])
    trace_dir=a.out/"selected_traces";trace_dir.mkdir()
    for name,r in (("original_lqr",baseline),("tuned_lqr",best)):
        f=factory(r["config"])
        for c in cases:
            m,tr=bench.run_episode(f,c,sim)
            bench.write_trace(trace_dir/f"{name}__{c['case_id']}.csv",tr)
            append_csv(a.out/"comparison_training_cases.csv",[dict(controller=name,case_id=c["case_id"],condition=c["condition"],**m)])
    print("WINNER",best["candidate"],best["config"],"min success",best["primary_min_success_pct"],"margin",best["exact_delay_margin_steps"],flush=True)

if __name__=="__main__":
    mp.freeze_support();main()
