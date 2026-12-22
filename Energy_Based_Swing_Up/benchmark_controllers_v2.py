"""Common cart-pole controller evaluation, aligned with tuning_protocol.md.

Place beside cartpole.py, integrator.py, controllers.py and the team's latest
simulator.py. The optional companion simulator_stop_on_rail.py is a copy of
the supplied simulator with opt-in first-contact termination.

Examples (Windows):
  py benchmark_controllers_v2.py --quick --out smoke
  py benchmark_controllers_v2.py --task B --controllers energy --out energy_pilot
  py benchmark_controllers_v2.py --task B --controllers energy --suite all --out energy_stress
  py benchmark_controllers_v2.py --task A --controllers lqr linear_mpc --out balance_pilot
  py benchmark_controllers_v2.py --stage test --confirm-frozen --out final_benchmark

Optional --simulator simulator chooses the official shared simulator; it must
support stop_on_rail=True. The companion is the default. Use the same
simulator and source hashes across the whole team.

MPPI/custom: --extra mppi=module:make_controller
The factory accepts (params, dt), returns reset(x0)/act(y), and must freeze
its own model parameters and stochastic RNG settings. Extras run both tasks.

This is an EVALUATION script, not a tuner. Pilot = the protocol's tuning grid;
test = separate deterministic random starts. Run test only once after the
whole team freezes parameters. Quick mode is a pilot-only integration check.
"""
import argparse
import csv
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import platform
import random
import sys
import time
import traceback

import numpy as np
import scipy
from scipy.linalg import expm, toeplitz
from scipy.optimize import linprog

from cartpole import DEFAULT_PARAMS, plant

DT = 0.005
TEST_SEED = 2026122299
PILOT_SEED = 2026122202
TASKS = {
    "A": dict(duration_s=5., dwell_s=1., angle_tol=.02, x_tol=.05),
    "B": dict(duration_s=10., dwell_s=2., angle_tol=.05, x_tol=.10),
}
# Report strict velocity-aware success separately; not part of the current protocol.
VEL_TOL, OMEGA_TOL = .1, .2
RAILS = (.50, .40, .35, .30, .25)
DELAYS = tuple(range(17))
SUITES = ("core", "rail", "force", "disturbance", "delay")
LQR_DEFAULT = dict(Q=[30., 2., 100., 3.], R=.1)
ENERGY_V2 = dict(Q=[53.994962, 1.662142, 100., 2.560198], R=.087483,
                 k_energy=3.5326, k_position=54.184228, k_velocity=1.865014,
                 acceleration_max=5.476585, catch_angle=.39738, catch_speed=3.627307)
ENERGY_KEYS = ("k_energy", "k_position", "k_velocity", "acceleration_max",
               "catch_angle", "catch_speed")


def wrap(theta):
    return (theta + np.pi) % (2*np.pi) - np.pi


def read_config(path, default, wrapper):
    if path is None:
        return dict(default)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(data.get(wrapper, data))


def weights(c):
    q, r = np.asarray(c["Q"], dtype=float), float(c["R"])
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.any(q < 0) or not np.isfinite(r) or r <= 0:
        raise ValueError("Q must be four finite nonnegative diagonal entries and R > 0")
    return q, r


def build_factories(args):
    factories, configs, tasks = {}, {}, {}
    if "lqr" in args.controllers or "energy" in args.controllers:
        from controllers import LQRController, EnergySwingUpController
    if "lqr" in args.controllers:
        q, r = weights(read_config(args.lqr_params, LQR_DEFAULT, "selected"))
        factories["lqr"] = lambda p, dt: LQRController(p, dt=dt, Q=np.diag(q), R=r)
        configs["lqr"] = dict(Q=q.tolist(), R=r, baseline="project_default" if not args.lqr_params else "provided")
        tasks["lqr"] = {"A"}
    if "energy" in args.controllers:
        c = read_config(args.energy_params, ENERGY_V2, "selected")
        qe, re = weights(c)
        gains = {k: float(c[k]) for k in ENERGY_KEYS}
        if not all(np.isfinite(v) for v in gains.values()):
            raise ValueError("Nonfinite energy controller gains")
        def make_energy(p, dt):
            h = EnergySwingUpController(p, dt=dt, **gains)
            h.lqr = LQRController(p, dt=dt, Q=np.diag(qe), R=re)
            return h
        factories["energy"] = make_energy
        configs["energy"] = dict(Q=qe.tolist(), R=re, **gains, baseline="V2_refine_017" if not args.energy_params else "provided")
        tasks["energy"] = {"B"}
    if "linear_mpc" in args.controllers:
        from linear_mpc import LinearMPC
        c = read_config(args.mpc_params, {}, "params")
        qm, rm = weights(c)
        n, rho = int(c["N"]), float(c["rho"])
        if n <= 0 or not np.isfinite(rho) or rho < 0 or not np.isclose(float(c.get("dt", DT)), DT):
            raise ValueError("Invalid MPC N, rho or dt")
        factories["linear_mpc"] = lambda p, dt: LinearMPC(p, N=n, Q=qm.tolist(), R=rm, rho=rho)
        configs["linear_mpc"] = dict(Q=qm.tolist(), R=rm, N=n, rho=rho)
        tasks["linear_mpc"] = {"A"}
    for spec in args.extra:
        name, entry = spec.split("=", 1)
        mod, attr = entry.split(":", 1)
        if not name.isidentifier() or name in factories or name in ("lqr", "energy", "linear_mpc"):
            raise ValueError(f"Invalid or duplicate extra controller: {name}")
        factories[name] = getattr(importlib.import_module(mod), attr)
        configs[name] = dict(factory=entry, note="Record external frozen gains, RNG and any MPPI K/H separately")
        tasks[name] = {"A", "B"}
    if not factories:
        raise ValueError("Select at least one controller")
    return factories, configs, tasks


def linear_model():
    # Numerical Jacobian of the shared continuous plant, then exact ZOH.
    x = np.zeros(4)
    e = 1e-5
    ac = np.column_stack([(plant(x+e*d, 0., DEFAULT_PARAMS)-plant(x-e*d, 0., DEFAULT_PARAMS))/(2*e)
                          for d in np.eye(4)])
    bc = (plant(x, e, DEFAULT_PARAMS)-plant(x, -e, DEFAULT_PARAMS))/(2*e)
    aug = np.zeros((5, 5))
    aug[:4, :4], aug[:4, 4] = ac, bc
    z = expm(aug*DT)
    return z[:4, :4], z[:4, 4]


def feasible_corner(x0, ad, bd):
    """Task A screening, matching teammate's linear LP design, no push/delay.
    This is a shared linear-model screen, NOT proof of nonlinear infeasibility.
    """
    n = int(round(2./DT))
    resp = np.empty((n, 4))
    free = np.empty((n+1, 4))
    free[0] = x0
    vec = bd.copy()
    for k in range(n):
        resp[k], free[k+1] = vec, ad @ free[k]
        vec = ad @ vec
    g = np.tril(toeplitz(resp[:, 0]))
    an = resp[::-1].T
    # Same terminal box as tune_mpc.py: x, v, angle, omega.
    box = np.array([.02, .05, .005, .05])
    a = np.vstack([g, -g, an, -an])
    b = np.concatenate([.27-free[1:, 0], .27+free[1:, 0],
                        box-free[-1], box+free[-1]])
    sol = linprog(np.zeros(n), A_ub=a, b_ub=b, bounds=[(-4.8, 4.8)]*n, method="highs")
    if sol.status not in (0, 2):
        raise RuntimeError(f"Feasibility LP failed: {sol.message}")
    return sol.status == 0


def starts_for(stage, seed, n_test, quick):
    starts = {"A": [], "B": []}
    if stage == "pilot":
        starts["A"] = [[x, 0., a, 0.] for a in (.1, -.1, .2, -.2) for x in (-.15, .15)]
        starts["B"] = [[x, 0., np.pi+d, 0.] for d in (-.05, .05) for x in (-.2, 0., .2)]
        if quick:
            starts = {k: [v[0], v[-1]] for k, v in starts.items()}
    else:
        # Independent near-upright and near-hanging at-rest starts inside the
        # protocol's position/angle envelopes. Same starts in every regime.
        rng = np.random.default_rng(seed)
        for _ in range(n_test):
            x = float(rng.uniform(-.15, .15))
            a = float(rng.choice([-1, 1])*rng.uniform(.05, .20))
            starts["A"].append([x, 0., a, 0.])
            starts["B"].append([float(rng.uniform(-.2, .2)), 0.,
                                float(np.pi+rng.uniform(-.05, .05)), 0.])
    return starts


def make_scenarios(stage, seed, n_test, quick, suite, task_selection):
    starts = starts_for(stage, seed, n_test, quick)
    selected = tuple(TASKS) if task_selection == "both" else (task_selection,)
    groups = SUITES if suite == "all" else (suite,)
    cases, screens = [], []
    ad = bd = None
    if "A" in selected and "core" in groups:
        ad, bd = linear_model()
    def add(task, group, condition, rail=.4, force=10., delay=1, push=0., push_time=2.):
        for i, s in enumerate(starts[task]):
            sid = f"{task}_{stage}_{i:03d}"
            if task == "A" and group == "core" and condition == "corner":
                keep = feasible_corner(np.array(s), ad, bd)
                screens.append(dict(start_id=sid, x0=s, included_in_corner=keep))
                if not keep:
                    continue
            # Shared seed per start, even across regimes and controllers.
            trial_seed = int(np.random.SeedSequence([seed, 0 if task=="A" else 1, i]).generate_state(1)[0])
            cases.append(dict(case_id=f"{group}__{condition}__{sid}", suite=group,
                              condition=condition, task=task, start_id=sid, x0=s,
                              rail_m=float(rail), F_max_N=float(force), delay_steps=delay,
                              push_N=float(push), push_time_s=push_time, push_width_s=.05,
                              seed=trial_seed, **TASKS[task]))
    for task in selected:
        if "core" in groups:
            add(task, "core", "nominal")
            add(task, "core", "corner", rail=.3, force=6., delay=3, push=4.)
        if "rail" in groups:
            for rail in ((.4, .25) if quick else RAILS):
                add(task, "rail", f"rail_{rail:.2f}m", rail=rail)
        if "force" in groups:
            for force in ((10., 6.) if quick else (10., 8., 6.)):
                add(task, "force", f"force_{force:.0f}N", force=force)
        if "disturbance" in groups:
            add(task, "disturbance", "no_push")
            # Same fixed-time pulse as protocol, plus opposite direction.
            for push in (4., -4.):
                add(task, "disturbance", f"push_{push:+.0f}N_at_2s", push=push)
            if task == "B":
                # Early fixed-time push is diagnostic, not guaranteed to be mid-swing.
                add(task, "disturbance", "push_+4N_at_1s", push=4., push_time=1.)
        if "delay" in groups:
            for d in ((0, 3, 9, 16) if quick else DELAYS):
                add(task, "delay", f"delay_{d:02d}_steps", delay=d)
    return cases, screens


class TimedController:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.latency = []
        self.modes = []
    def reset(self, x0):
        self.latency.clear()
        self.modes.clear()
        self.ctrl.reset(x0)
    def act(self, y):
        start = time.perf_counter_ns()
        u = self.ctrl.act(y)
        self.latency.append((time.perf_counter_ns()-start)/1000.)
        u = float(np.asarray(u))
        if not np.isfinite(u):
            raise FloatingPointError("Nonfinite controller command")
        if hasattr(self.ctrl, "mode_history") and self.ctrl.mode_history:
            self.modes.append(str(self.ctrl.mode_history[-1]))
        else:
            self.modes.append("")
        return u


def permanent_entry(t, good):
    bad = np.flatnonzero(~good)
    j = int(bad[-1]+1) if len(bad) else 0
    return float(t[j]) if j < len(t) else None


def run_episode(factory, c, sim):
    p = dict(DEFAULT_PARAMS, x_max=c["rail_m"], F_max=c["F_max_N"])
    # Global RNG seed for controllers using legacy random APIs. Factories using
    # default_rng() must freeze their own seed; shared simulator gets seed below.
    np.random.seed(c["seed"])
    random.seed(c["seed"])
    ctrl = factory(dict(p), DT)
    timed = TimedController(ctrl)
    disturbance = sim.Disturbance(t_push=c["push_time_s"], magnitude=c["push_N"],
                                  width=c["push_width_s"], seed=c["seed"]) if c["push_N"] else None
    t, x, u, info = sim.simulate(np.array(c["x0"]), timed, p, c["duration_s"], dt=DT,
                               delay_steps=c["delay_steps"], disturbance=disturbance,
                               seed=c["seed"], stop_on_rail=True)
    t, x, u = np.asarray(t), np.asarray(x), np.asarray(u)
    raw = np.asarray(info["raw_cmds"])
    lat = np.asarray(timed.latency)
    if not (len(t)==len(x)==len(u)+1 and len(u)==len(raw)==len(lat)):
        raise RuntimeError("Simulator returned inconsistent lengths; verify stop_on_rail patch")
    if not len(u) or not all(np.all(np.isfinite(a)) for a in (t,x,u,raw,lat)):
        raise FloatingPointError("Empty/nonfinite trajectory")
    contact = info["contact_time"] is not None
    if contact and not np.isclose(t[-1], info["contact_time"]):
        raise RuntimeError("Simulator did not terminate on first contact")
    if not contact and not np.isclose(t[-1], c["duration_s"]):
        raise RuntimeError("Simulator ended unexpectedly")
    th = wrap(x[:, 2])
    angle_good = np.abs(th) < c["angle_tol"]
    position_good = np.abs(x[:, 0]) < c["x_tol"]
    state_good = angle_good & position_good
    strict_good = state_good & (np.abs(x[:, 1]) < VEL_TOL) & (np.abs(x[:, 3]) < OMEGA_TOL)
    angle_time = permanent_entry(t, angle_good)
    state_time = permanent_entry(t, state_good)
    strict_time = permanent_entry(t, strict_good)
    success = bool(not contact and state_time is not None and t[-1]-state_time >= c["dwell_s"]-1e-9)
    strict = bool(not contact and strict_time is not None and t[-1]-strict_time >= c["dwell_s"]-1e-9)
    peak_x = float(np.max(np.abs(x[:,0])))
    push_idx = int(round(c["push_time_s"]/DT))
    mode = timed.modes[push_idx] if c["push_N"] and push_idx < len(timed.modes) else ""
    # Recovery from the push end, using actual terminal full position+angle settling.
    push_end = c["push_time_s"]+c["push_width_s"]
    recovery = (max(0.,state_time-push_end) if success and c["push_N"] and t[-1]>=push_end else "")
    m = dict(status="success" if success else ("rail_contact" if contact else "not_settled"),
             success=success, strict_velocity_success=strict,
             settling_time_s=state_time if success else "",
             angle_only_time_s=angle_time if success else "",
             post_push_recovery_s=recovery, mode_at_push=mode,
             rail_contact=contact, contact_time_s=float(info["contact_time"]) if contact else "",
             elapsed_sim_s=float(t[-1]), peak_cart_m=peak_x,
             peak_rail_fraction=peak_x/p["x_max"],
             min_rail_clearance_m=max(0.,p["x_max"]-peak_x),
             final_angle_rad=float(th[-1]),
             rms_motor_force_N=float(np.sqrt(np.mean(u*u))),
             peak_motor_force_N=float(np.max(np.abs(u))),
             motor_at_limit_pct=float(100*np.mean(np.abs(u)>=p["F_max"]-1e-6)),
             raw_command_at_limit_pct=float(100*np.mean(np.abs(raw)>=p["F_max"]-1e-6)),
             raw_command_over_limit_pct=float(100*np.mean(np.abs(raw)>p["F_max"]+1e-6)),
             mean_motor_change_N=float(np.mean(np.abs(np.diff(u)))) if len(u)>1 else 0.,
             act_calls=len(lat), act_mean_us=float(np.mean(lat)), act_p95_us=float(np.percentile(lat,95)),
             act_p99_us=float(np.percentile(lat,99)), act_max_us=float(np.max(lat)),
             act_jitter_std_us=float(np.std(lat)),
             act_deadline_miss_pct=float(100*np.mean(lat>DT*1e6)),
             solver_failures=int(ctrl.n_fail) if hasattr(ctrl,"n_fail") else "", error="")
    return m, (t,x,u,raw,np.array(timed.modes),lat)


METRICS = ("status","success","strict_velocity_success","settling_time_s","angle_only_time_s",
           "post_push_recovery_s","mode_at_push","rail_contact","contact_time_s","elapsed_sim_s",
           "peak_cart_m","peak_rail_fraction","min_rail_clearance_m","final_angle_rad",
           "rms_motor_force_N","peak_motor_force_N","motor_at_limit_pct","raw_command_at_limit_pct",
           "raw_command_over_limit_pct","mean_motor_change_N","act_calls","act_mean_us",
           "act_p95_us","act_p99_us","act_max_us","act_jitter_std_us","act_deadline_miss_pct",
           "solver_failures","error")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def write_trace(path, trace):
    t,x,u,raw,modes,lat = trace
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["t_s","x_m","v_m_s","theta_rad","wrapped_angle_rad","omega_rad_s",
                    "motor_force_N","raw_command_N","mode","act_us"])
        for k,s in enumerate(x):
            w.writerow([t[k],s[0],s[1],s[2],wrap(s[2]),s[3],
                        u[k] if k<len(u) else "",raw[k] if k<len(u) else "",
                        modes[k] if k<len(u) else "",lat[k] if k<len(u) else ""])


def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["controller"],r["task"],r["suite"],r["condition"]),[]).append(r)
    result=[]
    for (name,task,suite,condition),rs in groups.items():
        valid=[r for r in rs if r["status"]!="error"]
        wins=[r for r in valid if r["success"]]
        def mean(key, data=valid):
            vals=[r[key] for r in data if r[key]!=""]
            return float(np.mean(vals)) if vals else ""
        def extreme(key,fn):
            vals=[r[key] for r in valid if r[key]!=""]
            return float(fn(vals)) if vals else ""
        calls=sum(r["act_calls"] for r in valid)
        contacts=sum(r["rail_contact"] for r in valid)
        result.append(dict(controller=name,task=task,suite=suite,condition=condition,
                           cases=len(rs),errors=len(rs)-len(valid),safe_successes=len(wins),
                           success_pct=100*len(wins)/len(rs),
                           strict_velocity_success_pct=100*sum(r["strict_velocity_success"] for r in valid)/len(rs),
                           rail_contacts=contacts,
                           rail_contact_pct_valid=100*contacts/len(valid) if valid else "",
                           mean_successful_settling_s=mean("settling_time_s",wins),
                           mean_successful_angle_time_s=mean("angle_only_time_s",wins),
                           mean_successful_post_push_recovery_s=mean("post_push_recovery_s",wins),
                           max_peak_cart_m=extreme("peak_cart_m",max),
                           worst_rail_clearance_m=extreme("min_rail_clearance_m",min),
                           mean_motor_rms_N=mean("rms_motor_force_N"),
                           mean_motor_at_limit_pct=mean("motor_at_limit_pct"),
                           mean_raw_at_limit_pct=mean("raw_command_at_limit_pct"),
                           mean_raw_over_limit_pct=mean("raw_command_over_limit_pct"),
                           mean_motor_change_N=mean("mean_motor_change_N"),
                           mean_act_us=sum(r["act_mean_us"]*r["act_calls"] for r in valid)/calls if calls else "",
                           mean_episode_p95_act_us=mean("act_p95_us"),
                           mean_episode_p99_act_us=mean("act_p99_us"),
                           worst_observed_act_us=extreme("act_max_us",max),
                           mean_episode_jitter_std_us=mean("act_jitter_std_us"),
                           act_deadline_miss_pct=sum(r["act_deadline_miss_pct"]*r["act_calls"] for r in valid)/calls if calls else ""))
    return result


def objectives(summ):
    groups={}
    for r in summ:
        if r["suite"]=="core":
            groups.setdefault((r["controller"],r["task"]),{})[r["condition"]]=r
    output=[]
    for (name,task),g in groups.items():
        n,c=g.get("nominal"),g.get("corner")
        output.append(dict(controller=name,task=task,
                           nominal_success_pct=n["success_pct"] if n else "",
                           corner_success_pct=c["success_pct"] if c else "",
                           min_success_pct=min(n["success_pct"],c["success_pct"]) if n and c else "",
                           nominal_cases=n["cases"] if n else 0,corner_cases=c["cases"] if c else 0,
                           nominal_mean_raw_at_limit_pct=n["mean_raw_at_limit_pct"] if n else "",
                           nominal_mean_motor_at_limit_pct=n["mean_motor_at_limit_pct"] if n else ""))
    return output


def margins(rows,quick):
    groups={}
    for r in rows:
        if r["suite"]=="delay":
            groups.setdefault((r["controller"],r["task"]),{}).setdefault(r["delay_steps"],[]).append(r)
    result=[]
    for (name,task),g in groups.items():
        best=-1
        for d in DELAYS:
            if d not in g or not all(r["success"] is True for r in g[d]):
                break
            best=d
        result.append(dict(controller=name,task=task,tested_steps=json.dumps(sorted(g)),
                           contiguous_pass_steps=best if not quick else "",
                           contiguous_pass_ms=best*DT*1000 if best>=0 and not quick else "",
                           passes_45ms_proposed_threshold=best>=9 if not quick else "",
                           reaches_80ms_test_ceiling=best==16 if not quick else "",
                           note="Sparse quick sweep: no contiguous margin" if quick else
                           ("At least 80 ms on tested starts" if best==16 else
                            ("Fails even at 0 ms" if best<0 else "Empirical margin on these starts"))))
    return result


def hashes(sim,configs):
    files=[Path(__file__),Path(sim.__file__),Path("cartpole.py"),Path("integrator.py"),
           Path("controllers.py"),Path("linear_mpc.py")]
    for c in configs.values():
        if "factory" in c:
            f=getattr(importlib.import_module(c["factory"].split(":")[0]),"__file__",None)
            if f:
                files.append(Path(f))
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task",choices=("A","B","both"),default="both")
    p.add_argument("--stage",choices=("pilot","test"),default="pilot")
    p.add_argument("--confirm-frozen",action="store_true")
    p.add_argument("--suite",choices=("all",*SUITES),default="core")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--test-seed",type=int,default=TEST_SEED)
    p.add_argument("--test-starts",type=int,default=12,help="Random at-rest starts per task in final test")
    p.add_argument("--controllers",nargs="*",choices=("lqr","energy","linear_mpc"),default=["lqr","energy"])
    p.add_argument("--simulator",default="simulator_stop_on_rail",help="Module name, no .py suffix")
    p.add_argument("--lqr-params",type=Path)
    p.add_argument("--energy-params",type=Path)
    p.add_argument("--mpc-params",type=Path,default=Path("linear_mpc_tuned.json"))
    p.add_argument("--extra",action="append",default=[],metavar="NAME=MODULE:FACTORY")
    p.add_argument("--out",type=Path,default=Path("benchmark_v2_results"))
    p.add_argument("--traces",action="store_true")
    a=p.parse_args()
    if a.stage=="test" and (not a.confirm_frozen or a.quick):
        p.error("Final test requires --confirm-frozen and cannot use --quick")
    if a.test_starts<1 or a.test_seed<0 or a.test_seed==PILOT_SEED:
        p.error("Positive test count and a nonnegative seed distinct from pilot required")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Output directory is not empty; use a new --out")
    try:
        sim=importlib.import_module(a.simulator)
        required={"delay_steps","disturbance","seed","stop_on_rail"}
        if not required.issubset(inspect.signature(sim.simulate).parameters):
            raise ValueError("Selected simulator lacks new API or stop_on_rail. Use supplied companion or align team's simulator first.")
        factories,configs,tasks=build_factories(a)
        requested=set(TASKS) if a.task=="both" else {a.task}
        applicable={k:v for k,v in factories.items() if tasks[k]&requested}
        if not applicable:
            raise ValueError("No selected controller is applicable to selected task")
        seed=PILOT_SEED if a.stage=="pilot" else a.test_seed
        cases,screens=make_scenarios(a.stage,seed,a.test_starts,a.quick,a.suite,a.task)
    except (ImportError,AttributeError,ValueError,TypeError,KeyError,OSError,RuntimeError) as e:
        p.error(str(e))
    a.out.mkdir(parents=True,exist_ok=True)
    if a.traces:
        (a.out/"traces").mkdir()
    write_json(a.out/"scenarios.json",cases)
    write_json(a.out/"corner_feasibility.json",screens)
    write_json(a.out/"benchmark_settings.json",dict(
        stage=a.stage,quick=a.quick,seed=seed,test_starts=a.test_starts,suite=a.suite,
        dt_s=DT,task_rules=TASKS,strict_diagnostic_velocity_tolerances=[VEL_TOL,OMEGA_TOL],
        nominal=dict(rail_m=.4,F_max_N=10,delay_steps=1,push_N=0),
        corner=dict(rail_m=.3,F_max_N=6,delay_steps=3,push_N=4,push_time_s=2,push_width_s=.05),
        corner_feasibility="Task A only; linearized model, 2s, 80% force, 3cm margin, no delay/push; not a nonlinear impossibility proof",
        task_b_corner_note="Provisional according to team protocol; validate feasibility before final comparison",
        simulator_module=a.simulator,rail_policy="stop on first sampled contact",
        saturation="At-limit threshold F_max-1e-6; report motor, raw-at-limit and raw-over-limit separately",
        timing="wall-clock act() only; same computer and software required; not measured hardware latency",
        controller_configs={k:configs[k] for k in applicable},plant_params=DEFAULT_PARAMS,
        sensor_defaults=dict(enc_cpr=DEFAULT_PARAMS.get("enc_cpr",4000),enc_x_res=DEFAULT_PARAMS.get("enc_x_res",1e-4),
                             enc_x_noise=DEFAULT_PARAMS.get("enc_x_noise",0.),enc_th_noise=DEFAULT_PARAMS.get("enc_th_noise",0.)),
        source_sha256=hashes(sim,configs),scenarios_sha256=hashlib.sha256((a.out/"scenarios.json").read_bytes()).hexdigest(),
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        CPU=platform.processor(),note="Fixed controller evaluation only; pilot/quick are not final. No test retuning."))
    rows=[]
    base_fields=["controller",*([k for k in cases[0] if k!="x0"]),"initial_state","delay_ms"]
    with (a.out/"case_results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=base_fields+list(METRICS));w.writeheader()
        for name,factory in applicable.items():
            subset=[c for c in cases if c["task"] in tasks[name]]
            print(f"{name}: {len(subset)} cases ({a.stage}, {a.suite})",flush=True)
            for j,c in enumerate(subset,1):
                r=dict(controller=name,**{k:v for k,v in c.items() if k!="x0"},
                       initial_state=json.dumps(c["x0"]),delay_ms=c["delay_steps"]*DT*1000,
                       **{k:"" for k in METRICS})
                try:
                    m,trace=run_episode(factory,c,sim);r.update(m)
                    if a.traces:
                        write_trace(a.out/"traces"/f"{name}__{c['case_id']}.csv",trace)
                except Exception as e:
                    r.update({k:"" for k in METRICS})
                    r.update(status="error",success=False,error=f"{type(e).__name__}: {e}")
                    with (a.out/"errors.txt").open("a",encoding="utf-8") as err:
                        err.write(f"{name} {c['case_id']}\n{traceback.format_exc()}\n")
                    print(f"ERROR {name} {c['case_id']}: {e}",flush=True)
                w.writerow(r);f.flush();rows.append(r)
                if j%5==0 or j==len(subset):
                    print(f"  {j}/{len(subset)} {c['case_id']}: {r['status']}",flush=True)
    summ=summary(rows)
    write_csv(a.out/"summary.csv",summ)
    write_csv(a.out/"core_objectives.csv",objectives(summ))
    write_csv(a.out/"delay_margin.csv",margins(rows,a.quick))
    print(f"Results: {a.out.resolve()}")
    if a.stage=="pilot":
        print("PILOT only. Use a fresh final test after freezing every controller.")
    errors=sum(r["status"]=="error" for r in rows)
    if errors:
        print(f"WARNING {errors} errors recorded as failed attempts with missing physical metrics. Check errors.txt.")
    return int(bool(errors))


if __name__=="__main__":
    sys.exit(main())
