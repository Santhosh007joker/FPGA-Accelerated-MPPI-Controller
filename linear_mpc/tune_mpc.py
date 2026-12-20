"""
tune_mpc.py - tuning functions for LinearMPC. needs simulator.py, cartpole.py,integrator.py
linear_mpc.py in the same folder.  Run the search with run_tuning.py.

"""
import json, os, time, inspect
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog
from cartpole import DEFAULT_PARAMS
from simulator import simulate, Disturbance
from linear_mpc import LinearMPC, linearise_upright, zoh

# ============================ EDIT ME ============================
DT, DUR, WIN = 0.005, 5.0, 1.0            #  5 s runs, success judged on the last 1 s
TH_TOL, X_TOL = 0.02, 0.05                #  |theta| < 0.02 rad and |x| < 0.05 m in that window
NOMINAL = dict(x_max=0.4, F_max=10.0, delay=1, push=0.0)   
CORNER = dict(x_max=0.3, F_max=6.0, delay=3, push=4.0)     # push: 50 ms pulse at t = 2 s, +x
TUNE_GRID = [(x0, th0) for th0 in (0.1, -0.1, 0.2, -0.2) for x0 in (-0.15, 0.15)]   # (P) (x0, theta0)
MIN_DELAY_MARGIN_STEPS = 9                #  required delay margin = 3x the corner delay (judgment)
MAX_NOMINAL_SAT = 0.05                    #  saturation fraction, judged at NOMINAL only
# A corner start is kept only if it is "rescuable with margin" (feasibility LP below):
FORCE_MARGIN, X_MARGIN, FEAS_HORIZON_S = 0.8, 0.03, 2.0     #  80% of F_max, 3 cm inside x_max, 2 s
R_FIXED = 0.1                             # only the ratio Q/R matters, so R is fixed
LOG_DEFAULT = "tune_log.jsonl"
# =================================================================

_HAS_STOP = "stop_on_rail" in inspect.signature(simulate).parameters   # patched simulator?


def params_for(setting):
    return dict(DEFAULT_PARAMS, x_max=setting["x_max"], F_max=setting["F_max"])


# ---------- which starts are fair to ask for (controller-independent) ----------
def feasible_with_margin(x0, th0, x_max, F_max):
    """LP on the linearised model: is there ANY force sequence with |u| <= FORCE_MARGIN*F_max that keeps
    |x| <= x_max - X_MARGIN and brings the state into a small box near the origin within FEAS_HORIZON_S
    (no delay, no push)?  If not, no controller can be asked to pass that start."""
    Nh = int(round(FEAS_HORIZON_S / DT))
    Ac, Bc = linearise_upright(DEFAULT_PARAMS)
    Ad, Bd = zoh(Ac, Bc, DT)
    resp = np.zeros((Nh + 1, 4)); free = np.zeros((Nh + 1, 4))
    v, s = Bd.copy(), np.array([x0, 0.0, th0, 0.0])
    for k in range(Nh + 1):
        resp[k], free[k] = v, s              # resp[k] = Ad^k Bd,  free[k] = Ad^k s0
        v, s = Ad @ v, Ad @ s
    G = np.tril(toeplitz(resp[:Nh, 0]))      # cart position over the horizon = free + G u
    xl = x_max - X_MARGIN
    AN = np.column_stack([resp[Nh - 1 - j] for j in range(Nh)])   # final state = free[Nh] + AN u
    box = np.array([0.02, 0.05, 0.005, 0.05])
    A_ub = np.vstack([G, -G, AN, -AN])
    b_ub = np.concatenate([xl - free[1:, 0], xl + free[1:, 0], box - free[Nh], box + free[Nh]])
    lim = FORCE_MARGIN * F_max
    r = linprog(np.zeros(Nh), A_ub=A_ub, b_ub=b_ub, bounds=[(-lim, lim)] * Nh, method="highs")
    return r.status == 0


_STARTS = {}
def starts(name):
    """Tuning starts for 'nominal' or 'corner' (corner keeps only rescuable ones)."""
    if name not in _STARTS:
        st = NOMINAL if name == "nominal" else CORNER
        _STARTS[name] = [s for s in TUNE_GRID if feasible_with_margin(s[0], s[1], st["x_max"], st["F_max"])]
    return _STARTS[name]


# ---------- one run, one setting, one candidate ----------
def run_episode(ctrl, P, x0, th0, delay, push):
    d = Disturbance(t_push=2.0, magnitude=push, width=0.05) if push > 0 else None
    kw = {"stop_on_rail": True} if _HAS_STOP else {}
    t, X, F, info = simulate(np.array([x0, 0, th0, 0.]), ctrl, P, DUR, delay_steps=delay, disturbance=d, **kw)
    contact = info["contact_time"] is not None
    raw = np.asarray(info["raw_cmds"])
    n = len(raw) if not contact else max(2, int(round(info["contact_time"] / DT)))
    raw, Xv = raw[:n], X[:n + 1]             # saturation / chatter / settling use pre-contact data only
    w = X[-int(WIN / DT):]
    ok = (not contact) and np.abs(w[:, 2]).max() < TH_TOL and np.abs(w[:, 0]).max() < X_TOL
    bad = np.where(np.abs(X[:, 2]) >= TH_TOL)[0]
    settle = (bad[-1] + 1) * DT if len(bad) else 0.0
    return dict(ok=bool(ok), contact=bool(contact), settle=float(settle if ok else DUR),
                peak_x=float(np.abs(Xv[:, 0]).max()),
                sat=float(np.mean(np.abs(raw) >= P["F_max"] - 1e-6)),    # >=, not >
                chatter=float(np.mean(np.abs(np.diff(raw)))))


def run_setting(cand, name, delay=None):
    st = NOMINAL if name == "nominal" else CORNER
    P = params_for(st)
    ctrl = LinearMPC(P, N=cand["N"], Q=cand["Q"], R=R_FIXED, rho=cand["rho"])
    dl = st["delay"] if delay is None else delay
    rows = [run_episode(ctrl, P, x0, th0, dl, st["push"]) for x0, th0 in starts(name)]
    f = lambda k: np.array([r[k] for r in rows], float)
    return dict(n=len(rows), success=float(f("ok").mean()), settle=float(f("settle").mean()),
                peak_x=float(f("peak_x").max()), sat=float(f("sat").mean()), chatter=float(f("chatter").mean()),
                contacts=int(f("contact").sum()), solver_fails=ctrl.n_fail)


def cand_id(c):
    return (tuple(round(float(q), 6) for q in c["Q"]), int(c["N"]), float(c["rho"]))


def evaluate(cand, tag="", log=LOG_DEFAULT):
    """Score one candidate at NOMINAL and CORNER (+ a pass/fail check at the required delay), log it."""
    t0 = time.perf_counter()
    nom, cor = run_setting(cand, "nominal"), run_setting(cand, "corner")
    at_min = run_setting(cand, "nominal", delay=MIN_DELAY_MARGIN_STEPS)["success"] == 1.0
    rec = dict(tag=tag, cand=dict(Q=[float(q) for q in cand["Q"]], N=int(cand["N"]), rho=float(cand["rho"])),
               nominal=nom, corner=cor, primary=min(nom["success"], cor["success"]),
               ok_at_min_delay=bool(at_min), sat_ok=bool(nom["sat"] <= MAX_NOMINAL_SAT),
               secs=time.perf_counter() - t0)
    with open(log, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def delay_margin(cand, max_delay=16):
    """Largest delay (steps) such that every delay up to it gives 100% success (nominal, tuning starts)."""
    best = -1
    for d in range(max_delay + 1):
        if run_setting(cand, "nominal", delay=d)["success"] == 1.0:
            best = d
        else:
            break
    return best


def load_log(log=LOG_DEFAULT):
    return [json.loads(l) for l in open(log)] if os.path.exists(log) else []


def key(rec):
    """Lower is better: success first, then delay requirement, then saturation, then speed."""
    return (-rec["primary"], 0 if rec["ok_at_min_delay"] else 1, 0 if rec["sat_ok"] else 1,
            rec["nominal"]["settle"] + rec["corner"]["settle"])


def select_final(recs, shortlist=3):
    """Top `shortlist` distinct-Q candidates by key; exact delay margin for each; pick the first one in key
    order that meets MIN_DELAY_MARGIN_STEPS (else the one with the largest margin)."""
    seen, short = [], []
    for r in sorted(recs, key=key):
        q = tuple(r["cand"]["Q"])
        if q not in seen:
            seen.append(q); short.append(r)
        if len(short) == shortlist:
            break
    rows = []
    for r in short:
        dm = delay_margin(r["cand"])
        rows.append((r, dm))
    ok = [x for x in rows if x[1] >= MIN_DELAY_MARGIN_STEPS]
    chosen = ok[0] if ok else max(rows, key=lambda x: x[1])
    return chosen[0], chosen[1], rows, bool(ok)


def show(rec):
    c, n, k = rec["cand"], rec["nominal"], rec["corner"]
    print(f"{rec['tag']:12s} Q={tuple(round(q, 3) for q in c['Q'])} N={c['N']} rho={c['rho']:.0e} | "
          f"nominal {n['success']:.2f} settle={n['settle']:.2f}s sat={n['sat']:.3f} | "
          f"corner {k['success']:.2f} (n={k['n']}) settle={k['settle']:.2f}s | "
          f"delay{MIN_DELAY_MARGIN_STEPS} ok={rec['ok_at_min_delay']} | {rec['secs']:.1f}s", flush=True)
