"""
run_tuning.py - simple search for LinearMPC settings, using tune_mpc.py.

  python run_tuning.py                      # default budget 40 candidates
  python run_tuning.py --budget 60
  python run_tuning.py --seconds 240        # stop after ~240 s of work; run again to continue
  python run_tuning.py --start 3,0.3,150,0.5 --start 1,0.1,50,1     # extra starting points

It is RESUMABLE: every candidate is appended to the log (default tune_log.jsonl) and anything already
in the log is skipped, so you can stop and re-run.  Delete the log to start from scratch.
Search: a few starting points -> one-at-a-time multipliers on each Q entry around the current best
(coarse, then finer) -> horizon N and rail penalty rho.  Finally the shortlist is checked for delay margin.
"""
import argparse, json, time, hashlib, os
import tune_mpc as T

DEFAULT_STARTS = {"baseline": (1, 0.1, 50, 1), "middle": (2, 0.2, 100, 0.5),
                  "aggressive": (4, 0.4, 200, 0.25), "conservative": (1, 0.1, 25, 2)}
MULT_SCHEDULE = [(0.5, 2.0), (0.5, 2.0), (0.7, 1.43), (0.7, 1.43)]    # coarse, coarse, finer, finer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=40, help="max candidates in the log")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this much wall time")
    ap.add_argument("--log", default=T.LOG_DEFAULT)
    ap.add_argument("--start", action="append", default=[], help="extra start 'q_x,q_xd,q_th,q_thd'")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--rho", type=float, default=1e4)
    ap.add_argument("--out", default="linear_mpc_tuned.json")
    a = ap.parse_args()
    t_start = time.perf_counter()
    recs = T.load_log(a.log)
    done = {T.cand_id(r["cand"]) for r in recs}

    def out_of_budget():
        return len(recs) >= a.budget or (a.seconds is not None and time.perf_counter() - t_start > a.seconds)

    def try_cand(Q, tag, N=a.N, rho=a.rho):
        cand = dict(Q=tuple(round(float(q), 4) for q in Q), N=N, rho=rho)
        if T.cand_id(cand) in done or out_of_budget():
            return False
        rec = T.evaluate(cand, tag, a.log); recs.append(rec); done.add(T.cand_id(cand)); T.show(rec)
        return True

    print(f"tuning starts: nominal {len(T.starts('nominal'))}, corner {len(T.starts('corner'))} "
          f"(corner starts failing the feasibility check are dropped); {len(recs)} candidates already logged")
    starts = dict(DEFAULT_STARTS)
    for i, s in enumerate(a.start):
        starts[f"user{i+1}"] = tuple(float(v) for v in s.split(","))
    for tag, Q in starts.items():
        try_cand(Q, tag)

    for rnd, ms in enumerate(MULT_SCHEDULE, 1):          # coordinate search around the current best
        if out_of_budget(): break
        before = min(recs, key=T.key)
        Q0 = before["cand"]["Q"]
        for i, nm in enumerate(("q_x", "q_xd", "q_th", "q_thd")):
            for m in ms:
                q = list(Q0); q[i] *= m
                try_cand(q, f"r{rnd}_{nm}x{m}", N=before["cand"]["N"], rho=before["cand"]["rho"])
        if T.key(min(recs, key=T.key)) >= T.key(before):
            print(f"round {rnd}: no improvement")
    if not out_of_budget():                               # horizon and rail penalty around the best
        b = min(recs, key=T.key)["cand"]
        for N, rho in ((10, b["rho"]), (40, b["rho"]), (b["N"], 1e2), (b["N"], 1e6)):
            try_cand(b["Q"], f"N{N}/rho{rho:.0e}", N=N, rho=rho)

    print(f"\n{len(recs)} candidates logged. Selecting among the top 3 by delay margin ...", flush=True)
    rec, dm, rows, met = T.select_final(recs)
    for r, d in rows:
        print(f"  shortlist Q={tuple(round(q,3) for q in r['cand']['Q'])} settle_nominal={r['nominal']['settle']:.3f}s "
              f"delay margin={d} steps ({5*d} ms)")
    print("\nCHOSEN:", rec["cand"], f"| delay margin {dm} steps ({5*dm} ms)",
          "" if met else f"| WARNING: no shortlisted candidate meets {T.MIN_DELAY_MARGIN_STEPS} steps")
    hashes = {f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:12]
              for f in ("simulator.py", "cartpole.py", "integrator.py", "linear_mpc.py", "tune_mpc.py") if os.path.exists(f)}
    json.dump(dict(controller="LinearMPC (OSQP)", params=dict(rec["cand"], R=T.R_FIXED, dt=T.DT),
                   nominal=T.NOMINAL, corner=T.CORNER, delay_margin_steps=dm, meets_delay_requirement=met,
                   candidates_evaluated=len(recs), stop_on_rail_in_simulator=T._HAS_STOP,
                   test_set="NOT RUN", file_hashes_sha256_12=hashes), open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
