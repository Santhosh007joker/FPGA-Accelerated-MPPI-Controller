"""Protocol-based MPPI tuning for Task A (balance and recovery).

Implements tuning_protocol.md: nominal and hard-corner regimes, the 8 tuning
starts with the corner feasibility filter, 5 s runs judged on the last 1 s, a
60-candidate budget, and the documented tie-breaker chain.

  python tune_mppi.py                 # run/continue the search
  python tune_mppi.py --budget 60
  python tune_mppi.py --stage-only A  # just the coarse stage

RESUMABLE: every candidate is appended to candidate_log.csv and candidates
already in the log are skipped, so the search can be stopped and restarted.
Tuning starts only -- the held-out test starts are never run here.
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'simulator'))

import numpy as np
from scipy.linalg import expm, toeplitz
from scipy.optimize import linprog

from cartpole import DEFAULT_PARAMS, plant
from simulator import simulate, Disturbance
from mppi import MPPI

DT, DUR, WIN = 0.005, 5.0, 1.0
OUTDIR = Path(__file__).resolve().parent / 'tuning_results_mppi'

NOMINAL = dict(x_max=0.40, F_max=10.0, delay=1, push=0.0)
CORNER = dict(x_max=0.30, F_max=6.0, delay=3, push=4.0)
STARTS = [(x, th) for th in (0.1, -0.1, 0.2, -0.2) for x in (-0.15, 0.15)]

SUCCESS_THETA, SUCCESS_X = 0.02, 0.05
DELAY_TARGET_STEPS = 9
SAT_LIMIT_PCT = 5.0
BUDGET = 60
SEED = 2026122701


# ---------------------------------------------------------------- feasibility
def _linearise_upright(params, eps=1e-6):
    """Numerical Jacobian of the simulator's own plant at the upright rest point."""
    x0, u0 = np.zeros(4), 0.0
    A = np.zeros((4, 4))
    for j in range(4):
        d = np.zeros(4); d[j] = eps
        A[:, j] = (plant(x0 + d, u0, params) - plant(x0 - d, u0, params)) / (2 * eps)
    B = ((plant(x0, u0 + eps, params) - plant(x0, u0 - eps, params)) / (2 * eps)).reshape(4, 1)
    return A, B


def _zoh(A, B, dt):
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def feasible(x0, th0, x_max, F_max, horizon_s=2.0):
    """A rescue exists using 80% of F_max, staying 3 cm inside the rail, within 2 s."""
    nh = int(round(horizon_s / DT))
    A, B = _linearise_upright(DEFAULT_PARAMS)
    ad, bd = _zoh(A, B, DT)
    resp = np.zeros((nh + 1, 4)); free = np.zeros((nh + 1, 4))
    v = bd.flatten().copy(); s = np.array([x0, 0.0, th0, 0.0])
    for k in range(nh + 1):
        resp[k], free[k] = v, s
        v, s = ad @ v, ad @ s
    G = np.tril(toeplitz(resp[:nh, 0]))
    AN = np.column_stack([resp[nh - 1 - j] for j in range(nh)])
    box = np.array([0.02, 0.05, 0.005, 0.05])
    A_ub = np.vstack([G, -G, AN, -AN])
    b_ub = np.r_[x_max - 0.03 - free[1:, 0], x_max - 0.03 + free[1:, 0],
                 box - free[nh], box + free[nh]]
    r = linprog(np.zeros(nh), A_ub=A_ub, b_ub=b_ub,
                bounds=[(-0.8 * F_max, 0.8 * F_max)] * nh, method='highs')
    return r.status == 0


def screened_starts(setting):
    if setting is NOMINAL:
        return list(STARTS)
    return [(x, t) for x, t in STARTS if feasible(x, t, setting['x_max'], setting['F_max'])]


# ------------------------------------------------------------------ one trial
def settling_time(t, X):
    """First time after which the success box holds for the rest of the run."""
    th = (X[:, 2] + np.pi) % (2 * np.pi) - np.pi
    inside = (np.abs(th) < SUCCESS_THETA) & (np.abs(X[:, 0]) < SUCCESS_X)
    bad = np.where(~inside)[0]
    if len(bad) == 0:
        return 0.0
    if bad[-1] >= len(t) - 1:
        return None
    return float(t[bad[-1] + 1])


def run_start(cfg, setting, x0, th0, delay_override=None):
    p = dict(DEFAULT_PARAMS, x_max=setting['x_max'], F_max=setting['F_max'])
    ctrl = MPPI(p, dt=DT, seed=0, **cfg)
    d = Disturbance(2.0, setting['push'], 0.05) if setting['push'] else None
    delay = setting['delay'] if delay_override is None else delay_override
    t, X, F, info = simulate([x0, 0.0, th0, 0.0], ctrl, p, DUR, DT,
                             delay_steps=delay, disturbance=d, seed=0)
    tail = t >= t[-1] - WIN
    th = (X[:, 2] + np.pi) % (2 * np.pi) - np.pi
    contact = info['contact_time'] is not None
    ok = (not contact
          and float(np.abs(th[tail]).max()) < SUCCESS_THETA
          and float(np.abs(X[tail, 0]).max()) < SUCCESS_X)
    return dict(ok=bool(ok), contact=bool(contact),
                sat_pct=100.0 * float(np.mean(np.abs(info['raw_cmds']) >= p['F_max'] - 1e-6)),
                settle=settling_time(t, X), peak_x=float(np.abs(X[:, 0]).max()),
                t=t, X=X, F=F, raw=info['raw_cmds'])


def evaluate(cfg, tag, starts_by_regime):
    row = dict(candidate=tag, errors=0, rail_contacts=0)
    per = {}
    try:
        for name, setting in (('nominal', NOMINAL), ('corner', CORNER)):
            res = [run_start(cfg, setting, x, th) for x, th in starts_by_regime[name]]
            per[name] = res
            row[f'{name}_successes'] = sum(r['ok'] for r in res)
            row[f'{name}_cases'] = len(res)
            row['rail_contacts'] += sum(r['contact'] for r in res)
    except BaseException as e:                      # a candidate must not kill the search
        row['errors'] = 1
        row['note'] = f'{type(e).__name__}: {e}'
        for name in ('nominal', 'corner'):
            row.setdefault(f'{name}_successes', 0)
            row.setdefault(f'{name}_cases', len(starts_by_regime[name]))
        row['primary_min_success_pct'] = 0.0
        return row, per

    nom_rate = 100.0 * row['nominal_successes'] / max(1, row['nominal_cases'])
    cor_rate = 100.0 * row['corner_successes'] / max(1, row['corner_cases'])
    row['primary_min_success_pct'] = min(nom_rate, cor_rate)
    row['total_successes'] = row['nominal_successes'] + row['corner_successes']
    row['nominal_saturation_pct'] = float(np.mean([r['sat_pct'] for r in per['nominal']]))
    row['nominal_sat_ok'] = row['nominal_saturation_pct'] <= SAT_LIMIT_PCT
    settles = [r['settle'] for r in per['nominal'] + per['corner'] if r['ok'] and r['settle'] is not None]
    row['mean_successful_settling_s'] = float(np.mean(settles)) if settles else None
    pen = [(r['settle'] if (r['ok'] and r['settle'] is not None) else DUR)
           for r in per['nominal'] + per['corner']]
    row['mean_settling_with_failure_penalty_s'] = float(np.mean(pen))
    row['delay_gate_checked'] = False
    row['delay_gate_pass'] = None
    row['exact_delay_margin_steps'] = None
    return row, per


def delay_margin(cfg, max_steps=12):
    """Largest contiguous delay (steps) at which ALL nominal tuning starts still pass."""
    best = -1
    for d in range(0, max_steps + 1):
        if all(run_start(cfg, NOMINAL, x, th, delay_override=d)['ok'] for x, th in STARTS):
            best = d
        else:
            break
    return best


# -------------------------------------------------------------------- search
LOG_FIELDS = ['candidate', 'nominal_successes', 'corner_successes', 'nominal_cases',
              'corner_cases', 'primary_min_success_pct', 'total_successes',
              'rail_contacts', 'errors', 'nominal_saturation_pct', 'nominal_sat_ok',
              'mean_settling_with_failure_penalty_s', 'mean_successful_settling_s',
              'delay_gate_checked', 'delay_gate_pass', 'exact_delay_margin_steps',
              'parameters_json', 'note']

BASE = dict(horizon=40, plan_dt=0.02, samples=128, temperature=1.0,
            noise_sigma=2.5, Q=(8.0, 0.3, 100.0, 0.5), R=0.1)


def _look(c):
    return c['horizon'] * c['plan_dt']


def _with_look(c, look, pdt=None):
    pdt = pdt or c['plan_dt']
    return dict(c, plan_dt=pdt, horizon=max(6, int(round(look / pdt))))


def stage_a():
    """Effort weight x temperature x lookahead.

    These are the binding knobs. R sets what the controller will spend to hold
    the success box; temperature sets how greedily the softmax follows the cost;
    lookahead decides whether cart position is controllable at all. In MPPI the
    cost scale and temperature are coupled through exp(-cost/lambda), so R and
    temperature have to be explored together rather than one after the other.
    """
    out = []
    for r in (0.1, 0.01, 0.001):
        for temp in (0.3, 1.0, 3.0):
            for look in (0.8, 1.2):
                out.append(_with_look(dict(BASE, R=r, temperature=temp), look))
    return out                                      # 18


def stage_b(best):
    """Exploration noise and sample count around the stage-A winner."""
    out = []
    for sig in (1.0, 2.5, 4.0):
        for ns in (128, 256, 512):
            c = dict(best, noise_sigma=sig, samples=ns)
            if c != best:
                out.append(c)
    return out                                      # <= 9


def stage_c(best):
    """Cost shape: cart-position, angle and angular-rate weights."""
    out = []
    q = list(best['Q'])
    for qx in (q[0] * 0.5, q[0], q[0] * 3.0):
        for qth in (q[2], q[2] * 4.0):
            for qthd in (q[3], q[3] * 4.0):
                c = dict(best, Q=(qx, q[1], qth, qthd))
                if c != best:
                    out.append(c)
    return out                                      # <= 11


def stage_d(best):
    """Local refinement of the rollout grid and effort weight."""
    out = []
    look = _look(best)
    for pdt in (0.01, 0.015, 0.02, 0.03):
        c = _with_look(best, look, pdt)
        if c != best:
            out.append(c)
    for m in (0.3, 3.0):
        out.append(dict(best, R=best['R'] * m))
    for lk in (look * 0.75, look * 1.5):
        c = _with_look(best, lk)
        if c != best:
            out.append(c)
    return out                                      # <= 8


def key(cfg):
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in sorted(cfg.items())}, sort_keys=True)


def load_log(path):
    if not path.exists():
        return {}
    done = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            done[r['parameters_json']] = r
    return done


def append_log(path, row, cfg):
    new = not path.exists()
    row = dict(row); row['parameters_json'] = key(cfg)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def rank_key(r):
    """Protocol order: primary, then delay gate, then saturation gate, then settling."""
    prim = float(r['primary_min_success_pct'])
    dmar = r.get('exact_delay_margin_steps')
    dmar = -1 if dmar in (None, '', 'None') else int(dmar)
    gate = 1 if dmar >= DELAY_TARGET_STEPS else 0
    sat = float(r['nominal_saturation_pct'] or 0.0)
    sat_ok = 1 if sat <= SAT_LIMIT_PCT else 0
    settle = r.get('mean_settling_with_failure_penalty_s')
    settle = DUR if settle in (None, '', 'None') else float(settle)
    return (prim, gate, dmar, sat_ok, -sat, -settle)


def cfg_from_key(k):
    d = json.loads(k)
    if 'Q' in d:
        d['Q'] = tuple(d['Q'])
    return d


def source_hashes():
    files = {'tune_mppi.py': Path(__file__),
             'mppi.py': Path(__file__).resolve().parent / 'mppi.py',
             'simulator.py': ROOT / 'simulator' / 'simulator.py',
             'cartpole.py': ROOT / 'simulator' / 'cartpole.py',
             'integrator.py': ROOT / 'simulator' / 'integrator.py'}
    out = {}
    for name, p in files.items():
        try:    # normalise line endings so the hash survives a CRLF checkout
            out[name] = hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        except OSError:
            out[name] = None
    return out


def save_traces(cfg, starts_by_regime, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    for name, setting in (('nominal', NOMINAL), ('corner', CORNER)):
        for i, (x, th) in enumerate(starts_by_regime[name]):
            r = run_start(cfg, setting, x, th)
            with open(outdir / f'mppi__core__{name}__A_pilot_{i:03d}.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t', 'x', 'x_dot', 'theta', 'theta_dot', 'force', 'raw_cmd'])
                for k in range(len(r['F'])):
                    w.writerow([r['t'][k], *r['X'][k], r['F'][k], r['raw'][k]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=BUDGET)
    ap.add_argument('--outdir', default=str(OUTDIR))
    ap.add_argument('--skip-traces', action='store_true')
    a = ap.parse_args()

    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / 'candidate_log.csv'
    budget = min(BUDGET, max(1, a.budget))

    starts = {'nominal': screened_starts(NOMINAL), 'corner': screened_starts(CORNER)}
    print(f'tuning starts: nominal={len(starts["nominal"])} corner={len(starts["corner"])} '
          f'(feasibility filter removed {len(STARTS) - len(starts["corner"])})', flush=True)

    done = load_log(log)
    rows = dict(done)

    def run_batch(cands, stage):
        for c in cands:
            if len(rows) >= budget:
                print(f'budget {budget} reached', flush=True); return
            k = key(c)
            if k in rows:
                continue
            tag = f'mppi_{len(rows) + 1:03d}'
            t0 = time.perf_counter()
            row, _ = evaluate(c, tag, starts)
            append_log(log, row, c)
            rows[k] = dict(row, parameters_json=k)
            print(f"[{stage}] {tag} primary={row['primary_min_success_pct']:.1f} "
                  f"nom={row['nominal_successes']}/{row['nominal_cases']} "
                  f"cor={row['corner_successes']}/{row['corner_cases']} "
                  f"rail={row['rail_contacts']} sat={row.get('nominal_saturation_pct', 0):.2f} "
                  f"({time.perf_counter() - t0:.0f}s) {k}", flush=True)

    def best_cfg():
        return cfg_from_key(max(rows.values(), key=rank_key)['parameters_json'])

    run_batch(stage_a(), 'A')
    for stage, fn in (('B', stage_b), ('C', stage_c), ('D', stage_d)):
        if len(rows) >= budget:
            break
        run_batch(fn(best_cfg()), stage)

    # Tie-breaker 1: delay margin, measured only on the candidates tied on the primary objective.
    top = max(float(r['primary_min_success_pct']) for r in rows.values())
    tied = [r for r in rows.values() if float(r['primary_min_success_pct']) == top
            and float(r.get('nominal_saturation_pct') or 0) <= SAT_LIMIT_PCT]
    tied.sort(key=lambda r: float(r['mean_settling_with_failure_penalty_s'] or DUR))
    for r in tied[:4]:
        if str(r.get('delay_gate_checked')).lower() == 'true':
            continue
        c = cfg_from_key(r['parameters_json'])
        d = delay_margin(c)
        r['delay_gate_checked'] = True
        r['exact_delay_margin_steps'] = d
        r['delay_gate_pass'] = d >= DELAY_TARGET_STEPS
        print(f"  delay margin {r['candidate']}: {d} steps "
              f"({'PASS' if r['delay_gate_pass'] else 'fail'})", flush=True)

    with open(outdir / 'candidate_log.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction='ignore')
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: r['candidate']):
            w.writerow(r)

    best = max(rows.values(), key=rank_key)
    bcfg = cfg_from_key(best['parameters_json'])
    baseline = min(rows.values(), key=lambda r: r['candidate'])

    def summary(r):
        return {k: (None if r.get(k) in ('', 'None', None) else r.get(k)) for k in LOG_FIELDS
                if k not in ('parameters_json', 'note')} | {
            'config': cfg_from_key(r['parameters_json'])}

    json.dump({'selected': {k: (list(v) if isinstance(v, tuple) else v) for k, v in bcfg.items()},
               'selected_candidate': best['candidate'],
               'training_summary': summary(best),
               'baseline': summary(baseline),
               'budget': BUDGET,
               'candidates_evaluated': len(rows),
               'final_test_run': False,
               'delay_margin_note': '-1 means some nominal start fails at zero delay; '
                                    '16 means at least 80 ms'},
              open(outdir / 'best_parameters.json', 'w'), indent=2, default=str)

    json.dump({'candidate_budget': BUDGET, 'seed': SEED,
               'nominal_cases': len(starts['nominal']),
               'screened_corner_cases': len(starts['corner']),
               'controller': 'MPPI',
               'search': 'staged coordinate search: A effort weight R x temperature x lookahead, '
                         'B noise_sigma x samples, C cost shape Q, D rollout grid and R refinement',
               'rank': 'min regime success, delay gate (>=9 steps), nominal saturation gate '
                       '(<=5%), mean full-state settling (failure=5s)',
               'delay_target_steps': DELAY_TARGET_STEPS,
               'saturation_limit_pct': SAT_LIMIT_PCT,
               'source_sha256': source_hashes(),
               'independent_test_run': False},
              open(outdir / 'search_settings.json', 'w'), indent=2)

    if not a.skip_traces:
        save_traces(bcfg, starts, outdir / 'selected_traces')

    print('\nCHOSEN', best['candidate'], bcfg)
    print('primary', best['primary_min_success_pct'], 'delay',
          best.get('exact_delay_margin_steps'), 'sat', best.get('nominal_saturation_pct'))
    print('wrote', outdir)


if __name__ == '__main__':
    main()
