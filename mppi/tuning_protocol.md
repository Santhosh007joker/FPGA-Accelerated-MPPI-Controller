# Tuning Protocol

## General Rules (Both Tasks)

1. **Train/test split:** Tune only on the tuning starts. Freeze the controller. Run the test starts **once**, after all controllers are frozen.
2. **Shared environment:** Use the same simulator version, sensor model, and delay model for everyone.
3. **Failure condition:** Rail contact ends the run and counts as a failure.
4. **Candidate budget `(s)`:** At most **60 candidate parameter sets** per controller per task. Search method is free, but document what you used.
5. **Logging:** Log every candidate (parameters, success rates, metrics), not just the winner. Record final parameters, code version, and simulator version.

---

## Task A: Balance and Recovery

**Controllers:** LQR, linear MPC, MPPI

### Settings `(s)`

| Regime | x_max | F_max | Delay | Disturbance |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal** | `0.4 m` | `10 N` | `1 step` (5 ms) | None |
| **Hard corner** | `0.3 m` | `6 N` | `3 steps` | `4 N` push for `50 ms` at `t = 2 s` |

### Tuning Starts `(s)`

- **Initial states:** `theta0` in `{+-0.1, +-0.2} rad`, `x0` in `{+-0.15} m`, at rest (8 starts).
- **Corner feasibility filter:** Keep only starts that are rescuable with margin — i.e., a rescue exists using `80%` of `F_max`, staying `3 cm` inside `x_max`, within `2 s`, ignoring delay and push. Otherwise some starts are impossible for every controller and just cap the score.

### Success Criteria `(s)`

- **Horizon:** `5 s` runs.
- **Requirements:** No rail contact, and over the last `1 s`: `|theta| < 0.02 rad` and `|x| < 0.05 m`.

### Objective & Tie-Breakers

Primary objective: **maximise min(nominal success rate, corner success rate)**.

Among candidates tied on that objective, apply in order:

1. **Delay margin >= 9 steps (45 ms) `(s)`:** Largest delay at which all nominal tuning starts still pass (`9 = 3x` corner delay; judgment call).
2. **Saturation <= 5%:** Fraction of steps at nominal with saturation.
3. **Fastest mean settling time:** Kept third because without step 1, "fastest" drifts to the least robust setting.

---

## Task B: Swing-Up

**Controllers:** Energy swing-up + catch vs. MPPI 

- Verify that swing-up is feasible at nominal and corner settings before fixing numbers; Task A's balance feasibility check does not apply here.

### Settings

- Same nominal and corner settings as **Task A**, unless the feasibility check shows they are impossible.

### Tuning Starts `(s)`

- Hanging at rest: `theta0 = pi +- 0.05 rad`, `x0` in `{-0.2, 0, 0.2} m`.
- Use the wrapped angle.

### Success Criteria `(s)`

- **Horizon:** `10 s` runs.
- **Requirements:** No rail contact, and over the last `2 s`: `|theta| < 0.05 rad` and `|x| < 0.1 m`.

### Objective & Tie-Breakers

Primary objective: **maximise min(nominal success rate, corner success rate)**, as in Task A.

Among candidates tied on that objective, apply in order:

1. **Delay margin `(s)`:** Suggest `9 steps` (agree on the threshold after a pilot run, since swing-up may be more delay-sensitive).
2. **Fastest swing-up time:** First time after which wrapped `|theta| < 0.05 rad` for the rest of the run.
3. **Peak `|x|` rail margin:** Reported, **not** ranked. 
