# MPPI tuning experiments — a log of what was tried and rejected

**This directory records a search that did not succeed.** No configuration in it
passes the protocol in `../tuning_protocol.md`. It is kept so the next attempt
does not repeat these runs, and so the MPPI status in `../README.md` is backed by
measurements rather than assertion.

Each `.out` file is raw stdout from the matching `.py`. Every row is a full
evaluation over the screened tuning starts (8 nominal, 6 corner) unless noted.
Success means: no rail contact, and `|theta| < 0.02 rad` **and** `|x| < 0.05 m`
held over the final second of a 5 s run.

## The one real defect found, and fixed

`probe2.out` — raw rollout costs span `min=22.3  median=593457.9  max=2305017.7`,
because a rollout touching the rail collects `1e5` per remaining step while the
informative part of the cost is O(10). Exponentiating that directly gives an
**effective sample size of 1.00 of 128**: the plan was set by a single random
rollout per tick, and commanded force chattered at ~5.8 N std against a 10 N
actuator. Fixed in `../mppi.py` by normalising the cost by the spread of the
better half before the softmax. ESS went to ~95 of 256 and rail contact — which
previously occurred on *every* case at 1.9–3.3 s — stopped entirely.

That fix is real and is committed. It is not sufficient to pass the protocol.

## Where the remaining failure actually is

`diag2.out` — per-start breakdown at 1024 samples. **Pole angle is essentially
solved**: 7 of 8 starts hold `|theta| < 0.02`. Every failure is cart position,
at `|x| = 0.09–0.23` against a 0.05 limit. The pole balances; the cart parks in
the wrong place.

## Hypotheses tested and rejected

| # | Hypothesis | Evidence | Result |
|---|---|---|---|
| 1 | Noise floor set by `sigma/sqrt(ESS)`; more samples fixes it | `scale.out` | **Confirmed for the hold test, insufficient for the real cases.** Starting exactly at the target, `\|theta\|max` falls 0.035 → 0.014 → 0.010 as samples go 128 → 512 → 2048, entering the box at 512. But on the real offset starts (`probe4.out`) the best is 1/8. |
| 2 | Position weight `Q_x` is too low | `probe.out`, `qsweep.out` | Rejected. `Q_x` from 8 → 80 → 300 gives 1/8 then 0/8. (The earlier `probe.out` sweep was confounded — it ran at ESS ≈ 1, where weights are noise. Re-run clean in `qsweep.out`.) |
| 3 | Lookahead too short | `qsweep.out` | Rejected. Horizon 40 → 75 (0.8 s → 1.5 s) does not help; 0/8 at both. |
| 4 | i.i.d. per-knot noise cannot propose the sustained, coherent maneuver that recentring needs; correlated noise can | `colour.out` | Rejected. AR(1) noise at beta = 0.85 / 0.95 / 0.98 gives 0/8 at every value. It *does* make the control smooth — saturation drops to 0.00% — so chatter is ruled out as the cause. |
| 5 | Finite-horizon myopia: recentring the cart requires first tilting the pole the wrong way, raising cost before lowering it, so a terminal cost carrying infinite-horizon value should unlock it | `termP.out` (`term.out` is an earlier, confounded version) | Rejected. LQR cost-to-go `P` from the discrete Riccati equation as terminal cost: 0/8 at `P x1`, `P x10`, with coloured noise, and at horizon 75. |
| 6 | Annealing sigma with tracking error | `anneal.out` | Rejected, and self-defeating: the injected noise sustains the error that keeps sigma high (`sig_end = 2.833`). |
| 7 | Finer rollout grid | `fine.out` | Rejected. `plan_dt = dt`, horizon 150. |

## Best result ever observed

`../../mppi/experiments/probe4.out`, 512 samples, sigma 0.5: **1 of 8 nominal,
0 of 6 corner.** Protocol score is the minimum across regimes, so 0%.

For comparison, in this repo LQR, the energy swing-up and linear MPC each pass
both regimes with a full 60-candidate search behind them.

## What is still untried

The hypotheses above were each aimed at the sampling distribution or the cost.
What has *not* been tried is changing the architecture so position regulation is
not left to random search at all — for example handing off to the already-tuned
LQR inside a neighbourhood of the target and using MPPI only outside it. That is
a published and legitimate construction (MPPI with an ancillary controller), but
it means the final regulation is LQR's, not MPPI's, and it should be labelled
that way rather than reported as a tuned MPPI.
