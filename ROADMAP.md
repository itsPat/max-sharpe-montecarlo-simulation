# Roadmap

The perfect portfolio doesn't exist. But how close we can get — and how
honestly we can measure it — improves with each iteration. Each version
turns one knob:

| v  | Knob turned           | Critique addressed                       | Status |
|----|-----------------------|------------------------------------------|--------|
| v0 | (baseline)            | —                                        | done   |
| v1 | Algorithm correctness | v0's bugs (biased sampler, MC-only)      | todo   |
| v2 | Evaluation method     | Look-ahead bias                          | todo   |
| v3 | Risk measure          | "Variance is a garbage risk measure"     | todo   |
| v4 | Estimators            | "Estimation error maximization" (Michaud) | todo   |
| v5 | Philosophy            | All of the above, sideways               | todo   |
| v6 | Frictions/constraints | Real-world implementability              | todo   |
| v7 | Distribution/regimes  | Fat tails + correlation breakdown        | todo   |

---

## v1 — Mechanical correctness

**Change.** Replace the biased uniform-then-normalize sampler with
`np.random.dirichlet`. Replace "best of 5,000 random guesses" with a real
convex optimizer (`scipy.optimize.minimize` SLSQP). Add Sortino and max
drawdown to the output. Pin a random seed.

**Why.** v0 might just be answering its own question wrong. Before we
change the *question*, we need to trust the *answer*. v1 becomes our
honest benchmark.

## v2 — Honest evaluation (train/test + walk-forward)

**Change.** Split fit and eval windows. Build a walk-forward harness:
refit every quarter on a trailing window, hold for next quarter, track
realized out-of-sample stats.

**Why.** Until this exists, every "the perfect portfolio is X" claim is
fiction — we're grading the optimizer on the exam it studied for. This
is the scoreboard every later version is judged on.

## v3 — Post-Modern Portfolio Theory (downside risk)

**Change.** Replace variance with semi-variance / downside deviation.
Add a parallel CVaR-minimization objective. Add Calmar ratio to the
metric panel.

**Why.** Variance punishes upside the same as downside. Nobody cares if
their portfolio surprises upward. With v2's harness, we can finally
answer empirically whether downside-focused optimization wins
out-of-sample.

## v4 — Better estimators (Ledoit-Wolf + Black-Litterman)

**Change.** Shrink the sample covariance toward a structured target.
Replace sample-mean expected returns with Black-Litterman: market-cap
implied equilibrium returns blended with stated views.

**Why.** Michaud's critique — "MPT is an estimation error maximizer" —
is about how tiny errors in expected returns get amplified into wildly
different "optimal" weights. Shrinkage stabilizes covariance;
Black-Litterman stabilizes the mean vector. This is where MPT starts
being practical instead of academic.

## v5 — Alternative philosophies (the bake-off)

**Change.** Implement risk parity, Hierarchical Risk Parity (HRP), and
maximum diversification. Run all of these alongside v3/v4 MPT variants
on the v2 walk-forward harness. One big comparison table.

**Why.** Risk parity and HRP don't try to predict returns at all — they
sidestep the worst critique entirely. If after polishing MPT for four
versions, plain risk parity still wins, that's the single most
important thing this project teaches us.

## v6 — Reality (frictions, caps, drawdown constraints)

**Change.** Transaction costs per rebalance. Rebalancing rule
(threshold or calendar). Per-asset caps. Max-drawdown constraint or
CDaR objective. Recompute the v5 bake-off post-frictions.

**Why.** v1–v5 optimize a fantasy investor who pays nothing to trade
and tolerates infinite concentration. v6 produces recommendations a
real investor can actually hold.

## v7 (stretch) — fat tails + regime breakdowns

**Change.** Bootstrap from the empirical return distribution. Stress-test
by refitting on crisis-only windows. Optional regime-switching model.

**Why.** Directly addresses the remaining two critiques (fat tails,
correlation breakdown in crises). More research project than mechanical
upgrade — worth doing once the foundation is solid.
