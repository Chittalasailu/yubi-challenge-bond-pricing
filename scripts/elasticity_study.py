"""How the demand estimator holds up when the data break its assumptions.

    python scripts/elasticity_study.py              # 400 books per scenario
    python scripts/elasticity_study.py --reps 100

Each book has 8 bonds (modified durations 1-10 years) with 60 prints each,
dated over a year of business days; a benchmark yield follows a random walk
at 4 bp a day, moves each price through its duration, and is the instrument.
Demand moves price too (ln P += 0.02 u), which is what biases OLS. The true
elasticity is -9. Each scenario changes one thing:

* baseline:        normal demand shocks;
* heavy tails:     Student-t(3) shocks, scaled to the same spread;
* uneven noise:    shock spread differs threefold between prints (heteroskedastic);
* few prints:      20 prints a bond;
* mixed bonds:     true elasticity differs by bond, -5 to -13 (mean -9);
* bad instrument:  the demand shock is correlated (0.3) with the benchmark move,
                   so the instrument is invalid. No diagnostic here can see that.

For pooled IV it reports the target it estimates (see iv_target: -9, except
with mixed bonds), its mean estimate, RMSE and how often its 95% interval
covers that target; for OLS, the mean and how often its interval covers -9.

Result (400 books per scenario, seed 2026):

    scenario         target  IV mean   IV RMSE  IV cover   OLS mean  OLS cover
    baseline          -9.00    -8.99      0.62      0.95      -6.27       0.05
    heavy tails       -9.00    -9.00      0.67      0.95      -6.38       0.11
    uneven noise      -9.00    -9.01      0.75      0.95      -5.59       0.05
    few prints        -9.00    -8.96      1.18      0.94      -6.04       0.29
    mixed bonds      -10.40   -10.42      0.58      0.97      -8.36       0.44
    bad instrument    -9.00   -13.34      4.74      0.00      -9.03       0.59

IV is unbiased with intervals that cover close to 95% in the first five
scenarios; OLS is biased towards zero and its interval rarely covers the
truth. With mixed bonds the pooled IV value is a weighted average that leans
on long bonds, which move most with the benchmark (-10.4 here, against a
plain mean of -9); per-bond estimates and partial pooling are there for
that. An invalid instrument breaks IV, as it must. That the benchmark moves
prices without being moved by demand for one bond is an assumption about the
market, which no diagnostic in the data can confirm; in this scenario OLS
happens to land near -9 only because the two biases cancel.
tests/test_known_limits.py runs a short version.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondengine.elasticity import estimate_elasticity  # noqa: E402

TRUE = -9.0
DURATIONS = np.linspace(1.0, 10.0, 8)
DAYS, DAILY_VOL, NOISE, IMPACT = 250, 0.0004, 0.15, 0.02
SCENARIOS = ("baseline", "heavy tails", "uneven noise", "few prints", "mixed bonds", "bad instrument")


def elasticities(scenario: str) -> np.ndarray:
    return np.linspace(-5.0, -13.0, DURATIONS.size) if scenario == "mixed bonds" else np.full(DURATIONS.size, TRUE)


def iv_target(scenario: str) -> float:
    """What pooled IV estimates: a weighted average of the bonds' elasticities.

    Pooled 2SLS is sum(z~ y~) / sum(z~ x~) over all bonds, and bond k's share
    of the denominator is its first-stage slope times its instrument variance:
    the benchmark moves its log price by -D_k per unit. With equal prints and
    the same benchmark spread per bond the weights are D_k. With one
    elasticity for every bond this is just that elasticity.
    """
    w = DURATIONS
    return float(np.sum(w * elasticities(scenario)) / np.sum(w))


def book(rng: np.random.Generator, scenario: str):
    """(prices, quantities, instruments, groups) for one simulated book."""
    bench = np.cumsum(rng.normal(0.0, DAILY_VOL, DAYS))
    n = 20 if scenario == "few prints" else 60
    trues = elasticities(scenario)
    p, q, z, g = [], [], [], []
    for k, (dur, e) in enumerate(zip(DURATIONS, trues)):
        days = rng.integers(0, DAYS, n)
        dy = bench[days] - bench[-1]
        if scenario == "heavy tails":
            u = rng.standard_t(3, n) * NOISE / np.sqrt(3.0)           # t(3) has variance 3
        elif scenario == "uneven noise":
            u = rng.normal(0.0, 1.0, n) * NOISE * rng.choice([0.5, 1.5], n)
        elif scenario == "bad instrument":
            dz = (dy - dy.mean()) / (dy.std() or 1.0)
            u = NOISE * (0.3 * dz + np.sqrt(1 - 0.09) * rng.normal(0.0, 1.0, n))
        else:
            u = rng.normal(0.0, NOISE, n)
        lnp = np.log(100.0) - dur * dy + IMPACT * u
        lnq = np.log(5e6) + e * (lnp - np.log(100.0)) + u
        p += list(np.exp(lnp))
        q += list(np.exp(lnq))
        z += list(bench[days])
        g += [k] * n
    return p, q, z, g


def study(scenario: str, reps: int, seed: int = 2026) -> dict:
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    iv, ols, iv_hit, ols_hit = [], [], 0, 0
    target = iv_target(scenario)
    for _ in range(reps):
        p, q, z, g = book(rng, scenario)
        e_iv = estimate_elasticity(p, q, g, instruments=z)
        e_ols = estimate_elasticity(p, q, g)
        iv.append(e_iv.elasticity), ols.append(e_ols.elasticity)
        iv_hit += e_iv.ci_low <= target <= e_iv.ci_high
        ols_hit += e_ols.ci_low <= TRUE <= e_ols.ci_high
    iv_a, ols_a = np.array(iv), np.array(ols)
    return {"target": target, "iv_mean": float(iv_a.mean()),
            "iv_rmse": float(np.sqrt(np.mean((iv_a - target) ** 2))),
            "iv_cover": iv_hit / reps, "ols_mean": float(ols_a.mean()), "ols_cover": ols_hit / reps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    print(f"{'scenario':<15}{'target':>8}{'IV mean':>9}{'IV RMSE':>10}{'IV cover':>10}{'OLS mean':>11}"
          f"{'OLS cover':>11}")
    for s in SCENARIOS:
        r = study(s, args.reps)
        print(f"{s:<15}{r['target']:>8.2f}{r['iv_mean']:>9.2f}{r['iv_rmse']:>10.2f}{r['iv_cover']:>10.2f}"
              f"{r['ols_mean']:>11.2f}{r['ols_cover']:>11.2f}")


if __name__ == "__main__":
    main()
