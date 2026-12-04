"""Where the trade-print screen's defaults come from.

    PYTHONPATH=src python scripts/screen_study.py [reps]

Simulates clean trade prints (the sample generator's model, with demand
moving prices) for durations 0.1 to 20 years and yield volatilities of 10 bp
to 100 bp, and counts how many the screen wrongly rejects. Then it plants one
bad print of each common kind and counts how often it is caught.

Result with the default 150 reps (220,097 clean prints, run on 2026-12-04):

  band 400%, 8 robust SDs (the defaults): 0 clean prints rejected;
      caught x10 100%, /10 100%, +10% 57%, +5% 40%, digit swap 56%
  band 100%, 8 robust SDs:   6 rejected (duration 20, 1% yield moves)
  band 15%,  8 robust SDs:   11,124 rejected (5%), all on long bonds
  band 400%, 6 robust SDs:   1 rejected, slightly more caught
  band 400%, 10 robust SDs:  0 rejected, less caught (+10%: 50%)

So the robust rule, on the bond's own scale, does the work, and 8 is the
tightest setting that rejected nothing clean. A fixed relative band cannot:
a 30-year bond's normal moves exceed any band that is tight for a 1-year
bond. The band stays only as a backstop for bonds whose prints mostly
repeat one price (MAD 0). A 5% or 10% error is caught where it stands out
from the bond's own spread (short and quiet bonds); where it does not, it
is within normal moves and moves the fit little.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bondengine.elasticity import screen_prices  # noqa: E402
from bondengine.synthetic import simulate_trades  # noqa: E402

DURATIONS = (0.1, 0.5, 2, 5, 10, 15, 20)
VOLS = (0.001, 0.004, 0.01)
ERRORS = {"x10 (decimal shift)": lambda p: p * 10, "/10 (decimal shift)": lambda p: p / 10,
          "+10%": lambda p: p * 1.10, "+5%": lambda p: p * 1.05, "digit swap (98 -> 89)": lambda p: p - 9.0}


def prints(rng: np.random.Generator, duration: float, vol: float) -> list[float]:
    n = int(rng.integers(20, 120))
    return [t["price"] for t in simulate_trades(rng, "B", 100.0, duration, -9.0, n, yield_vol=vol,
                                                price_impact=0.02)]


def false_rejections(max_dev: float, max_mads: float, reps: int, seed: int = 1) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    bad = total = 0
    for d in DURATIONS:
        for v in VOLS:
            for _ in range(reps):
                p = prints(rng, d, v)
                bad += sum(1 for why in screen_prices(p, max_dev, max_mads) if why)
                total += len(p)
    return bad, total


def detection(max_dev: float, max_mads: float, error, reps: int, seed: int = 2) -> float:
    rng = np.random.default_rng(seed)
    hit = total = 0
    for d in DURATIONS:
        for v in VOLS[:2]:
            for _ in range(reps):
                p = prints(rng, d, v)
                p[0] = error(p[0])
                hit += bool(screen_prices(p, max_dev, max_mads)[0])
                total += 1
    return hit / total


def main(reps: int) -> None:
    for max_dev, max_mads in ((4.0, 8.0), (1.0, 8.0), (0.15, 8.0), (4.0, 6.0), (4.0, 10.0)):
        bad, total = false_rejections(max_dev, max_mads, reps)
        caught = {k: f"{detection(max_dev, max_mads, e, reps):.0%}" for k, e in ERRORS.items()}
        print(f"band {max_dev:.0%}, {max_mads:g} robust SDs: {bad} of {total:,} clean prints rejected; caught {caught}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
