"""Throughput and latency benchmark on a seeded random universe."""
from __future__ import annotations

import platform
import statistics
import time
from datetime import date

import numpy as np

from .batch import BatchPricer
from .pricing import price_from_yield, yield_from_price
from .synthetic import random_bonds


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
    return xs[k]


def run_benchmark(n_bonds: int = 20_000, seed: int = 7, as_of: date = date(2026, 12, 1),
                  latency_samples: int = 2_000) -> dict:
    t0 = time.perf_counter()
    sum(range(10_000_000))                  # machine-speed reference for reading the numbers
    calib = time.perf_counter() - t0

    t0 = time.perf_counter()
    bonds = random_bonds(n_bonds, seed, as_of)
    t_build = time.perf_counter() - t0

    profs, kept = [], []
    t0 = time.perf_counter()
    for b in bonds:
        try:
            profs.append(b.profile(b.settlement_date(as_of)))
            kept.append(b)
        except ValueError:
            pass  # e.g. final payment ex-coupon or already paid at settlement
    t_prof = time.perf_counter() - t0

    rng = np.random.default_rng(seed + 1)
    y = rng.uniform(0.02, 0.15, len(profs))
    t0 = time.perf_counter()
    bp = BatchPricer(profs)
    t_pack = time.perf_counter() - t0

    t0 = time.perf_counter()
    clean = bp.clean(y)
    t_price = time.perf_counter() - t0
    t0 = time.perf_counter()
    risk = bp.risk(y)
    t_risk = time.perf_counter() - t0
    t0 = time.perf_counter()
    ys, ok = bp.solve_yields(clean)
    t_solve = time.perf_counter() - t0
    max_round_trip = float(np.max(np.abs(ys[ok] - y[ok]))) if ok.any() else float("nan")

    # Scalar single-request latency (cold path for the HTTP service).
    idx = rng.choice(len(kept), size=min(latency_samples, len(kept)), replace=False)
    lat_p, lat_y = [], []
    for i in idx:
        b, s = kept[i], profs[i].settlement
        t = time.perf_counter()
        r = price_from_yield(b, s, float(y[i]))
        lat_p.append((time.perf_counter() - t) * 1e6)
        t = time.perf_counter()
        yield_from_price(b, s, r.clean)
        lat_y.append((time.perf_counter() - t) * 1e6)

    n = len(profs)
    return {
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "processor": platform.processor() or "unknown", "numpy": np.__version__,
                        "seed": seed, "as_of": str(as_of), "calibration_sum_1e7_s": calib},
        "bonds": n, "cashflow_slots": int(bp.times.size),
        "mean_cashflows_per_bond": float((bp.amounts > 0).sum() / n),
        "build_schedules_s": t_build, "build_profiles_s": t_prof, "pack_arrays_s": t_pack,
        "vector_price_s": t_price, "vector_price_bonds_per_s": n / t_price,
        "vector_risk_s": t_risk, "vector_yield_solve_s": t_solve,
        "vector_yield_solve_bonds_per_s": n / t_solve,
        "yield_solve_converged": int(ok.sum()), "max_yield_round_trip_error": max_round_trip,
        "scalar_price_us": {"p50": statistics.median(lat_p), "p95": _pct(lat_p, 95), "p99": _pct(lat_p, 99)},
        "scalar_yield_us": {"p50": statistics.median(lat_y), "p95": _pct(lat_y, 95), "p99": _pct(lat_y, 99)},
        "mean_modified_duration": float(np.mean(risk["modified_duration"])),
    }


def format_report(r: dict) -> str:
    sp, sy = r["scalar_price_us"], r["scalar_yield_us"]
    env = r["environment"]
    lines = [
        f"environment                 : Python {env['python']}, numpy {env['numpy']}, {env['machine']}; "
        f"sum(range(1e7)) = {env['calibration_sum_1e7_s']:.2f} s (machine-speed reference)",
        f"bonds priced                : {r['bonds']:,} ({r['mean_cashflows_per_bond']:.1f} cash flows each)",
        f"schedule + cash-flow build  : {r['build_schedules_s']:.2f} s (one-off per term sheet)",
        f"settlement profiles         : {r['build_profiles_s']:.2f} s",
        f"vector price (yield->price) : {r['vector_price_s'] * 1e3:.1f} ms  "
        f"= {r['vector_price_bonds_per_s']:,.0f} bonds/s",
        f"vector risk (dur/cvx/dv01)  : {r['vector_risk_s'] * 1e3:.1f} ms",
        f"vector yield solve          : {r['vector_yield_solve_s'] * 1e3:.1f} ms  "
        f"= {r['vector_yield_solve_bonds_per_s']:,.0f} bonds/s, converged "
        f"{r['yield_solve_converged']:,}/{r['bonds']:,}, max round-trip error {r['max_yield_round_trip_error']:.2e}",
        f"scalar price latency (us)   : p50 {sp['p50']:.1f}  p95 {sp['p95']:.1f}  p99 {sp['p99']:.1f}",
        f"scalar yield latency (us)   : p50 {sy['p50']:.1f}  p95 {sy['p95']:.1f}  p99 {sy['p99']:.1f}",
    ]
    return "\n".join(lines)
