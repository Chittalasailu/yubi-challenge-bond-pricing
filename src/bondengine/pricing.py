"""Scalar price/yield kernels and risk measures.

Dirty price per 100 of outstanding notional:

    P(y) = sum_i  A_i * (1 + y/f) ** (-t_i)

f is the compounding frequency. t_i is in compounding periods (STREET) or in
years with f = 1 (XIRR). Every A_i > 0 and every t_i >= 0, so P is strictly
decreasing and convex on y > -f, and goes from +inf down to 0. Any positive
target price therefore has exactly one yield, and a bracketed Newton solver
always converges to it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from datetime import date

from .instrument import Bond, DiscountProfile

BP = 1e-4
YIELD_TOL = 1e-12
PRICE_RTOL = 2e-13
MAX_ITER = 200


class PricingError(ValueError):
    pass


def _check_yield(y: float, f: int) -> None:
    if not math.isfinite(y):
        raise PricingError(f"yield must be finite, got {y!r}")
    if y <= -f:
        raise PricingError(f"yield {y} is at or below -{f} (discount base must be positive)")


def pv(times, amounts, y: float, f: int) -> float:
    base = 1.0 + y / f
    try:
        return math.fsum(a * base ** (-t) for t, a in zip(times, amounts))
    except OverflowError:  # base far below 1 on a long bond: price is effectively infinite
        return math.inf


def pv_with_derivatives(times, amounts, y: float, f: int) -> tuple[float, float, float]:
    """Return P, dP/dy and d2P/dy2."""
    base = 1.0 + y / f
    p, d1, d2 = [], [], []
    for t, a in zip(times, amounts):
        v = a * base ** (-t)
        p.append(v)
        d1.append(-t / f * v / base)
        d2.append(t * (t + 1.0) / (f * f) * v / (base * base))
    return math.fsum(p), math.fsum(d1), math.fsum(d2)


def solve_yield(times, amounts, f: int, target: float) -> tuple[float, int]:
    """Yield whose dirty price equals ``target``: bracketed Newton with bisection fallback."""
    if not math.isfinite(target) or target <= 0:
        raise PricingError(f"dirty price must be a positive finite number, got {target!r}")
    if not amounts:
        raise PricingError("no cash flows to solve against")
    total = math.fsum(amounts)
    if all(t == 0 for t in times):
        raise PricingError("all cash flows settle today; yield undefined")

    # Bracket: P(lo) >= target >= P(hi).
    lo, hi = -0.5 * f, 1.0
    for _ in range(80):
        if pv(times, amounts, lo, f) >= target:
            break
        lo = (lo - f) / 2.0          # move halfway towards -f
    else:
        raise PricingError(f"price {target} is unreachable (implied yield below -{f})")
    for _ in range(80):
        if pv(times, amounts, hi, f) <= target:
            break
        hi = hi * 2.0 + 1.0
    else:
        raise PricingError(f"price {target} is unreachable (implied yield above {hi})")

    # Initial guess: treat the bond as a zero at its amount-weighted mean exponent.
    # This is exact for zero-coupon bonds and close for coupon bonds. A linear
    # guess (total/target - 1)/t is badly off for long zeros at high yields.
    wavg_t = math.fsum(t * a for t, a in zip(times, amounts)) / total
    y = f * ((total / target) ** (1.0 / wavg_t) - 1.0) if wavg_t > 0 else 0.0
    if not lo < y < hi:
        y = 0.5 * (lo + hi)

    for it in range(1, MAX_ITER + 1):
        p, dp, _ = pv_with_derivatives(times, amounts, y, f)
        err = p - target
        if err > 0:
            lo = y
        else:
            hi = y
        if abs(err) <= PRICE_RTOL * target:
            return y, it
        step = err / dp if dp != 0 else 0.0
        y_new = y - step
        if not (lo < y_new < hi) or step == 0:
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= YIELD_TOL * max(1.0, abs(y)) or hi - lo <= YIELD_TOL:
            return y_new, it
        y = y_new
    raise PricingError("yield solver did not converge")  # pragma: no cover


@dataclass(frozen=True)
class PriceResult:
    bond_id: str
    settlement: date
    workout_date: date
    yield_: float
    clean: float
    dirty: float
    accrued: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float                 # price change per 100 for a 1bp fall in yield
    yield_elasticity: float     # (dP/P) / (dy/y)
    ex_coupon: bool
    convention: str

    def as_dict(self) -> dict:
        d = asdict(self)
        d["yield"] = d.pop("yield_")
        d["settlement"] = str(self.settlement)
        d["workout_date"] = str(self.workout_date)
        return d


def _result(bond: Bond, prof: DiscountProfile, y: float) -> PriceResult:
    f = prof.frequency
    p, dp, d2p = pv_with_derivatives(prof.times, prof.amounts, y, f)
    base = 1.0 + y / f
    mac = math.fsum((t / f) * a * base ** (-t) for t, a in zip(prof.times, prof.amounts)) / p
    mod = -dp / p
    return PriceResult(
        bond_id=bond.bond_id, settlement=prof.settlement, workout_date=prof.workout_date,
        yield_=y, clean=p - prof.accrued, dirty=p, accrued=prof.accrued,
        macaulay_duration=mac, modified_duration=mod, convexity=d2p / p,
        dv01=-dp * BP, yield_elasticity=-mod * y, ex_coupon=prof.ex_coupon,
        convention=bond.ts.yield_convention.value,
    )


def price_from_yield(bond: Bond, settle: date, y: float, call_date: date | None = None) -> PriceResult:
    prof = bond.profile(settle, call_date)
    _check_yield(y, prof.frequency)
    return _result(bond, prof, y)


def yield_from_price(bond: Bond, settle: date, clean_price: float,
                     call_date: date | None = None) -> PriceResult:
    if not math.isfinite(clean_price) or clean_price <= 0:
        raise PricingError(f"clean price must be a positive finite number, got {clean_price!r}")
    prof = bond.profile(settle, call_date)
    y, _ = solve_yield(prof.times, prof.amounts, prof.frequency, clean_price + prof.accrued)
    # Report the price the caller gave, not P(y) recomputed from the solved yield,
    # which differs from it by solver noise (~1e-13 relative).
    return replace(_result(bond, prof, y), clean=clean_price, dirty=clean_price + prof.accrued)


def yield_to_worst(bond: Bond, settle: date, clean_price: float) -> PriceResult:
    """Lowest yield across maturity and every call date still available."""
    results = [yield_from_price(bond, settle, clean_price, d) for d in bond.workout_dates(settle)]
    return min(results, key=lambda r: (r.yield_, r.workout_date))


def price_to_worst(bond: Bond, settle: date, y: float) -> PriceResult:
    results = [price_from_yield(bond, settle, y, d) for d in bond.workout_dates(settle)]
    return min(results, key=lambda r: (r.dirty, r.workout_date))
