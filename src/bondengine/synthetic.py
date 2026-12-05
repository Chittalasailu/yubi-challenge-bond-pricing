"""Seeded random universes for stress tests, benchmarks and out-of-sample checks.

Nothing here feeds the pricing logic. It only makes inputs: term sheets that
cover every supported convention, quotes priced off a curve plus a spread, and
trade prints with a known demand elasticity for the estimator to recover.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .calendars import BDC
from .daycount import DayCount
from .instrument import Bond, TermSheet, YieldConvention
from .schedule import StubType

_FREQS = (1, 2, 4, 12)
_DCS = tuple(DayCount)
_BDCS = (BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING, BDC.UNADJUSTED)


def random_bond(rng: np.random.Generator, as_of: date, idx: int, allow_features: bool = True) -> Bond:
    """A random but valid bond whose life straddles ``as_of``."""
    for _ in range(50):
        issue = as_of - timedelta(days=int(rng.integers(1, 365 * 8)))
        maturity = as_of + timedelta(days=int(rng.integers(20, 365 * 30)))
        zero = rng.random() < 0.08
        freq = 0 if zero else int(rng.choice(_FREQS))
        coupon = "0" if zero else f"{rng.uniform(0.03, 0.13):.4f}"
        dc = _DCS[int(rng.integers(len(_DCS)))]
        conv = YieldConvention.XIRR if rng.random() < 0.4 else YieldConvention.STREET
        base = dict(
            bond_id=f"SYN-{idx:06d}", issue_date=issue, maturity_date=maturity,
            coupon_rate=coupon, frequency=freq, day_count=dc,
            bdc=_BDCS[int(rng.integers(len(_BDCS)))],
            maturity_bdc=_BDCS[int(rng.integers(len(_BDCS)))],
            calendar="IN" if rng.random() < 0.7 else "WEEKENDS",
            stub=StubType(rng.choice([s.value for s in StubType])),
            eom=bool(rng.random() < 0.7),
            yield_convention=conv,
            yield_frequency=0 if freq else int(rng.choice((1, 2))),
            settlement_lag=int(rng.integers(0, 3)),
        )
        try:
            ts = TermSheet.from_dict({k: (v.value if hasattr(v, "value") else
                                          str(v) if isinstance(v, date) else v)
                                      for k, v in base.items()})
            bond = Bond(ts)
        except ValueError:
            continue
        if not allow_features or freq == 0:
            return bond
        extra: dict = {}
        ends = [cf.accrual_end for cf in bond.periods[:-1] if cf.accrual_end > issue]
        if len(ends) >= 4 and rng.random() < 0.15:
            picks = sorted(rng.choice(len(ends), size=2, replace=False))
            extra["amortization"] = [[str(ends[i]), "20"] for i in picks]
        if len(ends) >= 3 and rng.random() < 0.15:
            j = int(rng.integers(1, len(ends)))
            extra["call_schedule"] = [[str(ends[j]), f"{rng.uniform(100, 102):.2f}"]]
        if len(bond.periods) >= 4 and rng.random() < 0.1:
            k = int(rng.integers(1, len(bond.periods)))
            extra["coupon_steps"] = [[str(bond.periods[k].accrual_start), f"{float(coupon) + 0.005:.4f}"]]
        if rng.random() < 0.1:
            extra["ex_coupon_days"] = int(rng.integers(1, 6))
        if not extra:
            return bond
        try:
            return Bond(TermSheet.from_dict({**ts.to_dict(), **extra}))
        except ValueError:
            return bond
    raise RuntimeError("could not draw a valid term sheet")  # pragma: no cover


def random_bonds(n: int, seed: int, as_of: date) -> list[Bond]:
    rng = np.random.default_rng(seed)
    return [random_bond(rng, as_of, i) for i in range(n)]


def simulate_trades(rng: np.random.Generator, bond_id: str, mid_price: float, mod_duration: float,
                    true_elasticity: float, n: int, yield_vol: float = 0.004,
                    noise: float = 0.15, base_qty: float = 5e6, price_impact: float = 0.0,
                    yield_moves=None) -> list[dict]:
    """Prints where demand follows Q = A * P^e * exp(u) as price moves with yield.

    ``dy`` is the benchmark yield move behind each print; it moves the price
    through the bond's duration and is returned as the ``instrument``. It is
    drawn at ``yield_vol`` unless ``yield_moves`` (one per print, e.g. the
    benchmark's move since each print's trade date) is given.
    ``price_impact`` > 0 also lets demand move the price, ln P += price_impact * u
    (a buyer who wants size pays up). Price then depends on the demand shock u,
    which biases OLS; dy is unrelated to u, so IV on dy stays unbiased.
    """
    if yield_moves is None:
        dy = rng.normal(0.0, yield_vol, n)
    else:
        dy = np.asarray(yield_moves, dtype=float)
        if dy.shape != (n,):
            raise ValueError(f"yield_moves needs {n} values, got {dy.size}")
    u = rng.normal(0.0, noise, n)
    prices = mid_price * np.exp(-mod_duration * dy + price_impact * u)
    qty = base_qty * (prices / mid_price) ** true_elasticity * np.exp(u)
    return [{"bond_id": bond_id, "price": round(float(p), 6), "quantity": round(float(q), 2),
             "instrument": round(float(d), 8)}
            for p, q, d in zip(prices, qty, dy)]
