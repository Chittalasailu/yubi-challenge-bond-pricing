"""Zero curve: bootstrapping, discounting and Z-spread.

Interpolation is linear in log discount factor between pillars, which gives
piecewise-flat forward rates. Before the first pillar the zero rate is flat,
and after the last pillar the last forward rate continues. The bootstrap
solves each pillar in one dimension, so every input instrument reprices
exactly. That is checked by the tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .fileio import read_csv
from .instrument import Bond
from .pricing import PricingError

# Each step moves the pillar's log discount factor by 1, so 200 steps reach
# e^-200 and e^+200: far past any real rate, well short of float overflow.
_MAX_BRACKET_STEPS = 200


def illinois(fn: Callable[[float], float], lo: float, hi: float, tol: float = 1e-15,
             max_iter: int = 300) -> float:
    """Regula falsi with the Illinois modification. fn(lo), fn(hi) must differ in sign."""
    flo, fhi = fn(lo), fn(hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    if (flo > 0) == (fhi > 0):
        raise PricingError("root not bracketed")
    side = 0
    for _ in range(max_iter):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        fx = fn(x)
        if fx == 0 or abs(hi - lo) <= tol * max(1.0, abs(x)):
            return x
        if (fx > 0) == (fhi > 0):
            hi, fhi = x, fx
            if side == -1:
                flo /= 2
            side = -1
        else:
            lo, flo = x, fx
            if side == 1:
                fhi /= 2
            side = 1
    return x


@dataclass(frozen=True)
class CurveInstrument:
    kind: str          # "ZERO" (annually compounded) or "PAR" (par coupon yield)
    tenor: float       # years
    rate: float
    frequency: int = 2

    def __post_init__(self) -> None:
        if self.kind not in ("ZERO", "PAR"):
            raise ValueError(f"unknown curve instrument kind {self.kind!r}; use ZERO or PAR")
        if not (math.isfinite(self.tenor) and self.tenor > 0):
            raise ValueError(f"tenor_years {self.tenor} must be a positive number")
        if not math.isfinite(self.rate) or self.rate <= -0.5:
            raise ValueError(f"rate {self.rate} must be a decimal above -0.5 (0.065 means 6.5%)")
        if self.kind == "PAR" and self.frequency <= 0:
            raise ValueError(f"a PAR instrument needs a positive frequency, got {self.frequency}")

    def coupon_times(self) -> list[float]:
        n = math.ceil(self.tenor * self.frequency - 1e-9)
        return [self.tenor - j / self.frequency for j in range(n - 1, -1, -1)]

    def cash_flows(self) -> tuple[np.ndarray, np.ndarray]:
        """Times and amounts (per 1 of face) of a PAR instrument issued today.

        Coupons run back from the tenor in steps of 1/frequency. When the
        tenor is not a whole number of periods, the first period is a short
        stub and pays only for the time it covers, rate * t1, not a full
        rate / frequency: a 2.25-year semi-annual par bond pays 0.25 years of
        coupon at 0.25 years, then full coupons.
        """
        t = np.array(self.coupon_times())
        a = np.full(t.size, self.rate / self.frequency)
        if t[0] < 1.0 / self.frequency - 1e-9:
            a[0] = self.rate * t[0]
        a[-1] += 1.0
        return t, a


class ZeroCurve:
    def __init__(self, times, log_dfs):
        t = np.asarray(times, dtype=float)
        l = np.asarray(log_dfs, dtype=float)
        if t.ndim != 1 or t.size == 0 or t.size != l.size:
            raise ValueError("curve needs matching non-empty pillar arrays")
        if np.any(np.diff(t) <= 0) or t[0] <= 0:
            raise ValueError("pillar times must be positive and strictly increasing")
        if not np.all(np.isfinite(l)):
            raise ValueError("non-finite discount factors")
        self.times = np.concatenate(([0.0], t))
        self.log_dfs = np.concatenate(([0.0], l))

    def log_df(self, t):
        t = np.asarray(t, dtype=float)
        if np.any(t < 0):
            raise ValueError("curve time must be non-negative")
        inner = np.interp(t, self.times, self.log_dfs)
        slope = (self.log_dfs[-1] - self.log_dfs[-2]) / (self.times[-1] - self.times[-2])
        beyond = self.log_dfs[-1] + slope * (t - self.times[-1])
        return np.where(t > self.times[-1], beyond, inner)

    def df(self, t):
        return np.exp(self.log_df(t))

    def zero_rate(self, t):
        t = np.asarray(t, dtype=float)
        safe = np.where(t > 0, t, 1e-12)
        return -self.log_df(safe) / safe

    @classmethod
    def bootstrap(cls, instruments: list[CurveInstrument]) -> "ZeroCurve":
        if not instruments:
            raise ValueError("no curve instruments")
        insts = sorted(instruments, key=lambda i: i.tenor)
        tenors = [i.tenor for i in insts]
        dups = sorted({t for t in tenors if tenors.count(t) > 1})
        if dups:
            raise ValueError(f"duplicate curve tenors {dups}")
        times: list[float] = []
        logs: list[float] = []
        for inst in insts:
            if inst.kind == "ZERO":
                times.append(inst.tenor)
                logs.append(-inst.tenor * math.log1p(inst.rate))
                continue

            ts, amts = inst.cash_flows()

            def residual(x: float, ts=ts, amts=amts, tenor=inst.tenor) -> float:
                c = cls(times + [tenor], logs + [x])
                return float(np.dot(amts, c.df(ts)) - 1.0)

            guess = -inst.tenor * math.log1p(inst.rate)
            lo, hi = guess - 1.0, guess + 1.0
            # The bracket search is bounded. If the earlier pillars' discount factors
            # already make the coupons alone worth more than par, no discount factor
            # at this tenor fits the rate, and an unbounded search would never end.
            for _ in range(_MAX_BRACKET_STEPS):
                if residual(lo) <= 0:
                    break
                lo -= 1.0
            else:
                raise PricingError(f"PAR rate {inst.rate} at {inst.tenor}y cannot be fitted: its coupons "
                                   f"alone are worth more than par on the earlier pillars")
            for _ in range(_MAX_BRACKET_STEPS):
                if residual(hi) >= 0:
                    break
                hi += 1.0
            else:
                raise PricingError(f"PAR rate {inst.rate} at {inst.tenor}y cannot be fitted")
            root = illinois(residual, lo, hi)   # solve before mutating the pillar lists
            times.append(inst.tenor)
            logs.append(root)
        return cls(times, logs)

    def reprice(self, inst: CurveInstrument) -> float:
        if inst.kind == "ZERO":
            return float(self.df(inst.tenor)) * (1 + inst.rate) ** inst.tenor
        ts, amts = inst.cash_flows()
        return float(np.dot(amts, self.df(ts)))


def load_curve_csv(path: str | Path, notes: list[str] | None = None) -> ZeroCurve:
    """Read curve.csv. A bad row raises ValueError naming its line (the header is line 1)."""
    name = Path(path).name
    insts = []
    for r in read_csv(path, ("kind", "tenor_years", "rate"), ("frequency",), notes=notes):
        row = r.values
        try:
            if r.problem:
                raise ValueError(r.problem)
            insts.append(CurveInstrument((row.get("kind") or "").strip().upper(),
                                         _field(row, "tenor_years", float), _field(row, "rate", float),
                                         _field(row, "frequency", int, default=2)))
        except ValueError as exc:
            raise ValueError(f"{name} line {r.line}: {exc}") from None
    return ZeroCurve.bootstrap(insts)


def _field(row: dict, name: str, kind: type, default: int | None = None):
    raw = (row.get(name) or "").strip()
    if not raw:
        if default is not None:
            return default
        raise ValueError(f"{name} is missing")
    try:
        return kind(raw)
    except ValueError:
        raise ValueError(f"{name} {raw!r} is not {'a whole number' if kind is int else 'a number'}") from None


def curve_dirty_price(curve: ZeroCurve, pay_years, amounts, z: float, origin: float = 0.0) -> float:
    """Value at settlement of cash flows ``pay_years`` after settlement, discounted on the curve plus z.

    ``origin`` is the settlement date's time on the curve (years after the
    curve date). Each flow is discounted with the curve's forward discount
    factor from settlement to its payment, df(origin + t) / df(origin), and
    the spread over the same interval.
    """
    t = np.asarray(pay_years, dtype=float)
    a = np.asarray(amounts, dtype=float)
    fwd = curve.df(origin + t) / float(curve.df(origin))
    return float(np.sum(a * fwd * np.exp(-z * t)))


def z_spread(bond: Bond, curve: ZeroCurve, settle, clean_price: float, curve_date=None) -> float:
    """Continuously compounded spread over the curve that reproduces the dirty price.

    The curve's times start at ``curve_date`` (the run's as-of date). A bond
    that settles later, T+1 say, is discounted from settlement with the
    curve's forward rates, df(t_pay) / df(t_settle), not by restarting the
    curve at settlement, which would shift every pillar by the settlement
    lag. Without a curve date, or for a quote settling before it, the curve
    is read from the settlement date. Times are ACT/365F.
    """
    prof = bond.profile(settle)
    target = clean_price + prof.accrued
    if not math.isfinite(target) or target <= 0:
        raise PricingError("dirty price must be positive")
    if max(prof.pay_years) <= 0:
        raise PricingError("no future cash flows for spread")
    origin = max((settle - curve_date).days, 0) / 365.0 if curve_date is not None else 0.0
    fn = lambda z: curve_dirty_price(curve, prof.pay_years, prof.amounts, z, origin) - target  # noqa: E731
    lo, hi = -0.05, 0.05
    for _ in range(60):
        if fn(lo) > 0:
            break
        lo = lo * 2 - 0.05
    for _ in range(60):
        if fn(hi) < 0:
            break
        hi = hi * 2 + 0.05
    return illinois(fn, lo, hi, tol=1e-14)
