"""Market quotes: parsing and validation.

A bad quote is never priced silently. Each quote comes out either accepted
(with its mid) or rejected with every reason that applies, so a downstream
consumer can tell "no price" from "price of zero".
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Container

from .dates import parse_date
from .fileio import read_csv

QUOTE_TYPES = ("CLEAN_PRICE", "YIELD")

# Sanity bands shared by quote validation and the HTTP API, so both refuse the same inputs.
PRICE_BAND = (1.0, 500.0)      # clean price per 100 face
YIELD_BAND = (-0.10, 2.0)      # decimal yield


@dataclass(frozen=True)
class Quote:
    bond_id: str
    trade_date: date
    quote_type: str
    bid: float | None
    ask: float | None
    quantity: float | None = None   # original face amount quoted; None when not given
    source: str = ""
    bid_raw: str = ""          # the quoted text, kept so the mid can be formed exactly
    ask_raw: str = ""


@dataclass(frozen=True)
class ValidationConfig:
    as_of: date
    max_staleness_days: int = 5
    min_price: float = PRICE_BAND[0]   # per 100 face
    max_price: float = PRICE_BAND[1]
    min_yield: float = YIELD_BAND[0]
    max_yield: float = YIELD_BAND[1]
    max_relative_spread: float = 0.05  # (ask - bid) / mid on price quotes
    max_yield_spread: float = 0.005    # bid yield - ask yield on yield quotes (50 bp)
    # Trade-print screen (see scripts/screen_study.py for where these come from):
    max_trade_price_mads: float = 8.0         # robust standard deviations of log price from the bond's median
    max_trade_price_deviation: float = 4.0    # backstop: five times, or a fifth of, the median price

    def __post_init__(self) -> None:
        # Checked up front: a threshold given as text, or a band that is upside
        # down, would otherwise fail deep inside quote validation or silently
        # reject every quote in the book.
        if not isinstance(self.as_of, date):
            raise ValueError(f"as_of must be a date, got {self.as_of!r}")
        s = self.max_staleness_days
        if isinstance(s, bool) or not isinstance(s, int) or s < 0:
            raise ValueError(f"max_staleness_days must be a whole number of days, 0 or more, got {s!r}")
        for name in ("min_price", "max_price", "min_yield", "max_yield", "max_relative_spread",
                     "max_yield_spread", "max_trade_price_deviation", "max_trade_price_mads"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a number, got {v!r}")
        if not 0 < self.min_price < self.max_price:
            raise ValueError(f"price band needs 0 < min_price < max_price, "
                             f"got [{self.min_price}, {self.max_price}]")
        if not self.min_yield < self.max_yield:
            raise ValueError(f"yield band needs min_yield < max_yield, got [{self.min_yield}, {self.max_yield}]")
        for name in ("max_relative_spread", "max_yield_spread", "max_trade_price_deviation",
                     "max_trade_price_mads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be above 0, got {getattr(self, name)!r}")


@dataclass
class QuoteCheck:
    quote: Quote | None
    row: int
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mid: float | None = None
    bond_id: str = ""          # as written, for rows that did not parse into a Quote

    @property
    def ok(self) -> bool:
        return not self.reasons and self.mid is not None


def yield_hint(y: float, hi: float) -> str:
    """A hint for the commonest yield mistake: 8 sent for 8%."""
    return " (yields are decimals: 0.08 means 8%)" if hi < y <= 100 else ""


def _num(raw: str | None, name: str) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} {raw.strip()!r} is not a number") from None


def _trade_date(raw: str | None):
    try:
        return parse_date(raw or "")
    except ValueError:
        raise ValueError(f"trade_date {(raw or '').strip()!r} is not a YYYY-MM-DD date") from None


def parse_quote_row(row: dict[str, str]) -> Quote:
    qt = (row.get("quote_type") or "").strip().upper()   # blank is refused in validate, never guessed
    return Quote(
        bond_id=(row.get("bond_id") or "").strip(),
        trade_date=_trade_date(row.get("trade_date")),
        quote_type=qt,
        bid=_num(row.get("bid"), "bid"),
        ask=_num(row.get("ask"), "ask"),
        quantity=_num(row.get("quantity"), "quantity"),
        source=(row.get("source") or "").strip(),
        bid_raw=(row.get("bid") or "").strip(),
        ask_raw=(row.get("ask") or "").strip(),
    )


def _exact_side(raw: str, value: float) -> Fraction:
    try:
        d = Decimal(raw)
        if d.is_finite() and float(d) == value:
            return Fraction(d)
    except InvalidOperation:
        pass
    return Fraction(Decimal(repr(value)))


def exact_mid(q: Quote) -> Fraction:
    """Mid of the quoted sides as an exact rational: (98.0203 + 98.1600) / 2 = 98.09015 exactly."""
    sides = [_exact_side(raw, v) for raw, v in ((q.bid_raw, q.bid), (q.ask_raw, q.ask)) if v is not None]
    if not sides:
        raise ValueError("no bid or ask")
    return sum(sides, Fraction(0)) / len(sides)


def load_quotes_csv(path: str | Path, notes: list[str] | None = None) -> list[QuoteCheck]:
    """Parse every row. A row that fails to parse becomes a rejected check."""
    out = []
    for r in read_csv(path, ("bond_id", "trade_date", "quote_type", "bid", "ask"), ("quantity", "source"),
                      notes=notes):
        if r.problem:
            out.append(QuoteCheck(None, r.line, reasons=[r.problem], bond_id=r.values["bond_id"].strip()))
            continue
        try:
            out.append(QuoteCheck(parse_quote_row(r.values), r.line))
        except (ValueError, TypeError) as exc:
            out.append(QuoteCheck(None, r.line, reasons=[f"unparseable row: {exc}"],
                                  bond_id=r.values["bond_id"].strip()))
    return out


def validate(check: QuoteCheck, known_ids: Container[str], cfg: ValidationConfig) -> QuoteCheck:
    q = check.quote
    if q is None:
        return check
    r = check.reasons
    if q.bond_id not in known_ids:
        r.append(f"unknown bond_id {q.bond_id!r}")
    if not q.quote_type:
        r.append("quote_type is missing; use CLEAN_PRICE or YIELD")
        return check
    if q.quote_type not in QUOTE_TYPES:
        r.append(f"unknown quote_type {q.quote_type!r}; use CLEAN_PRICE or YIELD")
        return check
    if q.trade_date > cfg.as_of:
        r.append(f"trade_date {q.trade_date} is after as-of {cfg.as_of}")
    elif (cfg.as_of - q.trade_date).days > cfg.max_staleness_days:
        r.append(f"stale quote ({(cfg.as_of - q.trade_date).days} days old, max {cfg.max_staleness_days} days)")
    if q.quantity is not None and not (math.isfinite(q.quantity) and q.quantity > 0):
        r.append(f"quantity {q.quantity:g} must be a positive face amount (leave it blank for none)")

    named = [(n, s) for n, s in (("bid", q.bid), ("ask", q.ask)) if s is not None]
    sides = [s for _, s in named]
    if not sides:
        r.append("no bid or ask")
        return check
    not_finite = [n for n, s in named if not math.isfinite(s)]
    if not_finite:
        r.append(f"{' and '.join(not_finite)} is not a finite number")
        return check
    is_price = q.quote_type == "CLEAN_PRICE"
    lo, hi = (cfg.min_price, cfg.max_price) if is_price else (cfg.min_yield, cfg.max_yield)
    for n, s in named:
        if not lo <= s <= hi:
            r.append(f"{n} {'price' if is_price else 'yield'} {s} outside sanity band [{lo}, {hi}]"
                     + ("" if is_price else yield_hint(s, hi)))
    if q.bid is not None and q.ask is not None:
        crossed = q.bid > q.ask if is_price else q.bid < q.ask   # bid yield sits above ask yield
        if crossed:
            r.append(f"crossed market bid={q.bid} ask={q.ask}")
        mid = 0.5 * (q.bid + q.ask)
        if is_price and mid > 0 and (q.ask - q.bid) / mid > cfg.max_relative_spread:
            r.append(f"bid/ask spread {(q.ask - q.bid) / mid:.2%} too wide (max {cfg.max_relative_spread:.2%})")
        if not is_price and q.bid - q.ask > cfg.max_yield_spread:
            r.append(f"bid/ask yield spread {(q.bid - q.ask) * 1e4:.1f} bp too wide "
                     f"(max {cfg.max_yield_spread * 1e4:.1f} bp)")
    else:
        # A mid needs both sides; one side alone is a bid or an offer, not a market.
        have = "bid" if q.bid is not None else "ask"
        r.append(f"one-sided quote ({have} only): a two-sided market is needed for a mid")
        mid = None
    if not r:
        check.mid = mid
    return check


@dataclass(frozen=True)
class Benchmark:
    """A benchmark yield series (e.g. the 10-year government bond), one close a date.

    It is the demand estimator's instrument: the market-wide yield moves a
    bond's price through its duration but is not moved by demand for that one
    bond. ``on(d)`` is the last close on or before ``d``.
    """
    dates: tuple[date, ...]
    yields: tuple[float, ...]
    name: str = "benchmark.csv"

    def on(self, d: date) -> tuple[date, float] | None:
        i = bisect.bisect_right(self.dates, d)
        return None if i == 0 else (self.dates[i - 1], self.yields[i - 1])


def load_benchmark_csv(path: str | Path, cfg: ValidationConfig) -> Benchmark:
    """Read ``date,yield`` rows (decimal yields, e.g. 0.0652). Any bad row stops the run, naming the line.

    A broken instrument series would quietly bias every elasticity, so unlike a
    bad quote it is not skipped.
    """
    name = Path(path).name
    seen: dict[date, int] = {}
    pairs: list[tuple[date, float]] = []
    for row in read_csv(path, ("date", "yield"), other_columns=True, comments=True):
        where = f"{name} line {row.line}"
        if row.problem:
            raise ValueError(f"{where}: {row.problem}")
        d = parse_date(row.values["date"], f"{where}: date")
        y = _num(row.values["yield"], f"{where}: yield")
        if y is None or not math.isfinite(y):
            raise ValueError(f"{where}: yield must be a finite number, got {row.values['yield']!r}")
        if not cfg.min_yield <= y <= cfg.max_yield:
            raise ValueError(f"{where}: yield {y} outside sanity band [{cfg.min_yield}, {cfg.max_yield}]"
                             + yield_hint(y, cfg.max_yield))
        if d in seen:
            raise ValueError(f"{where}: {d} already has a yield on line {seen[d]}")
        seen[d] = row.line
        pairs.append((d, y))
    if not pairs:
        raise ValueError(f"{name} has a header but no rows")
    pairs.sort()
    return Benchmark(tuple(d for d, _ in pairs), tuple(y for _, y in pairs), name)
