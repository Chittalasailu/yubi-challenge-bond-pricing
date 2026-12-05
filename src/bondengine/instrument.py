"""Term sheets, cash-flow generation and settlement-time discount profiles."""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, fields
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from fractions import Fraction
from functools import cached_property
from typing import Any

from .calendars import BDC, BusinessCalendar, get_calendar
from .daycount import DayCount, year_fraction, year_fraction_float
from .dates import parse_date
from .fileio import split_unknown
from .schedule import VALID_FREQUENCIES, NotionalGrid, Period, StubType, build_schedule, grid_for

# Settlement lags and record-date windows are a few business days in every
# market. A larger value is a data error, and an unbounded one would walk the
# calendar past year 9999.
MAX_LAG_BUSINESS_DAYS = 30


class YieldConvention(str, Enum):
    STREET = "STREET"   # ICMA periodic compounding, fractional first period
    XIRR = "XIRR"       # annual compounding on actual/365 payment dates (Indian corporate)

    @classmethod
    def parse(cls, value: "str | YieldConvention") -> "YieldConvention":
        return value if isinstance(value, YieldConvention) else cls(str(value).strip().upper())


def _dec(value: Any, name: str) -> Decimal:
    if isinstance(value, float):
        value = repr(value)  # avoid binary-float expansion like 0.07849999...
    try:
        d = Decimal(str(value).strip())
    except (InvalidOperation, AttributeError):
        raise ValueError(f"{name}: not a number: {value!r}") from None
    if not d.is_finite():
        raise ValueError(f"{name}: must be finite")
    return d


def _int(value: Any, name: str) -> int:
    """Whole number from a JSON int or digit string. Booleans and 2.7 are refused, not truncated."""
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected an integer, got a boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"{name}: expected an integer, got {value!r}")
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            raise ValueError(f"{name}: expected an integer, got {value!r}") from None
    raise ValueError(f"{name}: expected an integer, got {type(value).__name__}")


def _bool(value: Any, name: str) -> bool:
    """JSON true/false, or the strings "true"/"false". "false" is never read as True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"{name}: expected true or false, got {value!r}")


def _shown(value: Any) -> str:
    """A bad input as the user wrote it (JSON), shortened for an error message."""
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _dated_pairs(raw: Any, name: str) -> tuple[tuple[date, Decimal], ...]:
    """``[[date, value], ...]``, or ``{"date": ..., "value": ...}`` objects; anything else is named and refused."""
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name}: expected a list of [date, value] pairs, got {_shown(raw)}")
    out = []
    for k, item in enumerate(raw, 1):
        if isinstance(item, dict) and set(item) == {"date", "value"}:
            d, v = item["date"], item["value"]
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            d, v = item
        else:
            raise ValueError(f"{name} entry {k}: expected [date, value] or "
                             f"{{\"date\": ..., \"value\": ...}}, got {_shown(item)}")
        out.append((parse_date(d, f"{name} entry {k} date"), _dec(v, f"{name} entry {k} value")))
    out.sort(key=lambda p: p[0])
    if len({d for d, _ in out}) != len(out):
        raise ValueError(f"{name}: duplicate dates")
    return tuple(out)


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    issuer: str = ""
    currency: str = "INR"
    face_value: Decimal = Decimal(100)
    redemption: Decimal = Decimal(100)          # % of outstanding repaid at maturity
    bdc: BDC = BDC.FOLLOWING
    maturity_bdc: BDC = BDC.FOLLOWING
    calendar: str = "WEEKENDS"
    settlement_lag: int = 1
    ex_coupon_days: int = 0                     # business days before payment date
    stub: StubType = StubType.SHORT_FRONT
    eom: bool = True
    yield_convention: YieldConvention = YieldConvention.STREET
    yield_frequency: int = 0                    # 0 -> coupon frequency (or 1 for zeros)
    adjust_final_accrual: bool = False
    coupon_steps: tuple[tuple[date, Decimal], ...] = ()
    amortization: tuple[tuple[date, Decimal], ...] = ()   # % of original face
    call_schedule: tuple[tuple[date, Decimal], ...] = ()  # call price % of outstanding

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise ValueError("bond_id is required")
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"maturity {self.maturity_date} must be after issue {self.issue_date}")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"unsupported frequency {self.frequency}; use one of {list(VALID_FREQUENCIES)}")
        if self.yield_frequency not in VALID_FREQUENCIES:
            raise ValueError(f"unsupported yield_frequency {self.yield_frequency}; "
                             f"use one of {list(VALID_FREQUENCIES)}")
        if self.face_value <= 0:
            raise ValueError(f"face_value {self.face_value} must be positive")
        if self.redemption <= 0:
            raise ValueError(f"redemption {self.redemption} must be positive")
        rates = [self.coupon_rate] + [r for _, r in self.coupon_steps]
        if any(r < 0 or r > 1 for r in rates):
            raise ValueError(f"coupon rates must be decimals in [0, 1] (0.0785 means 7.85%), "
                             f"got {[str(r) for r in rates]}")
        if self.frequency == 0 and any(r != 0 for r in rates):
            raise ValueError("frequency 0 is reserved for zero-coupon bonds, but the coupon rate is not 0")
        stray_steps = [str(d) for d, _ in self.coupon_steps
                       if not self.issue_date < d < self.maturity_date]
        if stray_steps:
            raise ValueError(f"coupon_steps dates {stray_steps} must fall strictly between "
                             f"issue {self.issue_date} and maturity {self.maturity_date}")
        for name in ("settlement_lag", "ex_coupon_days"):
            lag = getattr(self, name)
            if not 0 <= lag <= MAX_LAG_BUSINESS_DAYS:
                raise ValueError(f"{name} must be between 0 and "
                                 f"{MAX_LAG_BUSINESS_DAYS} business days, got {lag}")
        amortised = sum((p for _, p in self.amortization), Decimal(0))
        if amortised >= 100:
            raise ValueError(f"amortization totals {amortised}% of face; it must stay below 100% "
                             f"to leave a final redemption")
        if any(p <= 0 for _, p in self.amortization):
            raise ValueError("amortization amounts must be positive")
        if any(p <= 0 for _, p in self.call_schedule):
            raise ValueError("call prices must be positive")

    @property
    def effective_yield_frequency(self) -> int:
        return self.yield_frequency or self.frequency or 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any], ignored: list[str] | None = None) -> "TermSheet":
        """Parse and validate a term sheet.

        A field that looks like a misspelt or abbreviated known one
        (``coupon_rat``, ``cpn``) is refused, since dropping it would price a
        different bond. Any other unknown field (``isin``, ``rating``) is
        metadata: it is not used, and its name is appended to ``ignored``.
        """
        known = {f.name for f in fields(cls)}
        extra, misspelt = split_unknown(sorted(map(str, raw)), known)
        if misspelt:
            hints = ", ".join(f"{k!r} -> {v!r}?" for k, v in misspelt.items())
            raise ValueError(f"unknown term-sheet fields: {list(misspelt)} (did you mean {hints})")
        if ignored is not None:
            ignored.extend(extra)
        for req in ("bond_id", "issue_date", "maturity_date", "frequency", "day_count"):
            if req not in raw:
                raise ValueError(f"term sheet missing {req!r}")
        r = {k: v for k, v in raw.items() if k in known}
        r["issue_date"] = parse_date(r["issue_date"], "issue_date")
        r["maturity_date"] = parse_date(r["maturity_date"], "maturity_date")
        r["frequency"] = _int(r["frequency"], "frequency")
        # A coupon bond with no rate is a data error, not a 0% bond. Only a
        # zero-coupon bond (frequency 0) may leave coupon_rate out.
        if "coupon_rate" not in r and r["frequency"] != 0:
            raise ValueError(f"term sheet missing 'coupon_rate' (required when frequency is {r['frequency']})")
        r["coupon_rate"] = _dec(r.get("coupon_rate", 0), "coupon_rate")
        r["day_count"] = DayCount.parse(r["day_count"])
        for k in ("face_value", "redemption"):
            if k in r:
                r[k] = _dec(r[k], k)
        for k in ("bdc", "maturity_bdc"):
            if k in r:
                r[k] = BDC.parse(r[k])
        if "stub" in r:
            r["stub"] = StubType.parse(r["stub"])
        if "yield_convention" in r:
            r["yield_convention"] = YieldConvention.parse(r["yield_convention"])
        for k in ("settlement_lag", "ex_coupon_days", "yield_frequency"):
            if k in r:
                r[k] = _int(r[k], k)
        for k in ("eom", "adjust_final_accrual"):
            if k in r:
                r[k] = _bool(r[k], k)
        for k in ("bond_id", "issuer", "currency", "calendar"):
            if k in r and not isinstance(r[k], str):
                raise ValueError(f"{k}: expected a string")
            if k in r:
                r[k] = r[k].strip()   # " X " must match quotes and trades for "X"
        for k in ("coupon_steps", "amortization", "call_schedule"):
            if k in r:
                r[k] = _dated_pairs(r[k], k)
        return cls(**r)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Enum):
                v = v.value
            elif isinstance(v, (date, Decimal)):
                v = str(v)
            elif isinstance(v, tuple):
                v = [[str(d), str(x)] for d, x in v]
            out[f.name] = v
        return out


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional: Fraction      # outstanding during the accrual period
    rate: Fraction
    year_fraction: Fraction
    interest: Fraction
    principal: Fraction

    @property
    def amount(self) -> Fraction:
        return self.interest + self.principal


@dataclass(frozen=True)
class DiscountProfile:
    """Everything the numeric kernels need, per 100 of buyer's outstanding notional."""
    settlement: date
    workout_date: date
    times: tuple[float, ...]          # discount exponents (periods for STREET, years for XIRR)
    amounts: tuple[float, ...]
    pay_years: tuple[float, ...]      # ACT/365F years to payment date (curve discounting)
    frequency: int                    # compounding frequency of the yield
    accrued: float
    accrued_exact: Fraction
    outstanding: Fraction
    ex_coupon: bool


class Bond:
    """An instrument built from a term sheet: schedule, cash flows, conventions.

    Two arithmetic paths share one schedule:
      * a double-precision path (built eagerly) feeds discounting and risk;
      * an exact rational path (built lazily) gives the cash-flow report,
        accrued interest and settlement amounts, where money changes hands.
    The tests check that the two paths agree to within 1e-12.
    """

    def __init__(self, ts: TermSheet, calendar: BusinessCalendar | None = None):
        self.ts = ts
        self.calendar = calendar or get_calendar(ts.calendar)
        self.periods: tuple[Period, ...] = build_schedule(
            ts.issue_date, ts.maturity_date, ts.frequency, stub=ts.stub, eom=ts.eom,
            calendar=self.calendar, bdc=ts.bdc, maturity_bdc=ts.maturity_bdc,
            adjust_final_accrual=ts.adjust_final_accrual,
        )
        self.coupon_grid: NotionalGrid | None = (
            grid_for(ts.issue_date, ts.maturity_date, 12 // ts.frequency, ts.stub, ts.eom, ts.day_count)
            if ts.frequency else None
        )
        yf = ts.effective_yield_frequency
        self.yield_frequency = yf
        self.yield_grid = grid_for(ts.issue_date, ts.maturity_date, 12 // yf, ts.stub, ts.eom, ts.day_count)
        n = len(self.periods)
        last = n - 1
        self._starts = [p.accrual_start for p in self.periods]
        self._ends = [p.accrual_end for p in self.periods]
        self._pay = [p.payment_date for p in self.periods]

        # Exact notional / principal per period (Fractions are only created at amortisation dates).
        face = Fraction(ts.face_value)
        amort = {d: Fraction(p) / 100 * face for d, p in ts.amortization}
        stray = sorted(set(amort) - set(self._ends[:-1]))
        if stray:
            raise ValueError(f"amortization dates {[str(d) for d in stray]} are not coupon dates before maturity")
        zero = Fraction(0)
        notionals, principals = [], []
        outstanding = face
        for i in range(n):
            notionals.append(outstanding)
            pr = outstanding * Fraction(ts.redemption) / 100 if i == last else amort.get(self._ends[i], zero)
            principals.append(pr)
            outstanding = outstanding - pr if pr else outstanding
        self._notional = tuple(notionals)
        self._principal = tuple(principals)

        # Coupon rates. A step date applies from that date: a step inside a
        # period splits its accrual, the old rate before the date and the new
        # rate from it.
        rates = [Fraction(ts.coupon_rate)] + [Fraction(r) for _, r in ts.coupon_steps]
        rates_f = [float(r) for r in rates]
        self._step_dates = [d for d, _ in ts.coupon_steps]
        self._rate_idx = tuple(bisect.bisect_right(self._step_dates, s) for s in self._starts)
        self._rates = rates
        self._split = tuple(any(a < d < b for d in self._step_dates) for a, b in zip(self._starts, self._ends))

        # ACT/ACT-ICMA accrues on the notional grid in every period. In the
        # 30/360 family a regular period (both ends on the grid, one period
        # apart) pays exactly rate / frequency, as the market pays it: by day
        # count alone a month-end bond would pay 178 and 183 days
        # (Aug 31 -> Feb 28 -> Aug 31) on alternate coupons. Accrued interest
        # inside such a period stays 30/360 days / 360, capped at the coupon.
        # Stubs keep the plain 30/360 day count.
        self._icma = ts.day_count is DayCount.ACT_ACT_ICMA and self.coupon_grid is not None
        if self.coupon_grid is not None and (self._icma or ts.day_count.is_thirty):
            pos = self.coupon_grid.positions([self._starts[0]] + self._ends, exact=False)
            on_grid = [self._icma or (pos[i] == round(pos[i]) and pos[i + 1] - pos[i] == 1.0) for i in range(n)]
        else:
            pos, on_grid = None, [False] * n
        self._fixed_coupon = tuple(g and not self._icma for g in on_grid)

        # Double-precision cash flows.
        per_year = self.coupon_grid.months / 12 if self.coupon_grid is not None else 0.0
        if ts.frequency == 0:
            yfs = [0.0] * n
        else:
            yfs = [(pos[i + 1] - pos[i]) * per_year if on_grid[i] else
                   year_fraction_float(ts.day_count, a, b, ref_end=b, maturity=ts.maturity_date)
                   for i, (a, b) in enumerate(zip(self._starts, self._ends))]
        notional_f, principal_f, prev, prev_f = [], [], None, 0.0
        for x, pr in zip(notionals, principals):
            if x is not prev:
                prev, prev_f = x, float(x)
            notional_f.append(prev_f)
            principal_f.append(float(pr) if pr else 0.0)
        self._amount_f = tuple((float(self._interest_exact(i)) if self._split[i] else
                                notional_f[i] * rates_f[self._rate_idx[i]] * yfs[i]) + principal_f[i]
                               for i in range(n))
        self._end_pos = tuple(self.yield_grid.positions(self._ends, exact=False))
        self._ex_dates = tuple(
            self.calendar.add_business_days(d, -ts.ex_coupon_days) if ts.ex_coupon_days else None
            for d in self._pay
        )
        # A record date on or before the previous payment would put two coupons
        # inside the ex window at once; each period holds only its own coupon.
        for k in range(1, n):
            if self._ex_dates[k] is not None and self._ex_dates[k] <= self._pay[k - 1]:
                raise ValueError(f"ex_coupon_days {ts.ex_coupon_days}: the record date {self._ex_dates[k]} of "
                                 f"the coupon paid {self._pay[k]} is on or before the previous payment "
                                 f"{self._pay[k - 1]}; the ex-coupon window must be shorter than a coupon period")
        ends = {d: i for i, d in enumerate(self._ends)}
        self._call_index: list[tuple[date, int, Fraction]] = []
        for d, px in ts.call_schedule:
            i = ends.get(d)
            if i is None or i == last:
                raise ValueError(f"call date {d} must be a coupon date before maturity")
            self._call_index.append((d, i, Fraction(px) / 100))

    @property
    def bond_id(self) -> str:
        return self.ts.bond_id

    # ---------------------------------------------------------------- accrual
    def _yf(self, i: int, start: date, end: date, grid: bool = False) -> Fraction:
        """Year fraction of [start, end] inside period i: on the notional grid (ICMA, or when
        ``grid``), else by the day count."""
        ts = self.ts
        if ts.frequency == 0:
            return Fraction(0)
        if grid or self._icma:
            return self.coupon_grid.year_fraction(start, end)
        return year_fraction(ts.day_count, start, end, ref_end=self._ends[i], maturity=ts.maturity_date)

    def _rate_years(self, i: int, upto: date, grid: bool = False) -> Fraction:
        """Sum of rate * year fraction over [accrual start, upto] of period i, split at step dates."""
        start, end = self._starts[i], self._ends[i]
        if not self._split[i]:
            return self._rates[self._rate_idx[i]] * self._yf(i, start, upto, grid)
        cuts = [start] + [d for d in self._step_dates if start < d < end] + [end]
        total = Fraction(0)
        for a, b in zip(cuts, cuts[1:]):
            if a >= upto:
                break
            total += self._rates[bisect.bisect_right(self._step_dates, a)] * self._yf(i, a, min(b, upto), grid)
        return total

    def _interest_exact(self, i: int, upto: date | None = None) -> Fraction:
        """Exact interest of period i on its notional, from accrual start to ``upto`` (default: the end)."""
        end = self._ends[i]
        upto = end if upto is None else upto
        if self._fixed_coupon[i]:        # 30/360 regular period: coupon is rate / frequency
            full = self._rate_years(i, end, grid=True)
            part = full if upto == end else min(self._rate_years(i, upto), full)
            return self._notional[i] * part
        return self._notional[i] * self._rate_years(i, upto)

    @cached_property
    def cashflows(self) -> tuple[CashFlow, ...]:
        """Exact (rational) cash-flow schedule."""
        out = []
        for i, p in enumerate(self.periods):
            yf = self._yf(i, p.accrual_start, p.accrual_end, grid=self._fixed_coupon[i])
            interest = self._interest_exact(i)
            rate = self._rates[self._rate_idx[i]]
            if self._split[i] and yf:
                rate = interest / (self._notional[i] * yf)   # the period's average rate across the step
            out.append(CashFlow(p.accrual_start, p.accrual_end, p.payment_date, self._notional[i], rate, yf,
                                interest, self._principal[i]))
        return tuple(out)

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.add_business_days(trade_date, self.ts.settlement_lag)

    def _period_index(self, settle: date) -> int:
        if settle < self.ts.issue_date:
            raise ValueError(f"settlement {settle} precedes issue {self.ts.issue_date}")
        i = bisect.bisect_right(self._ends, settle)
        if i >= len(self._ends):
            raise ValueError(f"settlement {settle} is on or after the final accrual end {self._ends[-1]} "
                             f"(maturity {self.ts.maturity_date}): the bond has no cash flows left")
        return i

    def _is_ex(self, i: int, settle: date) -> bool:
        """True if period i's payment goes to the seller.

        That happens inside the record-date window, and also when a PRECEDING
        or MODIFIED_FOLLOWING adjustment moves the payment to a date on or
        before settlement while the accrual period is still running (a coupon
        due Sunday 31st is paid Friday 29th; a buyer settling on the 29th
        does not receive it). Accrued interest then goes negative, as in an
        ex-coupon trade.
        """
        if settle >= self._pay[i]:
            return True
        ex_date = self._ex_dates[i]
        return ex_date is not None and settle >= ex_date

    def accrued_interest(self, settle: date) -> tuple[Fraction, bool]:
        """Exact accrued interest in currency units, and the ex-coupon flag.

        Cum-coupon, it is the interest earned so far on the period's notional.
        Ex-coupon it is negative: the interest from settlement to the period
        end, which the seller collects. When that payment also repays
        principal, the buyer holds only the notional left after it (the
        seller gets the repayment too), so the rebate is on that notional.
        """
        i = self._period_index(settle)
        ai = self._interest_exact(i, settle)
        ex = self._is_ex(i, settle)
        if ex:
            ai -= self._interest_exact(i)
            if self._principal[i] and i + 1 < len(self._notional):
                ai = ai * self._notional[i + 1] / self._notional[i]
        return ai, ex

    # ------------------------------------------------------------- profiles
    def workout_dates(self, settle: date) -> list[date | None]:
        """None means maturity; call dates still in the buyer's future follow."""
        i = self._period_index(settle)
        first = i + 1 if self._is_ex(i, settle) else i
        return [None] + [d for d, j, _ in self._call_index if j >= first]

    def profile(self, settle: date, call_date: date | None = None) -> DiscountProfile:
        i = self._period_index(settle)
        ai, ex = self.accrued_interest(settle)
        first = i + 1 if ex else i
        n = len(self._ends)
        if first >= n:
            raise ValueError(f"final payment is ex-coupon or already paid at settlement "
                             f"{settle}; no buyer cash flows")
        last = n - 1
        call_px = None
        if call_date is not None:
            match = [(j, px) for d, j, px in self._call_index if d == call_date]
            if not match or match[0][0] < first:
                raise ValueError(f"{call_date} is not an available call date")
            last, call_px = match[0]
        outstanding = self._notional[first]
        scale = Fraction(100) / outstanding
        scale_f = float(scale)
        street = self.ts.yield_convention is YieldConvention.STREET
        s_pos = self.yield_grid.pos(settle) if street else None
        s_pos_f = float(s_pos) if street else 0.0
        times, amounts, pay_years = [], [], []
        for j in range(first, last + 1):
            amt = self._amount_f[j]
            if call_px is not None and j == last:
                amt += float((self._notional[j] - self._principal[j]) * call_px)
            pay_t = max((self._pay[j] - settle).days, 0) / 365.0
            t = self._end_pos[j] - s_pos_f if street else pay_t
            times.append(t if t > 0.0 else 0.0)
            amounts.append(amt * scale_f)
            pay_years.append(pay_t)
        acc = ai * scale
        return DiscountProfile(
            settlement=settle,
            workout_date=self._ends[last],
            times=tuple(times), amounts=tuple(amounts), pay_years=tuple(pay_years),
            frequency=self.yield_frequency if street else 1,
            accrued=float(acc), accrued_exact=acc, outstanding=outstanding, ex_coupon=ex,
        )


def bond_from_dict(raw: dict[str, Any], calendar: BusinessCalendar | None = None) -> Bond:
    return Bond(TermSheet.from_dict(raw), calendar)
