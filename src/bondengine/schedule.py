"""Coupon schedule generation and the notional regular-period grid.

``NotionalGrid`` gives every date a position measured in coupon periods. The
same function drives ICMA accrual on stub periods and street-convention
discount exponents, so accrual and discounting cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from fractions import Fraction
from functools import lru_cache

from .calendars import BDC, BusinessCalendar
from .dates import add_months, months_between
from .daycount import DayCount, day_count_days

VALID_FREQUENCIES = (0, 1, 2, 3, 4, 6, 12)
_MAX_PERIODS = 12 * 120  # 120 years of monthly coupons


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"

    @classmethod
    def parse(cls, value: "str | StubType") -> "StubType":
        return value if isinstance(value, StubType) else cls(str(value).strip().upper())

    @property
    def is_front(self) -> bool:
        return self in (StubType.SHORT_FRONT, StubType.LONG_FRONT)


@dataclass(frozen=True)
class Period:
    accrual_start: date   # unadjusted
    accrual_end: date     # unadjusted (except an adjusted final accrual, if requested)
    payment_date: date    # business-day adjusted
    is_stub: bool


@dataclass(frozen=True)
class NotionalGrid:
    """Regular dates ``anchor - k * months`` for every integer k.

    ``pos(x)`` is a continuous, non-decreasing map from dates to period
    counts with ``pos(anchor) == 0``. Inside one regular period it moves
    linearly in the convention's day measure (actual days, or 30/360 days).
    """
    anchor: date
    months: int
    eom: bool
    day_count: DayCount
    maturity: date | None = None   # the bond's maturity (30E/360-ISDA); the anchor is the issue date for back stubs

    def date_at(self, k: int) -> date:
        return add_months(self.anchor, -k * self.months, self.eom)

    def _days(self, a: date, b: date) -> int:
        if self.day_count.is_thirty:
            return day_count_days(self.day_count, a, b,
                                  maturity=self.maturity if self.maturity is not None else self.anchor)
        return (b - a).days

    def locate(self, x: date) -> int:
        k = -((-months_between(x, self.anchor)) // self.months)  # ceil division
        for _ in range(4 * (abs(k) + 3)):
            if self.date_at(k) > x:
                k += 1
            elif self.date_at(k - 1) <= x:
                k -= 1
            else:
                return k
        raise RuntimeError(f"grid locate failed for {x}")  # pragma: no cover

    def pos(self, x: date) -> Fraction:
        return _grid_pos(self, x)

    def positions(self, xs: list[date], exact: bool = True) -> list:
        """``pos`` for a non-decreasing list of dates in one sweep over the grid.

        ``exact=False`` returns doubles, which is the fast path used for discounting.
        """
        if not xs:
            return []
        k_hi, k_lo = self.locate(xs[0]), self.locate(xs[-1])
        grid = [self.date_at(k) for k in range(k_hi, k_lo - 2, -1)]   # ascending
        out: list[Fraction] = []
        j = 0
        prev = xs[0]
        for x in xs:
            if x < prev:
                raise ValueError("positions() needs non-decreasing dates")
            prev = x
            while grid[j + 1] <= x:
                j += 1
            k = k_hi - j
            g0 = grid[j]
            if x == g0:
                out.append(Fraction(-k) if exact else float(-k))
            elif exact:
                out.append(Fraction(-k) + Fraction(self._days(g0, x), self._days(g0, grid[j + 1])))
            else:
                out.append(-k + self._days(g0, x) / self._days(g0, grid[j + 1]))
        return out

    def year_fraction(self, a: date, b: date) -> Fraction:
        """ICMA year fraction of [a, b], including irregular periods."""
        return (self.pos(b) - self.pos(a)) * self.months / 12


@lru_cache(maxsize=262_144)
def _grid_pos(grid: NotionalGrid, x: date) -> Fraction:
    k = grid.locate(x)
    g0, g1 = grid.date_at(k), grid.date_at(k - 1)
    if x == g0:
        # A grid date is exactly k periods out. Asking the day count for zero days can
        # fail: 30E/360-ISDA moves a February month-end start to the 30th but leaves the
        # maturity date alone, so maturity-to-maturity would count -2 days.
        return Fraction(-k)
    return Fraction(-k) + Fraction(grid._days(g0, x), grid._days(g0, g1))


def _too_long(issue: date, maturity: date, frequency: int) -> str:
    return (f"schedule from issue {issue} to maturity {maturity} at frequency {frequency} has more than "
            f"{_MAX_PERIODS} coupon periods (the limit is 120 years of monthly coupons)")


def build_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    *,
    stub: StubType = StubType.SHORT_FRONT,
    eom: bool = True,
    calendar: BusinessCalendar,
    bdc: BDC = BDC.FOLLOWING,
    maturity_bdc: BDC = BDC.FOLLOWING,
    adjust_final_accrual: bool = False,
) -> tuple[Period, ...]:
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"unsupported coupon frequency {frequency}")
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")

    if frequency == 0:
        bounds = [issue, maturity]
        stubs = [False]
    else:
        m = 12 // frequency
        if stub.is_front:
            ends: list[date] = []
            k = 0
            while True:
                d = add_months(maturity, -k * m, eom)
                if d <= issue:
                    break
                ends.append(d)
                k += 1
                if k > _MAX_PERIODS:
                    raise ValueError(_too_long(issue, maturity, frequency))
            ends.reverse()
            irregular = d != issue
            if irregular and stub is StubType.LONG_FRONT and len(ends) >= 2:
                ends.pop(0)
            bounds = [issue] + ends
            stubs = [irregular] + [False] * (len(ends) - 1)
        else:
            starts: list[date] = []
            k = 0
            while True:
                d = add_months(issue, k * m, eom)
                if d >= maturity:
                    break
                starts.append(d)
                k += 1
                if k > _MAX_PERIODS:
                    raise ValueError(_too_long(issue, maturity, frequency))
            irregular = d != maturity
            if irregular and stub is StubType.LONG_BACK and len(starts) >= 2:
                starts.pop()
            bounds = starts + [maturity]
            stubs = [False] * (len(starts) - 1) + [irregular]

    periods: list[Period] = []
    n = len(bounds) - 1
    for i in range(n):
        start, end = bounds[i], bounds[i + 1]
        last = i == n - 1
        pay = calendar.adjust(end, maturity_bdc if last else bdc)
        if last and adjust_final_accrual:
            end = pay
        periods.append(Period(start, end, pay, stubs[i]))

    for a, b in zip(periods, periods[1:]):
        if b.payment_date <= a.payment_date:
            raise ValueError(f"payment dates collide after adjustment: {a.payment_date}, {b.payment_date}")
        if a.accrual_end != b.accrual_start:
            raise AssertionError("accrual periods must be contiguous")  # pragma: no cover
    return tuple(periods)


def grid_for(issue: date, maturity: date, months: int, stub: StubType, eom: bool,
             day_count: DayCount) -> NotionalGrid:
    anchor = maturity if stub.is_front else issue
    return NotionalGrid(anchor, months, eom, day_count, maturity)
