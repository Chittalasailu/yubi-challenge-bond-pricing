"""Day-count conventions.

Every year fraction is returned as an exact ``fractions.Fraction``. Floats
appear only once cash flows are discounted, so an accrued-interest amount never
carries binary rounding error from the day count.

References: ISDA 2006 Definitions s.4.16 and ICMA Rule 251. ACT/ACT-SEBI follows
the SEBI rule for Indian non-convertible debentures: the denominator is 366
when a 29-Feb falls in the one-year window that ends on the coupon date, and
365 otherwise.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, contains_feb29, days_in_month, is_leap


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_ACT_SEBI = "ACT/ACT-SEBI"
    THIRTY_360_US = "30/360"            # ISDA 4.16(f) Bond Basis
    THIRTY_E_360 = "30E/360"            # ISDA 4.16(g) Eurobond Basis
    THIRTY_E_360_ISDA = "30E/360-ISDA"  # ISDA 4.16(h)

    @classmethod
    def parse(cls, value: "str | DayCount") -> "DayCount":
        if isinstance(value, DayCount):
            return value
        key = str(value).strip().upper().replace(" ", "").replace("ACTUAL", "ACT")
        alias = _ALIASES.get(key)
        if alias is not None:
            return alias
        for member in cls:
            if member.value.replace(" ", "") == key:
                return member
        raise ValueError(f"unknown day-count convention: {value!r}")

    @property
    def is_thirty(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)


_ALIASES = {
    "ACT/365": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,   # bond-market default meaning
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTISMA": DayCount.ACT_ACT_ICMA,
    "30/360US": DayCount.THIRTY_360_US,
    "BONDBASIS": DayCount.THIRTY_360_US,
    "30E/360ISDA": DayCount.THIRTY_E_360_ISDA,
    "EUROBONDBASIS": DayCount.THIRTY_E_360,
}


def _is_last_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def day_count_days(dc: DayCount, d1: date, d2: date, maturity: date | None = None) -> int:
    """Day numerator of the convention (calendar days, or 30/360 days)."""
    if not dc.is_thirty:
        return (d2 - d1).days
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dc is DayCount.THIRTY_360_US:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    elif dc is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # 30E/360 ISDA
        if dd1 == 31 or _is_last_of_feb(d1):
            dd1 = 30
        if dd2 == 31 or (_is_last_of_feb(d2) and d2 != maturity):
            dd2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def sebi_denominator(period_end: date) -> int:
    one_year_back = add_months(period_end, -12)
    return 366 if contains_feb29(one_year_back, period_end) else 365


def _terms(dc: DayCount, d1: date, d2: date, ref_start: date | None, ref_end: date | None,
           frequency: int | None, maturity: date | None) -> list[tuple[int, int]]:
    """Year fraction for d1 <= d2 as a sum of integer ratios (numerator, denominator)."""
    if d1 == d2:
        return []
    if dc is DayCount.ACT_360:
        return [((d2 - d1).days, 360)]
    if dc is DayCount.ACT_365F:
        return [((d2 - d1).days, 365)]
    if dc is DayCount.ACT_ACT_ISDA:
        out = []
        cur = d1
        while cur < d2:
            seg_end = min(date(cur.year + 1, 1, 1), d2)
            out.append(((seg_end - cur).days, 366 if is_leap(cur.year) else 365))
            cur = seg_end
        return out
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
        if not (ref_start <= d1 and d2 <= ref_end):
            raise ValueError("ACT/ACT-ICMA period must lie inside its reference period")
        return [((d2 - d1).days, frequency * (ref_end - ref_start).days)]
    if dc is DayCount.ACT_ACT_SEBI:
        return [((d2 - d1).days, sebi_denominator(ref_end or d2))]
    return [(day_count_days(dc, d1, d2, maturity), 360)]


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    maturity: date | None = None,
) -> Fraction:
    """Exact year fraction between d1 and d2 (negative if d2 < d1).

    ACT/ACT-ICMA needs the regular reference period [ref_start, ref_end]
    containing [d1, d2] and the coupon frequency. Irregular (stub) periods
    are handled by :class:`bondengine.schedule.NotionalGrid`, which splits
    them into notional regular periods.
    """
    sign = 1
    if d2 < d1:
        d1, d2, sign = d2, d1, -1
    total = sum((Fraction(n, d) for n, d in _terms(dc, d1, d2, ref_start, ref_end, frequency, maturity)),
                Fraction(0))
    return sign * total


def year_fraction_float(dc: DayCount, d1: date, d2: date, *, ref_start: date | None = None,
                        ref_end: date | None = None, frequency: int | None = None,
                        maturity: date | None = None) -> float:
    """Same as :func:`year_fraction` as a double: each ratio is rounded once."""
    sign = 1.0
    if d2 < d1:
        d1, d2, sign = d2, d1, -1.0
    return sign * sum(n / d for n, d in _terms(dc, d1, d2, ref_start, ref_end, frequency, maturity))
