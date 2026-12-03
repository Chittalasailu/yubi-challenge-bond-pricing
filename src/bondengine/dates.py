"""Calendar-month arithmetic used by schedules and day counts.

Every schedule date is computed from a fixed anchor (``anchor +/- k * months``)
rather than by repeated stepping. Repeated stepping drifts: 31-Jan -> 28-Feb ->
28-Mar loses the month-end, which silently changes accrual periods.
"""
from __future__ import annotations

from datetime import date

_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    return 29 if month == 2 and is_leap(year) else _DAYS[month - 1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by a whole number of months.

    The day is clamped to the target month's length. With ``eom=True`` and
    ``d`` on a month end, the result is also a month end (30-Jun + 6M = 31-Dec).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    if year < 1 or year > 9999:
        raise ValueError(f"date arithmetic out of range: {d} {months:+d}M")
    last = days_in_month(year, month)
    if eom and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def months_between(a: date, b: date) -> int:
    """Whole calendar months from a to b, ignoring the day of month."""
    return (b.year - a.year) * 12 + (b.month - a.month)


def contains_feb29(start_exclusive: date, end_inclusive: date) -> bool:
    """True if a 29-Feb lies in the interval (start, end]."""
    if end_inclusive <= start_exclusive:
        return False
    for y in range(start_exclusive.year, end_inclusive.year + 1):
        if is_leap(y):
            f = date(y, 2, 29)
            if start_exclusive < f <= end_inclusive:
                return True
    return False


def parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"invalid ISO date: {value!r}") from exc
