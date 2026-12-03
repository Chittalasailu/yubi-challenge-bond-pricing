"""Business-day calendars and date-adjustment conventions.

A calendar combines weekend days, fixed-date annual rules (for example 26-Jan
or 15-Aug in India) and explicit dated holidays loaded from a CSV file. Rules
cover any year, so the engine does not depend on a hard-coded date list for
the national holidays.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Mapping

from .dates import parse_date

_MAX_SCAN = 370  # a calendar with no business day in a year is a data error


class BDC(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, value: "str | BDC") -> "BDC":
        if isinstance(value, BDC):
            return value
        key = str(value).strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"F": "FOLLOWING", "MF": "MODIFIED_FOLLOWING", "P": "PRECEDING",
                   "MP": "MODIFIED_PRECEDING", "NONE": "UNADJUSTED"}
        return cls(aliases.get(key, key))


@dataclass(frozen=True)
class BusinessCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})          # Saturday, Sunday
    annual_rules: frozenset[tuple[int, int]] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if len(self.weekend) >= 7:
            raise ValueError(f"calendar {self.name!r} has no working weekday")

    def is_business_day(self, d: date) -> bool:
        return (d.weekday() not in self.weekend
                and d not in self.holidays
                and (d.month, d.day) not in self.annual_rules)

    def _step(self, d: date, step: int) -> date:
        for _ in range(_MAX_SCAN):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"calendar {self.name!r}: no business day near {d}")

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BDC.FOLLOWING:
            return self._step(d, 1)
        if bdc is BDC.PRECEDING:
            return self._step(d, -1)
        if bdc is BDC.MODIFIED_FOLLOWING:
            nxt = self._step(d, 1)
            return nxt if nxt.month == d.month else self._step(d, -1)
        if bdc is BDC.MODIFIED_PRECEDING:
            prv = self._step(d, -1)
            return prv if prv.month == d.month else self._step(d, 1)
        raise ValueError(f"unsupported convention {bdc}")

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return self._step(d, 1)
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        guard = 0
        while remaining:
            cur += timedelta(days=step)
            guard += 1
            if guard > _MAX_SCAN * (abs(n) + 1):
                raise ValueError(f"calendar {self.name!r}: cannot add {n} business days to {d}")
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def union(self, other: "BusinessCalendar") -> "BusinessCalendar":
        return BusinessCalendar(
            name=f"{self.name}+{other.name}",
            holidays=self.holidays | other.holidays,
            weekend=self.weekend | other.weekend,
            annual_rules=self.annual_rules | other.annual_rules,
        )


def load_holidays_csv(path: str | Path) -> frozenset[date]:
    """Read a holiday CSV: a ``date`` column (YYYY-MM-DD), any other columns ignored.

    The column name is matched without regard to case or surrounding spaces,
    because a spreadsheet often writes "Date". A file without such a column is
    an error, never an empty holiday list: silently dropping the holidays would
    move settlement and payment dates. A bad row raises ValueError naming the
    file and its line (the header is line 1). Blank rows and rows whose first
    cell starts with "#" are skipped.
    """
    path = Path(path)
    out: set[date] = set()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        names = [(h or "").strip().lower() for h in header or ()]
        if "date" not in names:
            raise ValueError(f"{path.name}: no 'date' column (header is {header or []}); "
                             f"the file needs a date column of YYYY-MM-DD holidays")
        col = names.index("date")
        for line, row in enumerate(reader, start=2):
            if not row or not "".join(row).strip() or row[0].strip().startswith("#"):
                continue
            raw = row[col].strip() if col < len(row) else ""
            if not raw:
                raise ValueError(f"{path.name} line {line}: the date is missing")
            try:
                out.add(parse_date(raw))
            except ValueError:
                raise ValueError(f"{path.name} line {line}: date {raw!r} is not a YYYY-MM-DD date") from None
    return frozenset(out)


# Fixed-date national holidays observed by Indian debt-market settlement.
_INDIA_ANNUAL = frozenset({(1, 26), (5, 1), (8, 15), (10, 2), (12, 25)})

_REGISTRY: dict[str, BusinessCalendar] = {
    "NONE": BusinessCalendar("NONE", weekend=frozenset()),
    "WEEKENDS": BusinessCalendar("WEEKENDS"),
    "IN": BusinessCalendar("IN", annual_rules=_INDIA_ANNUAL),
}


def register_calendar(cal: BusinessCalendar) -> None:
    _REGISTRY[cal.name.upper()] = cal


HolidayMap = Mapping[str, frozenset[date]]


def get_calendar(name: str, extra_holidays: HolidayMap | None = None) -> BusinessCalendar:
    """Look up a calendar such as ``IN`` or ``IN+WEEKENDS``.

    ``extra_holidays`` adds dated (movable) holidays per calendar name for this
    lookup only. The registry is never modified, so two runs or two API
    requests with different holiday files cannot affect each other. A name
    that is not built in but has a holiday file (holidays_NSE.csv gives
    ``NSE``) is a calendar of Saturday/Sunday weekends plus those dates.
    """
    parts = [p.strip().upper() for p in str(name).split("+") if p.strip()]
    if not parts:
        raise ValueError("empty calendar name")
    extra = extra_holidays or {}
    cal: BusinessCalendar | None = None
    for p in parts:
        base = _REGISTRY.get(p)
        if base is None and p in extra:
            base = BusinessCalendar(p)          # weekends; its dated holidays are added below
        if base is None:
            known = sorted(set(_REGISTRY) | set(extra))
            raise ValueError(f"unknown calendar {p!r}; use one of {known}, or add a holidays_{p}.csv file")
        if extra.get(p):
            base = BusinessCalendar(base.name, base.holidays | extra[p], base.weekend, base.annual_rules)
        cal = base if cal is None else cal.union(base)
    return cal


def load_market_holidays(data_dir: str | Path) -> dict[str, frozenset[date]]:
    """Read every ``holidays_<CALENDAR>.csv`` in ``data_dir`` (e.g. holidays_IN.csv).

    The batch run, the HTTP API and the ``price`` command all call this with
    the same data folder, so they use the same business days.
    """
    folder = Path(data_dir)
    if not folder.is_dir():
        return {}
    out: dict[str, frozenset[date]] = {}
    for path in sorted(folder.glob("holidays_*.csv")):
        out[path.stem[len("holidays_"):].upper()] = load_holidays_csv(path)
    return out
