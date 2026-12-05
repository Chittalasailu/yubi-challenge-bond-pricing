"""Reading input files strictly.

Every problem names its file, and its line where there is one. Nothing is
skipped without a trace:

* a file that is not UTF-8, is empty, or has a missing or repeated column, or
  an unknown column that looks like a misspelt known one (``qty`` for
  ``quantity``), stops the run with one line naming the file;
* any other extra column (an ``isin``, say) is not used, and is reported in
  ``notes`` rather than stopping the run;
* a row with too many or too few fields, or a quoted field that runs over
  several lines (usually a missing closing quote, which would otherwise
  swallow the rows after it), comes back with a ``problem`` so the caller
  can reject it with its line number;
* only blank lines (and ``#`` comments where a file allows them) are skipped.

Column names are matched without regard to case or surrounding spaces,
because spreadsheets write "Bid" and " price".
"""
from __future__ import annotations

import csv
import difflib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CsvRow:
    line: int                    # first line of the record in the file (the header is line 1)
    values: dict[str, str]       # normalised column name -> raw text ("" when the row is short)
    problem: str | None = None   # set when the row cannot be trusted as written


def read_text(path: str | Path) -> str:
    """The file as text. Non-UTF-8 bytes raise ValueError naming the file and line."""
    path = Path(path)
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = data[:exc.start].count(b"\n") + 1
        raise ValueError(f"{path.name} line {line}: byte 0x{data[exc.start]:02x} is not UTF-8 text; "
                         f"save the file as UTF-8") from None


def read_json(path: str | Path) -> Any:
    """Parsed JSON. Bad encoding or syntax raises ValueError naming the file, line and column."""
    path = Path(path)
    text = read_text(path)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: not valid JSON at line {exc.lineno} column {exc.colno} ({exc.msg})") from None


def near_miss(name: str, known) -> str | None:
    """The known name that ``name`` is probably a misspelling or abbreviation of, else None.

    A close spelling (``settlment_date``) or the letters of a known name in
    order from its first letter (``qty`` for ``quantity``, ``cpn`` for
    ``coupon_rate``) counts. An unrelated name such as ``isin`` does not.
    """
    known = sorted(known)
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.85)
    if close:
        return close[0]
    for k in known:
        if len(name) >= 2 and name[0] == k[0] and _in_order(name, k):
            return k
    return None


def _in_order(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


def split_unknown(names, known) -> tuple[list[str], dict[str, str]]:
    """Unknown ``names`` as (unrelated ones, which are ignored; {misspelt name: the known name})."""
    ignored, misspelt = [], {}
    for n in names:
        if n in known:
            continue
        guess = near_miss(n, known)
        if guess is None:
            ignored.append(n)
        else:
            misspelt[n] = guess
    return ignored, misspelt


def read_csv(path: str | Path, required: tuple[str, ...], optional: tuple[str, ...] = (), *,
             other_columns: bool = False, comments: bool = False, strict_width: bool = True,
             notes: list[str] | None = None) -> list[CsvRow]:
    """Rows of a CSV file with a header row.

    ``other_columns`` allows any columns beyond ``required`` and ``optional``
    (they are read but not used). Without it, an extra column that looks like
    a misspelt known one stops the run, and any other extra column is not
    used and is reported in ``notes`` when given. ``comments`` skips rows whose first cell
    starts with "#". ``strict_width`` flags rows whose field count differs
    from the header's; without it, extra trailing fields are ignored and
    missing ones read as blank.
    """
    path = Path(path)
    name = path.name
    reader = csv.reader(io.StringIO(read_text(path), newline=""))
    rows: list[CsvRow] = []
    header: list[str] | None = None
    prev_line = 0
    try:
        for rec in reader:
            start, end = prev_line + 1, reader.line_num
            prev_line = end
            if not rec or not "".join(rec).strip():
                continue                                   # blank line
            if comments and rec[0].strip().startswith("#"):
                continue
            if header is None:
                header = _check_header(name, rec, required, optional, other_columns, notes)
                continue
            problem = None
            if any("\n" in f or "\r" in f for f in rec):
                problem = ("a quoted field is never closed (a closing quote is missing)" if end == start else
                           f"a quoted field runs from line {start} to line {end}; a closing quote is "
                           f"probably missing, and the lines it swallowed are not read")
            elif strict_width and len(rec) != len(header):
                problem = f"row has {len(rec)} fields but the header has {len(header)}"
            values = {h: (rec[k] if k < len(rec) else "") for k, h in enumerate(header)}
            rows.append(CsvRow(start, values, problem))
    except csv.Error as exc:
        raise ValueError(f"{name} line {reader.line_num}: unreadable CSV ({exc})") from None
    if header is None:
        raise ValueError(f"{name} is empty; it needs a header row with the columns {list(required)}")
    return rows


def _check_header(name: str, rec: list[str], required: tuple[str, ...], optional: tuple[str, ...],
                  other_columns: bool, notes: list[str] | None = None) -> list[str]:
    cols = [c.strip().lower() for c in rec]
    dup = sorted({c for c in cols if cols.count(c) > 1})
    if dup:
        raise ValueError(f"{name}: column {dup} appears more than once in the header {rec}")
    if "" in cols:
        raise ValueError(f"{name}: the header {rec} has a blank column name")
    missing = [c for c in required if c not in cols]
    if missing:
        what = f"no {missing[0]!r} column" if len(missing) == 1 else f"no {missing} columns"
        raise ValueError(f"{name}: {what} (header is {rec}); the file needs the columns {list(required)}"
                         + (f", optionally {list(optional)}" if optional else ""))
    if other_columns:
        return cols
    ignored, misspelt = split_unknown(cols, set(required + optional))
    if misspelt:
        hints = ", ".join(f"{k!r} -> {v!r}?" for k, v in misspelt.items())
        raise ValueError(f"{name}: unknown column {list(misspelt)} (did you mean {hints}); "
                         f"the columns are {list(required + optional)}")
    if ignored and notes is not None:
        notes.append(f"{name}: column{'s' if len(ignored) > 1 else ''} {ignored} not used")
    return cols
