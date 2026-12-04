"""Reading input files strictly.

Every problem names its file, and its line where there is one. Nothing is
skipped without a trace:

* a file that is not UTF-8, is empty, or has a missing, repeated or unknown
  column stops the run with one line naming the file;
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


def read_csv(path: str | Path, required: tuple[str, ...], optional: tuple[str, ...] = (), *,
             other_columns: bool = False, comments: bool = False, strict_width: bool = True) -> list[CsvRow]:
    """Rows of a CSV file with a header row.

    ``other_columns`` allows columns beyond ``required`` and ``optional``
    (they are read but not used). ``comments`` skips rows whose first cell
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
                header = _check_header(name, rec, required, optional, other_columns)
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
                  other_columns: bool) -> list[str]:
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
    unknown = [c for c in cols if c not in required and c not in optional]
    if unknown and not other_columns:
        raise ValueError(f"{name}: unknown column {unknown}; the columns are {list(required + optional)}")
    return cols
