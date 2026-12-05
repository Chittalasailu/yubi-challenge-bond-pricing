"""Regression tests: holiday files are never dropped silently, a holiday file
can define a calendar, duplicate and untyped quotes are rejected, and dates
are read only as YYYY-MM-DD."""
import json
import shutil
from datetime import date

import pytest

from bondengine.calendars import get_calendar, load_holidays_csv, load_market_holidays
from bondengine.cli import main
from bondengine.dates import parse_date
from bondengine.engine import run_pipeline
from bondengine.server import handle_price

SHEET = {"bond_id": "X", "issue_date": "2024-03-15", "maturity_date": "2029-03-15", "coupon_rate": "0.0785",
         "frequency": 1, "day_count": "ACT/ACT-SEBI", "calendar": "IN", "yield_convention": "XIRR"}


def _copy(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    return data


# ------------------------------------------------------------- holiday files
@pytest.mark.parametrize("header", ["Date,name", " DATE ,name", "name,date"])
def test_holiday_date_column_is_found_whatever_its_case_or_position(tmp_path, header):
    f = tmp_path / "holidays_IN.csv"
    row = "2026-11-09,Diwali" if header.strip().lower().startswith("date") else "Diwali,2026-11-09"
    f.write_text(f"{header}\n{row}\n", encoding="utf-8")
    assert load_holidays_csv(f) == frozenset({date(2026, 11, 9)})


def test_holiday_file_without_a_date_column_is_an_error_not_an_empty_list(sample_dir, tmp_path, capsys):
    data = _copy(sample_dir, tmp_path)
    (data / "holidays_IN.csv").write_text("day,name\n2026-11-09,Diwali\n", encoding="utf-8")
    assert main(["run", "--data", str(data), "--out", str(tmp_path / "out"), "--no-bench"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: holidays_IN.csv: no 'date' column") and "Traceback" not in err


@pytest.mark.parametrize("row,expected", [
    ("09/11/2026,Diwali", "holidays_IN.csv line 3: date '09/11/2026' is not a YYYY-MM-DD date"),
    (",Diwali", "holidays_IN.csv line 3: the date is missing"),
])
def test_bad_holiday_row_names_the_file_and_line(tmp_path, row, expected):
    f = tmp_path / "holidays_IN.csv"
    f.write_text(f"date,name\n2026-11-09,x\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_holidays_csv(f)
    assert str(exc.value) == expected


def test_holiday_file_for_a_new_market_defines_that_calendar(tmp_path):
    (tmp_path / "holidays_NSE.csv").write_text("date\n2026-12-02\n", encoding="utf-8")
    holidays = load_market_holidays(tmp_path)
    nse = get_calendar("NSE", holidays)
    assert not nse.is_business_day(date(2026, 12, 2))            # the file's holiday
    assert not nse.is_business_day(date(2026, 12, 5))            # Saturday
    assert nse.add_business_days(date(2026, 12, 1), 1) == date(2026, 12, 3)
    res = handle_price({"term_sheet": {**SHEET, "calendar": "NSE"}, "trade_date": "2026-12-01", "yield": 0.08},
                       holidays)
    assert res["settlement"] == "2026-12-03"


def test_unknown_calendar_error_lists_the_choices():
    with pytest.raises(ValueError, match=r"unknown calendar 'NSE'; use one of \['IN', 'NONE', 'WEEKENDS'\], "
                                         r"or add a holidays_NSE.csv file"):
        get_calendar("NSE")


# ------------------------------------------------------------- quotes
def test_duplicate_quote_rows_are_priced_once(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    lines = (data / "quotes.csv").read_text(encoding="utf-8").splitlines()
    row = lines[2]                                   # file line 3
    other_source = row.rsplit(",", 1)[0] + ",dealer-9"
    (data / "quotes.csv").write_text("\n".join(lines + [row, other_source]) + "\n", encoding="utf-8")
    res = run_pipeline(data, tmp_path / "out")
    bond, trade_date = row.split(",")[:2]
    same = [r for r in res["priced"] if r["bond_id"] == bond and r["trade_date"] == trade_date]
    assert len(same) == 2                            # the original and the other dealer's quote
    dup_line = len(lines) + 1
    assert {"bond_id": bond, "stage": f"quote row {dup_line}", "reason": "duplicate of quote row 3"} \
        in res["rejections"]


def test_blank_quote_type_is_refused_not_read_as_a_price(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    with open(data / "quotes.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,2026-12-01,,0.0801,0.0799,1000000,x\n")
    res = run_pipeline(data, tmp_path / "out")
    reasons = [r["reason"] for r in res["rejections"] if r["bond_id"] == "SYN-GSEC-718-2034"]
    assert "quote_type is missing; use CLEAN_PRICE or YIELD" in reasons
    assert not any("sanity band" in r for r in reasons)


# ------------------------------------------------------------- dates
@pytest.mark.parametrize("text", ["20261201", "2026-W49-2", "2026-12-1", "01/12/2026", "2026-02-30"])
def test_only_yyyy_mm_dd_dates_are_accepted(text):
    with pytest.raises(ValueError, match=r"is not a YYYY-MM-DD date$"):
        parse_date(text)


def test_dates_with_spaces_and_date_objects_still_parse():
    assert parse_date(" 2026-12-01 ") == date(2026, 12, 1) == parse_date(date(2026, 12, 1))


def test_date_errors_name_the_field():
    with pytest.raises(ValueError, match=r"^issue_date '20240315' is not a YYYY-MM-DD date$"):
        handle_price({"term_sheet": {**SHEET, "issue_date": "20240315"}, "trade_date": "2026-12-01",
                      "yield": 0.08})
    with pytest.raises(ValueError, match=r"^settlement_date 20261202 is not a YYYY-MM-DD date$"):
        handle_price({"term_sheet": SHEET, "settlement_date": 20261202, "yield": 0.08})


# ------------------------------------------------ extra fields and columns
def test_unrelated_extra_fields_and_columns_are_not_used_and_are_reported(sample_dir, tmp_path):
    base = run_pipeline(sample_dir, tmp_path / "base")
    data = _copy(sample_dir, tmp_path)
    sheets = json.loads((data / "term_sheets.json").read_text(encoding="utf-8"))
    for s in sheets:
        s["isin"] = "INE000X00000"
    (data / "term_sheets.json").write_text(json.dumps(sheets), encoding="utf-8")
    for name in ("quotes.csv", "curve.csv"):
        lines = (data / name).read_text(encoding="utf-8").splitlines()
        (data / name).write_text("\n".join([lines[0] + ",isin"] + [l + ",X" for l in lines[1:]]) + "\n",
                                 encoding="utf-8")
    res = run_pipeline(data, tmp_path / "out")
    assert res["priced"] == base["priced"] and res["rejections"] == base["rejections"]
    assert res["input_notes"] == ["term_sheets.json: field 'isin' not used (in 12 term sheets)",
                                  "curve.csv: column ['isin'] not used", "quotes.csv: column ['isin'] not used"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["input_notes"] == res["input_notes"]


@pytest.mark.parametrize("field,guess", [("cpn", "coupon_rate"), ("settlment_lag", "settlement_lag")])
def test_misspelt_term_sheet_field_is_refused_with_a_guess(field, guess):
    with pytest.raises(ValueError, match=rf"unknown term-sheet fields: \['{field}'\] \(did you mean '{field}' -> '{guess}'\?\)"):
        handle_price({"term_sheet": {**SHEET, field: "1"}, "trade_date": "2026-12-01", "clean_price": 99.5})
