"""Regression tests: required coupon rates, coupon-step dates, trade-row rejections, rejection order,
JSON-number API inputs and bond_id whitespace."""
import json
import shutil

import pytest

from bondengine.engine import run_pipeline
from bondengine.instrument import TermSheet
from bondengine.server import handle_price

BASE = dict(bond_id="S", issue_date="2024-01-15", maturity_date="2029-01-15", frequency=2, day_count="30/360")


# ------------------------------------------------------------- coupon_rate
def test_coupon_bond_without_a_rate_is_rejected():
    with pytest.raises(ValueError, match="missing 'coupon_rate'"):
        TermSheet.from_dict(BASE)


def test_zero_coupon_bond_may_omit_the_rate():
    ts = TermSheet.from_dict({**BASE, "frequency": 0, "day_count": "ACT/365F"})
    assert ts.coupon_rate == 0


def test_explicit_zero_rate_on_a_coupon_schedule_is_still_allowed():
    assert TermSheet.from_dict({**BASE, "coupon_rate": "0"}).coupon_rate == 0


# ------------------------------------------------------------- coupon_steps
@pytest.mark.parametrize("step_date", ["2035-01-15", "2029-01-15", "2024-01-15", "2010-01-01"])
def test_coupon_step_outside_the_bond_life_is_rejected(step_date):
    with pytest.raises(ValueError, match="coupon_steps dates"):
        TermSheet.from_dict({**BASE, "coupon_rate": "0.06", "coupon_steps": [[step_date, "0.09"]]})


def test_coupon_step_inside_the_bond_life_is_accepted():
    ts = TermSheet.from_dict({**BASE, "coupon_rate": "0.06", "coupon_steps": [["2027-01-15", "0.09"]]})
    assert len(ts.coupon_steps) == 1


# ------------------------------------------------------------- trade rows and ordering
@pytest.fixture
def book(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    return data


def test_bad_trade_rows_become_rejections(book, tmp_path):
    good = (book / "trades.csv").read_text(encoding="utf-8")
    n_good = good.count("\n") - 1
    extra = ("SYN-ZCB-2028,abc,100\n"
             "SYN-ZCB-2028,-5,100\n"
             "SYN-ZCB-2028,99,0\n"
             "SYN-ZCB-2028,nan,100\n"
             "SYN-BAD-DATES,99,100\n"         # its term sheet is rejected
             "SYN-NOT-A-BOND,99,100\n")
    (book / "trades.csv").write_text(good + extra, encoding="utf-8")
    res = run_pipeline(book, tmp_path / "out")
    trade_rej = [r for r in res["rejections"] if r["stage"].startswith("trades row")]
    assert res["summary"]["trade_rows_rejected"] == len(trade_rej) == 6
    stages = {r["stage"] for r in trade_rej}
    assert stages == {f"trades row {n_good + 2 + k}" for k in range(6)}   # file row numbers, header = row 1
    assert all(r["reason"] for r in trade_rej)
    assert res["summary"]["quotes_rejected"] == 8                           # quote count is unaffected


def test_sample_book_has_no_trade_rejections(sample_dir, tmp_path):
    assert run_pipeline(sample_dir, tmp_path / "out")["summary"]["trade_rows_rejected"] == 0


def test_rejections_are_ordered_by_row_number(book, tmp_path):
    rows = ["bond_id,trade_date,quote_type,bid,ask,quantity,source"]
    rows += [f"SYN-ZCB-2028,2026-12-01,CLEAN_PRICE,-{i},-{i},1,x" for i in range(1, 12)]
    (book / "quotes.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    res = run_pipeline(book, tmp_path / "out")
    stages = [r["stage"] for r in res["rejections"] if r["bond_id"] == "SYN-ZCB-2028"]
    assert stages == [f"quote row {i}" for i in range(2, 13)]


# ------------------------------------------------------------- API numbers
API_TS = {**BASE, "coupon_rate": "0.08", "calendar": "WEEKENDS"}


@pytest.mark.parametrize("field,value", [("yield", "0.08"), ("clean_price", "99.5"), ("yield", True),
                                         ("clean_price", None), ("yield", [0.08])])
def test_api_takes_only_json_numbers(field, value):
    with pytest.raises(ValueError, match="must be a JSON number"):
        handle_price({"term_sheet": API_TS, "settlement_date": "2026-12-07", field: value})


@pytest.mark.parametrize("field,value", [("yield", 0.08), ("yield", 0), ("clean_price", 99.5), ("clean_price", 100)])
def test_api_accepts_json_ints_and_floats(field, value):
    assert handle_price({"term_sheet": API_TS, "settlement_date": "2026-12-07", field: value})["settlement"] == "2026-12-07"


# ------------------------------------------------------------- bond_id spaces
def test_term_sheet_bond_id_is_stripped():
    assert TermSheet.from_dict({**BASE, "coupon_rate": "0.06", "bond_id": "  X \t"}).bond_id == "X"


def test_blank_bond_id_is_rejected():
    with pytest.raises(ValueError, match="bond_id is required"):
        TermSheet.from_dict({**BASE, "coupon_rate": "0.06", "bond_id": "   "})


def test_padded_bond_id_matches_quotes_and_trades(book, tmp_path):
    sheets = json.loads((book / "term_sheets.json").read_text(encoding="utf-8"))
    for s in sheets:
        if s["bond_id"] == "SYN-ZCB-2028":
            s["bond_id"] = "  SYN-ZCB-2028 "
    (book / "term_sheets.json").write_text(json.dumps(sheets), encoding="utf-8")
    res = run_pipeline(book, tmp_path / "out")
    s = res["summary"]
    assert (s["term_sheets_loaded"], s["quotes_priced"], s["quotes_rejected"]) == (12, 24, 8)   # as unpadded
    assert sum(r["bond_id"] == "SYN-ZCB-2028" for r in res["priced"]) == 2
    assert not any("unknown" in r["reason"] and "SYN-ZCB-2028" in r["reason"] for r in res["rejections"])


def test_padded_duplicate_bond_id_is_rejected(book, tmp_path):
    sheets = json.loads((book / "term_sheets.json").read_text(encoding="utf-8"))
    dup = next(dict(s) for s in sheets if s["bond_id"] == "SYN-ZCB-2028")
    dup["bond_id"] = " SYN-ZCB-2028 "
    (book / "term_sheets.json").write_text(json.dumps(sheets + [dup]), encoding="utf-8")
    res = run_pipeline(book, tmp_path / "out")
    assert any(r["bond_id"] == "SYN-ZCB-2028" and r["reason"] == "duplicate bond_id" for r in res["rejections"])
    assert res["summary"]["term_sheets_loaded"] == 12


def test_quote_quantity_zero_is_rejected_and_blank_prices_without_a_settlement_amount(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    with open(data / "quotes.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,2026-12-01,CLEAN_PRICE,98.00,98.10,0,zero\n"
                 "SYN-GSEC-718-2034,2026-12-01,CLEAN_PRICE,98.00,98.10,,blank\n")
    res = run_pipeline(data, tmp_path / "out")
    assert any(r["reason"].startswith("quantity 0 must be a positive face amount") for r in res["rejections"])
    blank = [r for r in res["priced"] if r["quantity"] is None]
    assert len(blank) == 1 and blank[0]["settlement_amount"] is None
    assert all(isinstance(r["quantity"], int) for r in res["priced"] if r["quantity"] is not None)
