"""Regression tests: required coupon rates, coupon-step dates, trade-row rejections, rejection order."""
import shutil

import pytest

from bondengine.engine import run_pipeline
from bondengine.instrument import TermSheet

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
