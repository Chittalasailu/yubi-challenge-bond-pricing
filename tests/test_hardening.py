"""Regression tests: input hardening, run-scoped holidays, exact settlement, callable quotes."""
import json
import shutil
import threading
import tomllib
import urllib.error
import urllib.request
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from bondengine import engine
from bondengine.calendars import get_calendar, load_market_holidays
from bondengine.daycount import DayCount
from bondengine.engine import load_term_sheets, price_quote, run_pipeline
from bondengine.instrument import Bond, TermSheet
from bondengine.marketdata import Quote, QuoteCheck, ValidationConfig, validate
from bondengine.pricing import price_from_yield, yield_from_price, yield_to_worst
from bondengine.schedule import StubType, grid_for
from bondengine.server import handle_price, make_server

BASE = dict(bond_id="H", issue_date="2024-03-15", maturity_date="2034-03-15", coupon_rate="0.0785",
            frequency=2, day_count="30/360", calendar="WEEKENDS")
HOLIDAY = date(2026, 11, 9)          # listed in data/sample/holidays_IN.csv, a Monday


def _ts(**kw) -> TermSheet:
    return TermSheet.from_dict({**BASE, **kw})


def _sheet(sample_dir: Path, bond_id: str) -> dict:
    return next(t for t in json.loads((sample_dir / "term_sheets.json").read_text()) if t["bond_id"] == bond_id)


def _bond(sample_dir: Path, bond_id: str) -> Bond:
    ts = TermSheet.from_dict(_sheet(sample_dir, bond_id))
    return Bond(ts, get_calendar(ts.calendar, load_market_holidays(sample_dir)))


def _checked(q: Quote) -> QuoteCheck:
    chk = validate(QuoteCheck(q, 2), {q.bond_id}, ValidationConfig(as_of=q.trade_date))
    assert chk.ok, chk.reasons
    return chk


# ------------------------------------------------------------- term-sheet parsing
@pytest.mark.parametrize("field,value", [("settlement_lag", 10**9), ("settlement_lag", 31),
                                         ("settlement_lag", -1), ("ex_coupon_days", 10**6)])
def test_lags_are_bounded(field, value):
    with pytest.raises(ValueError, match=field):
        _ts(**{field: value})


@pytest.mark.parametrize("field,value", [
    ("frequency", 2.7), ("frequency", True), ("frequency", "two"), ("settlement_lag", 1.5),
    ("eom", "maybe"), ("eom", 1), ("adjust_final_accrual", "yes"), ("calendar", 5), ("bond_id", ["x"]),
])
def test_strict_parsing_refuses_instead_of_coercing(field, value):
    with pytest.raises(ValueError):
        _ts(**{field: value})


def test_strict_parsing_accepts_canonical_forms():
    assert _ts(eom="false").eom is False          # bool("false") would have been True
    assert _ts(eom=False).eom is False
    assert _ts(eom="TRUE").eom is True
    assert _ts(frequency="4").frequency == 4
    assert _ts(frequency=2.0).frequency == 2


# ------------------------------------------------------------- batch robustness
def test_one_bad_term_sheet_never_stops_the_book(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    sheets = json.loads((data / "term_sheets.json").read_text())
    sheets.append({**BASE, "bond_id": "POISON", "settlement_lag": 10**9})
    sheets.append({**BASE, "bond_id": ["not", "a", "string"]})
    (data / "term_sheets.json").write_text(json.dumps(sheets))
    with open(data / "quotes.csv", "a", encoding="utf-8") as fh:
        fh.write("POISON,2026-12-01,CLEAN_PRICE,99.0,99.2,100,dealer-1\n")
    res = run_pipeline(data, tmp_path / "out")
    assert res["summary"]["quotes_priced"] == 24          # the sample book still prices in full
    assert res["summary"]["term_sheets_rejected"] == 4
    assert any(r["bond_id"] == "POISON" and "settlement_lag" in r["reason"] for r in res["rejections"])


def test_overflow_while_pricing_is_a_rejection_not_a_crash(sample_dir, tmp_path, monkeypatch):
    real = engine.price_quote

    def flaky(bond, chk, curve):
        if bond.bond_id == "SYN-ZCB-2028":
            raise OverflowError("date value out of range")
        return real(bond, chk, curve)

    monkeypatch.setattr(engine, "price_quote", flaky)
    res = run_pipeline(sample_dir, tmp_path / "out")
    assert res["summary"]["quotes_priced"] == 22
    assert any(r["bond_id"] == "SYN-ZCB-2028" and "OverflowError" in r["reason"] for r in res["rejections"])


# ------------------------------------------------------------- holidays
def test_run_does_not_change_the_global_calendar(sample_dir, tmp_path):
    run_pipeline(sample_dir, tmp_path / "out")
    assert get_calendar("IN").is_business_day(HOLIDAY)
    assert not get_calendar("IN", load_market_holidays(sample_dir)).is_business_day(HOLIDAY)
    assert not get_calendar("IN+WEEKENDS", load_market_holidays(sample_dir)).is_business_day(HOLIDAY)


def test_api_and_batch_agree_on_settlement_around_a_holiday(sample_dir):
    hol = load_market_holidays(sample_dir)
    body = {"term_sheet": _sheet(sample_dir, "SYN-GSEC-718-2034"), "trade_date": "2026-11-06", "clean_price": 98.0}
    batch = load_term_sheets(sample_dir / "term_sheets.json", hol).bonds["SYN-GSEC-718-2034"]
    assert handle_price(body, hol)["settlement"] == str(batch.settlement_date(date(2026, 11, 6))) == "2026-11-10"


# ------------------------------------------------------------- HTTP API
TS = {"bond_id": "API", "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": "0.06",
      "frequency": 2, "day_count": "ACT/ACT-ICMA", "calendar": "NONE"}


@pytest.fixture
def api(sample_dir):
    srv = make_server("127.0.0.1", 0, load_market_holidays(sample_dir))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, body):
    req = urllib.request.Request(url + "/v1/price", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.mark.parametrize("extra", [
    {"yield": True}, {"yield": 1e6}, {"yield": -1.999}, {"yield": "abc"},
    {"clean_price": 1e-9}, {"clean_price": 1e12}, {"clean_price": None},
    {"clean_price": 1.0},                       # in band, but the implied yield is far above 200%
])
def test_api_refuses_out_of_band_or_non_numeric_input(api, extra):
    code, body = _post(api, {"term_sheet": TS, "settlement_date": "2025-02-03", **extra})
    assert code == 400 and body["error"]


def test_api_date_overflow_returns_400_instead_of_dropping_the_connection(api):
    code, body = _post(api, {"term_sheet": TS, "trade_date": "9999-12-31", "yield": 0.07})
    assert code == 400 and "OverflowError" in body["error"]


def test_api_server_uses_the_holiday_files(api, sample_dir):
    body = {"term_sheet": _sheet(sample_dir, "SYN-GSEC-718-2034"), "trade_date": "2026-11-06", "clean_price": 98.0}
    code, resp = _post(api, body)
    assert code == 200 and resp["settlement"] == "2026-11-10"


# ------------------------------------------------------------- exact money
def test_clean_mid_and_settlement_amount_are_exact(sample_dir, tmp_path):
    res = run_pipeline(sample_dir, tmp_path / "out")
    row = next(r for r in res["priced"] if r["bond_id"] == "SYN-NCD-785-2029" and r["trade_date"] == "2026-12-01")
    assert row["clean_mid"] == 100.32095                      # (100.2620 + 100.3799) / 2, no float residue
    accrued = Fraction(785, 100) * Fraction(262, 365)         # ACT/ACT-SEBI, 15-Mar to 02-Dec, 365 basis
    paise = (Fraction("100.32095") + accrued) * 10_000_000
    assert Decimal(row["settlement_amount"]) == Decimal(round(paise)) / 100


def test_amortised_bond_settles_on_outstanding_face(sample_dir):
    bond = _bond(sample_dir, "SYN-AMORT-840-2030")
    chk = _checked(Quote(bond.bond_id, date(2028, 9, 1), "CLEAN_PRICE", 100.0, 100.0, 1_000_000.0, "", "100", "100"))
    row = price_quote(bond, chk, None)
    prof = bond.profile(date.fromisoformat(row["settlement"]))
    assert prof.outstanding == 75                             # 25% repaid on 2028-06-30
    paise = (100 + prof.accrued_exact) * 1_000_000 * Fraction(3, 4)
    assert Decimal(row["settlement_amount"]) == Decimal(round(paise)) / 100


# ------------------------------------------------------------- callable quotes
def test_callable_yield_quote_reports_the_maturity_yield_at_the_worst_price(sample_dir):
    bond = _bond(sample_dir, "SYN-CALL-875-2033")
    chk = _checked(Quote(bond.bond_id, date(2026, 12, 1), "YIELD", 0.05, 0.05, 1e6, "", "0.05", "0.05"))
    row = price_quote(bond, chk, None)
    assert row["ytw"] == 0.05
    assert row["workout_date"] != "2033-11-20"                # a call is the worst case below the coupon
    assert row["ytm"] > 0.05
    settle = date.fromisoformat(row["settlement"])
    assert price_from_yield(bond, settle, row["ytm"]).clean == pytest.approx(row["clean_mid"], abs=1e-9)


def test_callable_price_quote_side_yields_are_to_worst(sample_dir):
    bond = _bond(sample_dir, "SYN-CALL-875-2033")
    chk = _checked(Quote(bond.bond_id, date(2026, 12, 1), "CLEAN_PRICE", 105.0, 106.0, 1e6, "", "105.0", "106.0"))
    row = price_quote(bond, chk, None)
    settle = date.fromisoformat(row["settlement"])
    assert row["bid_yield"] == pytest.approx(yield_to_worst(bond, settle, 105.0).yield_, abs=1e-14)
    assert row["bid_yield"] < yield_from_price(bond, settle, 105.0).yield_


# ------------------------------------------------------------- conventions and packaging
def test_back_stub_grid_uses_bond_maturity_for_30e_360_isda():
    g = grid_for(date(2025, 8, 31), date(2028, 2, 29), 6, StubType.SHORT_BACK, True, DayCount.THIRTY_E_360_ISDA)
    assert g.anchor == date(2025, 8, 31) and g.maturity == date(2028, 2, 29)
    assert g._days(date(2027, 8, 31), date(2028, 2, 29)) == 179   # Feb-end on maturity keeps its day
    assert g._days(date(2026, 8, 31), date(2027, 2, 28)) == 180   # Feb-end before maturity becomes the 30th


def test_python_floor_matches_numpy_pin():
    meta = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert meta["project"]["requires-python"].startswith(">=3.12")
