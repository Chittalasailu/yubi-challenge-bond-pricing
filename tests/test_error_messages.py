"""Error messages say what is wrong, where, and how to fix it, in the user's terms."""
import csv
import json
import shutil
import threading
import urllib.error
import urllib.request

import pytest

from bondengine.curve import load_curve_csv
from bondengine.engine import run_pipeline
from bondengine.instrument import TermSheet
from bondengine.server import handle_price, make_server

SHEET = {"bond_id": "X", "issue_date": "2024-03-15", "maturity_date": "2029-03-15", "coupon_rate": "0.0785",
         "frequency": 1, "day_count": "ACT/ACT-SEBI", "calendar": "IN", "yield_convention": "XIRR"}


@pytest.mark.parametrize("row,expected", [
    ("PAR,40,abc,2", "curve.csv line 3: rate 'abc' is not a number"),
    ("PAR,40,0.07,2.5", "curve.csv line 3: frequency '2.5' is not a whole number"),
    ("SWAP,40,0.07,2", "curve.csv line 3: unknown curve instrument kind 'SWAP'; use ZERO or PAR"),
    ("PAR,-3,0.07,2", "curve.csv line 3: tenor_years -3.0 must be a positive number"),
    ("PAR,40,-0.9,2", "curve.csv line 3: rate -0.9 must be a decimal above -0.5"),
    ("PAR,,0.07,2", "curve.csv line 3: tenor_years is missing"),
])
def test_curve_errors_name_the_line_and_the_field(tmp_path, row, expected):
    path = tmp_path / "curve.csv"
    path.write_text(f"kind,tenor_years,rate,frequency\nZERO,1,0.05,0\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_curve_csv(path)
    assert str(exc.value).startswith(expected)


def test_quote_errors_name_the_side_and_the_field(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    with open(data / "quotes.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,2026-12-01,CLEAN_PRICE,98.1,abc,1000000,x\n"
                 "SYN-GSEC-718-2034,2026-12-01,YIELD,8,8.1,1000000,x\n")
    reasons = [r["reason"] for r in run_pipeline(data, tmp_path / "out")["rejections"]]
    assert "unparseable row: ask 'abc' is not a number" in reasons
    assert "unparseable row: trade_date 'not-a-date' is not a YYYY-MM-DD date" in reasons
    assert ("bid price -5.0 outside sanity band [1.0, 500.0]; "
            "one-sided quote (bid only): a two-sided market is needed for a mid") in reasons
    assert any(r.startswith("bid yield 8.0 outside sanity band") and "0.08 means 8%" in r for r in reasons)


def test_term_sheet_errors_give_the_values_not_the_bond_id(sample_dir, tmp_path):
    res = run_pipeline(sample_dir, tmp_path / "out")
    bad = next(r for r in res["rejections"] if r["bond_id"] == "SYN-BAD-DATES")
    assert bad["reason"] == "maturity 2025-01-01 must be after issue 2030-01-01"
    with pytest.raises(ValueError, match=r"^coupon rates must be decimals in \[0, 1\] \(0.0785 means 7.85%\)"):
        TermSheet.from_dict({**SHEET, "coupon_rate": "7.85"})


SHAPE = 'expected [date, value] or {"date": ..., "value": ...}, got '


@pytest.mark.parametrize("field,value,expected", [
    ("call_schedule", 5, "call_schedule: expected a list of [date, value] pairs, got 5"),
    ("call_schedule", [["2027-03-15"]], "call_schedule entry 1: " + SHAPE + '["2027-03-15"]'),
    ("call_schedule", [{"date": "2027-03-15", "price": 100}],
     "call_schedule entry 1: " + SHAPE + '{"date": "2027-03-15", "price": 100}'),
    ("amortization", [["2027-03-15", "40"], "2028-03-15"], "amortization entry 2: " + SHAPE + '"2028-03-15"'),
    ("coupon_steps", [["2026-03-15", "abc"]], "coupon_steps entry 1 value: not a number: 'abc'"),
    ("coupon_steps", [["15/03/2026", "0.08"]], "coupon_steps entry 1 date '15/03/2026' is not a YYYY-MM-DD date"),
], ids=["not-a-list", "value-missing", "wrong-key", "bare-date", "bad-value", "bad-date"])
def test_dated_list_errors_name_the_field_and_the_entry(field, value, expected):
    # These used to surface Python internals: "'int' object is not iterable",
    # "not enough values to unpack (expected 2, got 1)", "not a number: None".
    with pytest.raises(ValueError) as exc:
        TermSheet.from_dict({**SHEET, field: value})
    assert str(exc.value) == expected


def test_dated_lists_take_pairs_or_date_value_objects():
    pairs = TermSheet.from_dict({**SHEET, "call_schedule": [["2027-03-15", "100.5"]]})
    objects = TermSheet.from_dict({**SHEET, "call_schedule": [{"date": "2027-03-15", "value": "100.5"}]})
    assert pairs.call_schedule == objects.call_schedule and len(pairs.call_schedule) == 1


def test_api_explains_a_percent_yield_and_a_matured_bond():
    with pytest.raises(ValueError, match="0.08 means 8%"):
        handle_price({"term_sheet": SHEET, "trade_date": "2026-12-01", "yield": 8})
    with pytest.raises(ValueError, match=r"final accrual end 2029-03-15 \(maturity 2029-03-15\): "
                                         r"the bond has no cash flows left"):
        handle_price({"term_sheet": SHEET, "settlement_date": "2030-01-01", "yield": 0.08})


NUMERIC = ("clean_mid", "accrued", "dirty_mid", "ytm", "ytw", "bid_yield", "ask_yield", "macaulay_duration",
           "modified_duration", "convexity", "dv01", "price_yield_elasticity", "z_spread",
           "demand_elasticity_price", "demand_elasticity_yield", "quantity", "settlement_amount")


def test_every_numeric_pricing_cell_is_a_plain_number(sample_dir, tmp_path):
    """NumPy 2 scalars must not leak into the CSV as "np.float64(-8.53)"."""
    run_pipeline(sample_dir, tmp_path / "out")
    with open(tmp_path / "out" / "pricing.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for row in rows:
        for col in NUMERIC:
            if row[col] != "":
                float(row[col])          # raises on anything but a plain number


@pytest.fixture
def api():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1/price"
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("data,code,needle", [
    (b"", 400, "positive Content-Length"),
    (b" " * (256 * 1024 + 1), 413, "over the 262144-byte limit"),
], ids=["empty", "oversized"])
def test_api_body_size_errors_are_distinct(api, data, code, needle):
    req = urllib.request.Request(api, data=data, method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == code and needle in json.loads(exc.value.read())["error"]


def test_api_refuses_unknown_request_fields():
    # A misspelt settlement_date used to be ignored, and the bond priced at T+1 from trade_date.
    body = {"term_sheet": SHEET, "trade_date": "2026-12-01", "clean_price": 99.5, "settlment_date": "2026-12-04"}
    with pytest.raises(ValueError, match=r"^unknown request fields: \['settlment_date'\]; allowed: "):
        handle_price(body)
    del body["settlment_date"]
    assert handle_price(body)["settlement"] == "2026-12-02"


@pytest.mark.parametrize("dates", [
    {"trade_date": "2026-12-10", "settlement_date": "2026-12-01"},   # settles before it trades
    {"trade_date": "2026-12-01", "settlement_date": "2026-12-02"},   # consistent, but one would be ignored
    {},
], ids=["contradictory", "both", "neither"])
def test_api_takes_exactly_one_date(dates):
    # Both dates used to be accepted, and trade_date silently ignored.
    with pytest.raises(ValueError, match=r"^give exactly one of 'trade_date' or 'settlement_date'$"):
        handle_price({"term_sheet": SHEET, "clean_price": 99.5, **dates})
    assert handle_price({"term_sheet": SHEET, "clean_price": 99.5,
                         "settlement_date": "2026-12-02"})["settlement"] == "2026-12-02"


@pytest.mark.parametrize("data,code,needle", [
    (b"{not json", 400, "request body is not valid JSON at line 1 column 2"),
    (json.dumps({"term_sheet": SHEET, "trade_date": "2026-12-01", "clean_price": 99.5, "x": 1}).encode(),
     400, "unknown request fields: ['x']"),
], ids=["bad-json", "unknown-field"])
def test_api_answers_bad_bodies_in_plain_words(api, data, code, needle):
    req = urllib.request.Request(api, data=data, method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == code and needle in json.loads(exc.value.read())["error"]


def test_price_command_as_the_readme_shows_it(sample_dir, tmp_path, capsys):
    from bondengine.cli import main
    sheet = tmp_path / "bond.json"
    sheet.write_text(json.dumps(SHEET), encoding="utf-8")
    base = ["price", "--term-sheet", str(sheet), "--settle", "2026-12-02", "--data", str(sample_dir)]
    assert main(base + ["--price", "99.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["settlement"] == "2026-12-02" and out["yield"] == pytest.approx(0.080575, abs=1e-6)
    assert main(base + ["--yield", "0.080575"]) == 0
    assert json.loads(capsys.readouterr().out)["clean"] == pytest.approx(99.5, abs=1e-4)
    assert main(base + ["--price", "0.5"]) == 2
    assert capsys.readouterr().err.strip() == "error: clean_price 0.5 outside sanity band [1.0, 500.0]"
