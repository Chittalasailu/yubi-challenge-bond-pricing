"""Regression tests for the December review:
ex-coupon principal, the API listen queue, bad trade prints and positive
demand elasticity, one-sided quotes, mid-period coupon steps, month-end
30/360 coupons, and CSV/JSON files that crashed, stopped unnamed or lost rows.
"""
import json
import shutil
import socket
from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest

from bondengine.cli import main
from bondengine.engine import run_pipeline, settlement_amount
from bondengine.marketdata import ValidationConfig
from bondengine.pricing import price_from_yield
from bondengine.server import MAX_CONNECTIONS, BoundedServer, make_server
from tests.conftest import make_bond


@pytest.fixture
def book(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    return data


def _run(data, tmp_path, name="out"):
    return run_pipeline(data, tmp_path / name)


def _append(path, text):
    with open(path, "a", encoding="utf-8", newline="") as fh:
        fh.write(text)


# ----------------------------------------------- ex-coupon with a principal repayment
def test_ex_coupon_rebate_is_on_the_notional_the_buyer_keeps():
    # 6% semi-annual ICMA bond; 20% of face is repaid on 15-Jan-2025 with the coupon.
    b = make_bond(amortization=[["2025-01-15", "20"]], ex_coupon_days=5)
    settle = date(2025, 1, 12)                      # inside the 5-day record window
    prof = b.profile(settle)
    assert prof.ex_coupon and prof.outstanding == 80
    # The seller collects interest for the last 3 of 184 days. Per 100 of the 80 the
    # buyer holds, that is 3% * 3/184 -- not 100/80 times that, as it was.
    assert prof.accrued_exact == -Fraction(3) * Fraction(3, 184)
    clean = Fraction(99)
    cash = settlement_amount(clean + prof.accrued_exact, 1_000_000, prof.outstanding / 100)
    assert cash == Decimal("791608.70")             # (99 - 9/184) * 1,000,000 * 0.8 / 100, to the paisa


def test_cum_coupon_and_plain_ex_coupon_are_unchanged():
    b = make_bond(amortization=[["2025-01-15", "20"]], ex_coupon_days=5)
    cum = b.profile(date(2025, 1, 9))               # before the record window: 100 outstanding
    assert not cum.ex_coupon and cum.outstanding == 100
    assert cum.accrued_exact == Fraction(3) * Fraction(178, 184)
    plain = make_bond(ex_coupon_days=5).profile(date(2025, 1, 12))
    assert plain.accrued_exact == -Fraction(3) * Fraction(3, 184)


def test_ex_coupon_amortising_bond_prices_consistently():
    b = make_bond(amortization=[["2025-01-15", "20"]], ex_coupon_days=5)
    r = price_from_yield(b, date(2025, 1, 12), 0.06)
    assert r.clean == pytest.approx(r.dirty - float(b.profile(date(2025, 1, 12)).accrued_exact), abs=1e-12)


# ------------------------------------------------------------- HTTP listen queue
def test_listen_queue_is_large_enough_for_a_burst_of_clients():
    assert BoundedServer.request_queue_size == MAX_CONNECTIONS >= 128


def test_burst_of_connections_queues_before_the_server_accepts():
    srv = make_server("127.0.0.1", 0)              # listening, not yet serving: every connect waits in the queue
    try:
        socks = [socket.create_connection(srv.server_address, timeout=5) for _ in range(64)]
        for s in socks:
            s.close()
    finally:
        srv.server_close()


# -------------------------------------------------------- trade prints and demand
def test_one_mistyped_trade_price_is_rejected_and_changes_nothing(book, tmp_path):
    base = _run(book, tmp_path, "a")
    _append(book / "trades.csv", "SYN-GSEC-718-2034,2026-12-01,9.6940443,4597837.22\n")   # 96.94 typed as 9.69
    res = _run(book, tmp_path, "b")
    bad = [r for r in res["rejections"] if r["stage"] == "trades row 810"]
    reason = bad[0]["reason"] if bad else ""
    assert "likely a bad print" in reason and "is 0.103 times the bond's median trade price 94.2829" in reason
    assert "refused above 5x or below 1/5 of the median" in reason
    assert res["summary"]["pooled_demand_elasticity"] == base["summary"]["pooled_demand_elasticity"]
    for a, b in zip(base["priced"], res["priced"]):
        assert a["demand_elasticity_price"] == b["demand_elasticity_price"]


def test_without_the_screen_one_bad_print_would_move_every_bond(book, tmp_path):
    from bondengine.engine import estimate_demand, load_term_sheets
    _append(book / "trades.csv", "SYN-GSEC-718-2034,2026-12-01,9.6940443,4597837.22\n")
    bonds = load_term_sheets(book / "term_sheets.json").bonds
    cfg = ValidationConfig(as_of=date(2026, 12, 1))
    off = ValidationConfig(as_of=date(2026, 12, 1), max_trade_price_deviation=1e9, max_trade_price_mads=1e9)
    screened = estimate_demand(book / "trades.csv", bonds, cfg).pooled.elasticity
    unscreened = estimate_demand(book / "trades.csv", bonds, off).pooled.elasticity
    assert abs(unscreened - screened) > 1.0      # the pooled value, and so every bond, would shift


def test_a_small_error_is_rejected_where_it_stands_out(book, tmp_path):
    # SYN-FINAL-PERIOD-2027 (2.5 months left) has a robust SD of 0.34%; 4.3% off is 13 of them.
    _append(book / "trades.csv", "SYN-FINAL-PERIOD-2027,2026-12-01,104.2,1000000\n")
    res = _run(book, tmp_path)
    bad = [r for r in res["rejections"] if r["stage"] == "trades row 810"]
    assert bad and "robust standard deviations" in bad[0]["reason"]


def test_positive_elasticity_is_warned_about_everywhere(book, tmp_path, capsys):
    rows = "".join(f"SYN-NCD-785-2029,{100 + k / 10},{1_000_000 * (1 + k / 10)}\n" for k in range(30))
    (book / "trades.csv").write_text("bond_id,price,quantity\n" + rows, encoding="utf-8")
    res = _run(book, tmp_path)
    warn = [w for w in res["warnings"] if w.startswith("SYN-NCD-785-2029: demand elasticity +")]
    assert warn and "is positive" in warn[0] and "interval excludes 0" in warn[0]
    assert any(w.startswith("pooled (all bonds): demand elasticity +") for w in res["warnings"])
    saved = json.loads((tmp_path / "out" / "elasticity.json").read_text(encoding="utf-8"))
    assert saved["warnings"] == res["warnings"]
    assert res["summary"]["demand_warnings"] == len(res["warnings"])
    assert main(["run", "--data", str(book), "--out", str(tmp_path / "o2"), "--no-bench"]) == 0
    assert "Demand elasticity warnings:" in capsys.readouterr().out


def test_bonds_without_their_own_estimate_are_named(book, tmp_path):
    _append(book / "trades.csv", "".join(f"SYN-ZCB-2028,{90 + k / 10},1000\n" for k in range(3)))
    (book / "trades.csv").write_text("bond_id,price,quantity\n"
                                     + "".join(f"SYN-ZCB-2028,{90 + k / 10},1000\n" for k in range(3)),
                                     encoding="utf-8")
    res = _run(book, tmp_path)
    assert any(w.startswith("SYN-ZCB-2028: 3 usable trade prints, fewer than 20") for w in res["warnings"])
    assert any(w.startswith("pooled demand elasticity not estimated") for w in res["warnings"])


def test_sample_book_drops_its_weakly_identified_bonds(sample_dir, tmp_path):
    # The two shortest bonds barely move with the benchmark, so their own IV estimates are not kept.
    res = run_pipeline(sample_dir, tmp_path / "out")
    assert [w.split(":")[0] for w in res["warnings"]] == ["SYN-FINAL-PERIOD-2027", "SYN-ZCB-2028"]
    assert all("weak instrument" in w and w.endswith("the pooled elasticity is used") for w in res["warnings"])
    assert not any("is positive" in w for w in res["warnings"])


# ---------------------------------------------------------------- one-sided quotes
@pytest.mark.parametrize("bid,ask,side", [("100.25", "", "bid"), ("", "100.40", "ask")])
def test_one_sided_quote_is_rejected_not_priced(book, tmp_path, bid, ask, side):
    _append(book / "quotes.csv", f"SYN-NCD-785-2029,2026-12-01,CLEAN_PRICE,{bid},{ask},1000000,x\n")
    res = _run(book, tmp_path)
    rej = [r for r in res["rejections"] if r["stage"] == "quote row 34"]
    assert rej and rej[0]["reason"] == f"one-sided quote ({side} only): a two-sided market is needed for a mid"
    assert res["summary"]["quotes_priced"] == 24


# ---------------------------------------------------------- coupon steps mid-period
def test_mid_period_step_applies_from_its_date():
    b = make_bond(coupon_steps=[["2024-04-15", "0.08"]])          # inside 15-Jan .. 15-Jul-2024
    cf = next(c for c in b.cashflows if c.accrual_start == date(2024, 1, 15))
    # 91 of 182 days at 6%, 91 at 8%: 1.5 + 2.0, where it used to be 3.0 (the step came a period late).
    assert cf.interest == Fraction(7, 2) and cf.rate == Fraction(7, 100)
    nxt = next(c for c in b.cashflows if c.accrual_start == date(2024, 7, 15))
    assert nxt.interest == 4
    ai, ex = b.accrued_interest(date(2024, 5, 15))                # 91 days at 6% + 30 days at 8%
    assert not ex and ai == Fraction(3) * Fraction(91, 182) + Fraction(4) * Fraction(30, 182)
    assert b.accrued_interest(date(2024, 3, 15))[0] == Fraction(3) * Fraction(60, 182)
    i = b.cashflows.index(cf)
    assert float(cf.amount) == pytest.approx(b._amount_f[i], rel=1e-15)


def test_step_on_a_coupon_date_starts_with_that_period():
    b = make_bond(coupon_steps=[["2024-07-15", "0.08"]])
    by_start = {c.accrual_start: c.interest for c in b.cashflows}
    assert by_start[date(2024, 1, 15)] == 3 and by_start[date(2024, 7, 15)] == 4


def test_mid_period_step_with_30_360():
    b = make_bond(day_count="30/360", coupon_steps=[["2024-04-15", "0.08"]])
    cf = next(c for c in b.cashflows if c.accrual_start == date(2024, 1, 15))
    assert cf.interest == Fraction(7, 2)                          # 90 days at 6% + 90 at 8%


# ---------------------------------------------------------- month-end 30/360 coupons
@pytest.mark.parametrize("dc", ["30/360", "30E/360", "30E/360-ISDA"])
def test_month_end_30_360_pays_equal_half_yearly_coupons(dc):
    b = make_bond(issue_date="2025-08-31", maturity_date="2030-08-31", day_count=dc, eom=True)
    assert {c.interest for c in b.cashflows} == {Fraction(3)}    # was 178/360 and 183/360 of 6%
    assert {c.year_fraction for c in b.cashflows} == {Fraction(1, 2)}
    for i, c in enumerate(b.cashflows):
        assert float(c.amount) == pytest.approx(b._amount_f[i], rel=1e-15)


def test_month_end_30_360_accrued_is_the_day_count_capped_at_the_coupon():
    b = make_bond(issue_date="2025-08-31", maturity_date="2030-08-31", day_count="30/360", eom=True)
    ai, _ = b.accrued_interest(date(2026, 12, 1))                 # 31-Aug -> 1-Dec: 91 30/360 days
    assert ai == Fraction(6) * Fraction(91, 360)
    ai, _ = b.accrued_interest(date(2026, 8, 30))                 # 28-Feb -> 30-Aug: 182 days > 180
    assert ai == 3                                               # capped at the coupon


def test_30_360_stub_keeps_the_day_count():
    b = make_bond(issue_date="2025-10-15", maturity_date="2030-08-31", day_count="30/360", eom=True)
    first = b.cashflows[0]                                       # short front stub 15-Oct -> 28-Feb
    assert first.year_fraction == Fraction(133, 360)
    assert {c.interest for c in b.cashflows[1:]} == {Fraction(3)}


# ------------------------------------------------------------------- input files
BAD_STOPS = [
    ("quotes.csv", b"SYN-X,2026-12-01,CLEAN_PRICE,99,100,1,d\xe9aler\n", "quotes.csv line 34: byte 0xe9 is not UTF-8"),
    ("trades.csv", b"SYN-X\xe9,2026-12-01,99,1\n", "trades.csv line 810: byte 0xe9 is not UTF-8"),
    ("holidays_IN.csv", b"2027-01-15,F\xeate\n", "holidays_IN.csv line 5: byte 0xea is not UTF-8"),
]


@pytest.mark.parametrize("name,tail,msg", BAD_STOPS)
def test_non_utf8_file_stops_with_its_name_and_line(book, tmp_path, capsys, name, tail, msg):
    with open(book / name, "ab") as fh:
        fh.write(tail)
    assert main(["run", "--data", str(book), "--out", str(tmp_path / "out"), "--no-bench"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"error: {msg}") and "Traceback" not in err


@pytest.mark.parametrize("name,content,msg", [
    ("term_sheets.json", b"[{", "term_sheets.json: not valid JSON at line 1 column 3"),
    ("config.json", b"{ \xe9 }", "config.json line 1: byte 0xe9 is not UTF-8"),
    ("quotes.csv", b"", "quotes.csv is empty"),
    ("quotes.csv", b"bond_id,trade_date,quote_type,bid,ask,quantity,bid\n", "quotes.csv: column ['bid'] appears"),
    ("quotes.csv", b"bond_id,trade_date,quote_type,bidx,ask\n", "quotes.csv: no 'bid' column"),
    ("quotes.csv", b"bond_id,trade_date,quote_type,bid,ask,qty\n", "quotes.csv: unknown column ['qty']"),
    ("trades.csv", b"bond_id,px,quantity\nX,1,1\n", "trades.csv: no 'price' column"),
])
def test_unusable_file_stops_with_its_name(book, tmp_path, capsys, name, content, msg):
    (book / name).write_bytes(content)
    assert main(["run", "--data", str(book), "--out", str(tmp_path / "out"), "--no-bench"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"error: {msg}") and "Traceback" not in err


def test_unclosed_quote_reports_the_rows_it_swallowed(book, tmp_path):
    lines = (book / "quotes.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    lines[2] = lines[2].replace(",dealer-1", ',"dealer-1')          # line 3 opens a quote that never closes
    (book / "quotes.csv").write_text("".join(lines), encoding="utf-8")
    res = _run(book, tmp_path)
    rej = [r for r in res["rejections"] if r["stage"] == "quote row 3"]
    assert rej and rej[0]["reason"].startswith("a quoted field runs from line 3 to line 33")
    assert rej[0]["bond_id"] == "SYN-GSEC-718-2034"


@pytest.mark.parametrize("row,reason", [
    ("SYN-NCD-785-2029,2026-12-01,CLEAN_PRICE,100.2,100.3,1000,dealer-1,EXTRA\n",
     "row has 8 fields but the header has 7"),
    ("SYN-NCD-785-2029,2026-12-01,CLEAN_PRICE,100.2\n", "row has 4 fields but the header has 7"),
])
def test_rows_of_the_wrong_width_are_rejected_not_guessed(book, tmp_path, row, reason):
    _append(book / "quotes.csv", row)
    res = _run(book, tmp_path)
    assert {"bond_id": "SYN-NCD-785-2029", "stage": "quote row 34", "reason": reason} in res["rejections"]
    assert res["summary"]["quotes_priced"] == 24


def test_trade_row_of_the_wrong_width_is_rejected(book, tmp_path):
    _append(book / "trades.csv", "SYN-GSEC-718-2034,2026-12-01,98.1,1000,77\n")
    res = _run(book, tmp_path)
    assert {"bond_id": "SYN-GSEC-718-2034", "stage": "trades row 810",
            "reason": "row has 5 fields but the header has 4"} in res["rejections"]


def test_headers_match_whatever_their_case_and_spaces(book, tmp_path):
    base = _run(book, tmp_path, "a")
    for name, old, new in (("quotes.csv", "bid,ask", " Bid ,ASK"), ("trades.csv", "price,quantity", "Price,Quantity")):
        text = (book / name).read_text(encoding="utf-8")
        (book / name).write_text(text.replace(old, new, 1), encoding="utf-8")
    res = _run(book, tmp_path, "b")
    assert res["summary"] == base["summary"]


def test_blank_lines_keep_row_numbers_true_to_the_file(book, tmp_path):
    base = {(r["bond_id"], r["reason"]): r["stage"] for r in _run(book, tmp_path, "a")["rejections"]
            if r["stage"].startswith("quote row")}
    text = (book / "quotes.csv").read_text(encoding="utf-8")
    first, rest = text.split("\n", 1)
    (book / "quotes.csv").write_text(first + "\n\n" + rest, encoding="utf-8")   # blank line 2
    moved = {(r["bond_id"], r["reason"]): r["stage"] for r in _run(book, tmp_path, "b")["rejections"]
             if r["stage"].startswith("quote row")}
    assert moved == {k: f"quote row {int(v.split()[-1]) + 1}" for k, v in base.items()}


def test_bad_curve_file_costs_only_the_z_spread(book, tmp_path):
    _append(book / "curve.csv", "ZERO,15,0.07,0,junk\n")
    res = _run(book, tmp_path)
    curve = [r for r in res["rejections"] if r["stage"] == "curve"]
    assert curve and "curve.csv line 13: row has 5 fields but the header has 4" in curve[0]["reason"]
    assert res["summary"]["quotes_priced"] == 24
