"""Regenerate data/sample/ deterministically.

    python scripts/make_sample_data.py

Term sheets are hand-written to cover the supported conventions. Quotes are
priced off the sample curve plus one seeded credit spread per bond; yesterday's
quote differs from today's by the benchmark's move that day plus a few bp of
noise, as a real bond's would. Trade prints are drawn with a known elasticity
per bond (TRUE_ELASTICITY, averaging -9) so the estimator, and its partial
pooling across bonds, can be checked against it.
Each print has a trade date in the last year; its price moves with
a shared benchmark yield (benchmark.csv, a random walk) through the bond's
duration, and demand also moves it. The engine looks up the benchmark yield
on each print's date as its instrument, as it would with real data, so the IV
estimate can be checked against OLS. All identifiers and issuers are synthetic.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondengine.calendars import get_calendar, load_market_holidays  # noqa: E402
from bondengine.curve import load_curve_csv  # noqa: E402
from bondengine.instrument import Bond, TermSheet  # noqa: E402
from bondengine.pricing import price_from_yield, yield_to_worst  # noqa: E402
from bondengine.synthetic import simulate_trades  # noqa: E402

OUT = ROOT / "data" / "sample"
AS_OF = date(2026, 12, 1)
SEED = 20261201
# Each bond's true price elasticity of demand. They differ by bond, so the
# partial pooling has something to find, and average -9 over the bonds whose
# instrument is strong (the short-dated last three are weakly identified).
TRUE_ELASTICITY = {
    "SYN-EOM-FEB-2036": -12.0, "SYN-ISDA-BACKSTUB-2035": -6.0, "SYN-GSEC-718-2034": -11.0,
    "SYN-CALL-875-2033": -7.0, "SYN-LONGSTUB-2032": -10.0, "SYN-STEPUP-2031": -8.0,
    "SYN-ACT360-2030": -13.0, "SYN-AMORT-840-2030": -5.0, "SYN-NCD-785-2029": -9.0,
    "SYN-ZCB-2028": -9.0, "SYN-MONTHLY-925-2027": -9.0, "SYN-FINAL-PERIOD-2027": -9.0,
}
MEAN_TRUE_ELASTICITY = -9.0
QUOTE_DAILY_NOISE = 0.0002     # 2 bp of bond-specific yield change a day on top of the benchmark move
# Demand also moves the price (a buyer wanting size pays up), as in a real market.
# This is what biases OLS; the benchmark yield move written as `instrument` does not.
PRICE_IMPACT = 0.02
BENCHMARK_START = 0.0650       # the sample curve's 10-year par rate
BENCHMARK_DAILY_VOL = 0.0004   # 4 bp a day, typical for a 10-year government yield
TRADE_WINDOW_DAYS = 250        # a year of business days, the usual history for a trade-data estimate

TERM_SHEETS = [
    {"bond_id": "SYN-GSEC-718-2034", "issuer": "Sovereign (synthetic)", "issue_date": "2024-07-24",
     "maturity_date": "2034-07-24", "coupon_rate": "0.0718", "frequency": 2, "day_count": "30E/360",
     "calendar": "IN", "settlement_lag": 1, "ex_coupon_days": 1, "yield_convention": "STREET"},
    {"bond_id": "SYN-NCD-785-2029", "issuer": "Issuer A (synthetic)", "issue_date": "2024-03-15",
     "maturity_date": "2029-03-15", "coupon_rate": "0.0785", "frequency": 1, "day_count": "ACT/ACT-SEBI",
     "calendar": "IN", "bdc": "FOLLOWING", "maturity_bdc": "PRECEDING", "adjust_final_accrual": True,
     "yield_convention": "XIRR"},
    {"bond_id": "SYN-AMORT-840-2030", "issuer": "Issuer B (synthetic)", "issue_date": "2025-06-30",
     "maturity_date": "2030-06-30", "coupon_rate": "0.0840", "frequency": 4, "day_count": "ACT/365F",
     "calendar": "IN", "eom": True, "yield_convention": "XIRR",
     "amortization": [["2028-06-30", "25"], ["2029-06-30", "25"]]},
    {"bond_id": "SYN-STEPUP-2031", "issuer": "Issuer C (synthetic)", "issue_date": "2023-09-01",
     "maturity_date": "2031-09-01", "coupon_rate": "0.0800", "frequency": 2, "day_count": "ACT/365F",
     "calendar": "IN", "coupon_steps": [["2027-09-01", "0.0850"], ["2029-09-01", "0.0900"]]},
    {"bond_id": "SYN-CALL-875-2033", "issuer": "Issuer D (synthetic)", "issue_date": "2023-11-20",
     "maturity_date": "2033-11-20", "coupon_rate": "0.0875", "frequency": 1, "day_count": "ACT/ACT-SEBI",
     "calendar": "IN", "yield_convention": "XIRR",
     "call_schedule": [["2028-11-20", "100"], ["2030-11-20", "100"]]},
    {"bond_id": "SYN-ZCB-2028", "issuer": "Issuer E (synthetic)", "issue_date": "2025-01-10",
     "maturity_date": "2028-01-10", "coupon_rate": "0", "frequency": 0, "day_count": "ACT/365F",
     "yield_frequency": 1, "calendar": "IN"},
    {"bond_id": "SYN-LONGSTUB-2032", "issuer": "Issuer F (synthetic)", "issue_date": "2025-05-05",
     "maturity_date": "2032-11-15", "coupon_rate": "0.0725", "frequency": 2, "day_count": "ACT/ACT-ICMA",
     "stub": "LONG_FRONT", "calendar": "IN"},
    {"bond_id": "SYN-EOM-FEB-2036", "issuer": "Issuer G (synthetic)", "issue_date": "2025-08-31",
     "maturity_date": "2036-02-29", "coupon_rate": "0.0690", "frequency": 2, "day_count": "30/360",
     "eom": True, "calendar": "WEEKENDS"},
    {"bond_id": "SYN-MONTHLY-925-2027", "issuer": "Issuer H (synthetic)", "issue_date": "2024-12-15",
     "maturity_date": "2027-12-15", "coupon_rate": "0.0925", "frequency": 12, "day_count": "ACT/365F",
     "calendar": "IN", "yield_convention": "XIRR"},
    {"bond_id": "SYN-ACT360-2030", "issuer": "Issuer J (synthetic)", "issue_date": "2025-06-30",
     "maturity_date": "2030-06-30", "coupon_rate": "0.0550", "frequency": 2, "day_count": "ACT/360",
     "bdc": "MODIFIED_FOLLOWING", "maturity_bdc": "MODIFIED_FOLLOWING", "calendar": "WEEKENDS",
     "settlement_lag": 2},
    {"bond_id": "SYN-ISDA-BACKSTUB-2035", "issuer": "Issuer K (synthetic)", "issue_date": "2025-04-10",
     "maturity_date": "2035-01-31", "coupon_rate": "0.0705", "frequency": 1, "day_count": "ACT/ACT-ISDA",
     "stub": "SHORT_BACK", "calendar": "IN"},
    {"bond_id": "SYN-FINAL-PERIOD-2027", "issuer": "Issuer L (synthetic)", "issue_date": "2022-02-15",
     "maturity_date": "2027-02-15", "coupon_rate": "0.0610", "frequency": 2, "day_count": "30E/360-ISDA",
     "calendar": "IN"},
    {"bond_id": "SYN-BAD-DATES", "issue_date": "2030-01-01", "maturity_date": "2025-01-01",
     "coupon_rate": "0.07", "frequency": 2, "day_count": "ACT/365F"},
    {"bond_id": "SYN-BAD-CONVENTION", "issue_date": "2024-01-01", "maturity_date": "2029-01-01",
     "coupon_rate": "0.07", "frequency": 2, "day_count": "ACT/999"},
]

CURVE = [("ZERO", 0.25, 0.0560, 0), ("ZERO", 0.5, 0.0570, 0), ("ZERO", 1, 0.0585, 0),
         ("PAR", 2, 0.0600, 2), ("PAR", 3, 0.0610, 2), ("PAR", 5, 0.0630, 2), ("PAR", 7, 0.0640, 2),
         ("PAR", 10, 0.0650, 2), ("PAR", 15, 0.0670, 2), ("PAR", 20, 0.0680, 2), ("PAR", 30, 0.0690, 2)]

CONFIG = {"as_of": str(AS_OF), "max_staleness_days": 5, "min_price": 1.0, "max_price": 500.0,
          "min_yield": -0.10, "max_yield": 2.0, "max_relative_spread": 0.05,
          "max_yield_spread": 0.005}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # newline="\n": the same bytes on Windows as on Linux
    (OUT / "term_sheets.json").write_text(json.dumps(TERM_SHEETS, indent=2), encoding="utf-8", newline="\n")
    (OUT / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8", newline="\n")
    with open(OUT / "curve.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["kind", "tenor_years", "rate", "frequency"])
        w.writerows(CURVE)
    with open(OUT / "holidays_IN.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("date,name\n# illustrative movable holidays; replace with the exchange-published list\n"
                 "2026-11-09,Illustrative movable holiday\n2027-03-22,Illustrative movable holiday\n")

    curve = load_curve_csv(OUT / "curve.csv")
    rng = np.random.default_rng(SEED)
    trng = np.random.default_rng(SEED + 1)    # trades have their own stream, so they never move the quotes
    bench = benchmark_series(trng)
    bench_on = dict(bench)
    quotes, trades = [], []
    for raw in TERM_SHEETS:
        try:
            bond = Bond(TermSheet.from_dict(raw))
        except ValueError:
            continue
        spread = rng.uniform(0.004, 0.025)   # the bond's credit spread, the same on both days
        for lag in (1, 0):  # yesterday's and today's quote
            trade_date = date.fromordinal(AS_OF.toordinal() - lag)
            if not bond.calendar.is_business_day(trade_date):
                continue
            settle = bond.settlement_date(trade_date)
            ttm = (bond.ts.maturity_date - settle).days / 365.0
            y = float(curve.zero_rate(ttm)) + spread
            if lag:   # yesterday: today's level less the benchmark's move since, plus bond-specific noise
                y += bench_on.get(trade_date, bench_on[AS_OF]) - bench_on[AS_OF] + rng.normal(0.0, QUOTE_DAILY_NOISE)
            r = price_from_yield(bond, settle, y)
            half = rng.uniform(0.02, 0.10)
            qty = float(rng.choice([1e6, 5e6, 1e7, 2.5e7]))
            if lag == 0 and raw["bond_id"] == "SYN-CALL-875-2033":
                ytw = yield_to_worst(bond, settle, r.clean).yield_   # a callable bond is quoted to worst
                quotes.append([raw["bond_id"], str(trade_date), "YIELD", f"{ytw + 0.0005:.6f}",
                               f"{ytw - 0.0005:.6f}", f"{qty:.0f}", "dealer-2"])
            else:
                quotes.append([raw["bond_id"], str(trade_date), "CLEAN_PRICE", f"{r.clean - half:.4f}",
                               f"{r.clean + half:.4f}", f"{qty:.0f}", "dealer-1"])
            if lag == 0:
                window = [d for d, _ in bench[-TRADE_WINDOW_DAYS:]
                          if d > bond.ts.issue_date and bond.calendar.is_business_day(d)]
                n = int(trng.integers(40, 90))
                days = sorted(window[i] for i in trng.integers(0, len(window), n))
                moves = [bench_on[d] - bench_on[AS_OF] for d in days]   # yield then, relative to today
                for d, t in zip(days, simulate_trades(trng, raw["bond_id"], r.clean, r.modified_duration,
                                                      TRUE_ELASTICITY[raw["bond_id"]], n,
                                                      price_impact=PRICE_IMPACT,
                                                      yield_moves=moves)):
                    trades.append([t["bond_id"], str(d), t["price"], t["quantity"]])
    # Deliberately bad rows: each must be rejected with a reason.
    quotes += [
        ["SYN-NCD-785-2029", str(AS_OF), "CLEAN_PRICE", "101.50", "100.90", "5000000", "crossed"],
        ["SYN-GSEC-718-2034", "2026-11-02", "CLEAN_PRICE", "99.10", "99.20", "5000000", "stale"],
        ["SYN-UNKNOWN-001", str(AS_OF), "CLEAN_PRICE", "99.00", "99.10", "1000000", "unknown"],
        ["SYN-ZCB-2028", str(AS_OF), "CLEAN_PRICE", "-5.00", "", "1000000", "negative"],
        ["SYN-ACT360-2030", "not-a-date", "CLEAN_PRICE", "99.0", "99.1", "1000000", "garbled"],
        ["SYN-STEPUP-2031", str(AS_OF), "CLEAN_PRICE", "", "", "1000000", "empty"],
        ["SYN-MONTHLY-925-2027", str(AS_OF), "CLEAN_PRICE", "80.00", "95.00", "1000000", "wide"],
        ["SYN-LONGSTUB-2032", str(AS_OF), "CLEAN_PRICE", "nan", "99.0", "1000000", "nan"],
    ]
    with open(OUT / "quotes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "trade_date", "quote_type", "bid", "ask", "quantity", "source"])
        w.writerows(quotes)
    with open(OUT / "trades.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "trade_date", "price", "quantity"])
        w.writerows(trades)
    with open(OUT / "benchmark.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["date", "yield"])
        w.writerows([str(d), f"{y:.6f}"] for d, y in bench)
    print(f"wrote {len(quotes)} quotes, {len(trades)} trades and {len(bench)} benchmark closes to {OUT}")


def benchmark_series(rng: np.random.Generator) -> list[tuple[date, float]]:
    """Daily benchmark closes on IN business days over ~13 months to AS_OF, rounded as published."""
    cal = get_calendar("IN", load_market_holidays(OUT))
    days = [d for d in (date.fromordinal(AS_OF.toordinal() - k) for k in range(400, -1, -1))
            if cal.is_business_day(d)]
    path = BENCHMARK_START + np.cumsum(rng.normal(0.0, BENCHMARK_DAILY_VOL, len(days)))
    return [(d, round(float(y), 6)) for d, y in zip(days, path)]


if __name__ == "__main__":
    main()
