"""The former known limits, now fixed: PAR stub coupons on the curve, the
Z-spread's time origin, simultaneity bias in demand elasticity (IV, with the
benchmark yield on each print's date as the instrument), weak identification
and the sign of a noisy estimate, and the trade-print screen's thresholds
(checked by simulation)."""
import csv
import json
import math
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine.curve import CurveInstrument, ZeroCurve, curve_dirty_price, z_spread
from bondengine.elasticity import ElasticityEstimate, estimate_elasticity
from bondengine.engine import WEAK_INSTRUMENT_F, run_pipeline, sign_messages
from bondengine.marketdata import Benchmark, ValidationConfig, load_benchmark_csv
from bondengine.synthetic import simulate_trades
from tests.conftest import make_bond

ROOT = Path(__file__).resolve().parents[1]

INSTR = [CurveInstrument("ZERO", 0.25, 0.056), CurveInstrument("ZERO", 1, 0.0585),
         CurveInstrument("PAR", 2, 0.060, 2), CurveInstrument("PAR", 5, 0.063, 2),
         CurveInstrument("PAR", 10, 0.065, 2), CurveInstrument("PAR", 30, 0.069, 2)]


# ------------------------------------------------------------- PAR stub coupons
def test_par_stub_pays_only_for_the_time_it_covers():
    t, a = CurveInstrument("PAR", 2.25, 0.06, 2).cash_flows()
    assert list(t) == pytest.approx([0.25, 0.75, 1.25, 1.75, 2.25])
    assert list(a) == pytest.approx([0.06 * 0.25, 0.03, 0.03, 0.03, 1.03])   # not 0.03 for the stub
    t, a = CurveInstrument("PAR", 2.0, 0.06, 2).cash_flows()                 # whole periods: unchanged
    assert list(a) == pytest.approx([0.03, 0.03, 0.03, 1.03])


def test_stub_par_rate_from_a_flat_curve_bootstraps_back_to_that_curve():
    r = 0.06                                           # flat, continuously compounded
    t, _ = CurveInstrument("PAR", 2.25, 0.05, 2).cash_flows()
    df = np.exp(-r * t)
    weights = np.full(t.size, 0.5)
    weights[0] = t[0]                                  # the stub's accrual, 0.25 years
    par = (1 - df[-1]) / float(np.dot(weights, df))    # the par rate of a stub bond on that curve
    curve = ZeroCurve.bootstrap([CurveInstrument("ZERO", 0.25, math.expm1(r)),
                                 CurveInstrument("PAR", 2.25, par, 2)])
    assert curve.log_df(2.25) == pytest.approx(-r * 2.25, abs=1e-13)        # flat curve recovered
    full_coupon = (1 - df[-1]) / (0.5 * float(df.sum()))                     # the old, full-coupon treatment
    bad = ZeroCurve.bootstrap([CurveInstrument("ZERO", 0.25, math.expm1(r)),
                               CurveInstrument("PAR", 2.25, full_coupon, 2)])
    assert abs(bad.log_df(2.25) + r * 2.25) > 1e-4                           # it would not have been


@pytest.mark.parametrize("tenor,freq", [(2.25, 2), (3.1, 4), (7.5, 1)])
def test_stub_par_instruments_reprice_to_par(tenor, freq):
    insts = INSTR + [CurveInstrument("PAR", tenor, 0.0625, freq)]
    curve = ZeroCurve.bootstrap(insts)
    for inst in insts:
        assert curve.reprice(inst) == pytest.approx(1.0, abs=1e-13)


# ------------------------------------------------------------ Z-spread time origin
@pytest.mark.parametrize("z", [-0.01, 0.0, 0.0125, 0.08])
def test_z_spread_discounts_from_the_curve_date(z):
    curve = ZeroCurve.bootstrap(INSTR)
    b = make_bond(calendar="WEEKENDS")
    as_of, settle = date(2025, 2, 3), date(2025, 2, 4)        # T+1
    prof = b.profile(settle)
    o = 1 / 365
    t = np.asarray(prof.pay_years)
    dirty = float(np.sum(np.asarray(prof.amounts) * curve.df(o + t) / curve.df(o) * np.exp(-z * t)))
    assert curve_dirty_price(curve, prof.pay_years, prof.amounts, z, o) == pytest.approx(dirty, rel=1e-15)
    assert z_spread(b, curve, settle, dirty - prof.accrued, as_of) == pytest.approx(z, abs=1e-12)
    # Restarting the curve at settlement shifts every pillar a day: a different, wrong spread.
    assert abs(z_spread(b, curve, settle, dirty - prof.accrued) - z) > 1e-6


def test_z_spread_with_settlement_on_the_curve_date_is_unchanged():
    curve = ZeroCurve.bootstrap(INSTR)
    b = make_bond(calendar="WEEKENDS")
    s = date(2025, 2, 4)
    prof = b.profile(s)
    dirty = curve_dirty_price(curve, prof.pay_years, prof.amounts, 0.01)
    assert z_spread(b, curve, s, dirty - prof.accrued, s) == pytest.approx(
        z_spread(b, curve, s, dirty - prof.accrued), abs=1e-15)


# -------------------------------------------------------- simultaneity: IV vs OLS
def _book(rng, impact, bonds=8, n=400):
    p, q, z, g = [], [], [], []
    for k in range(bonds):
        for t in simulate_trades(rng, f"B{k}", 100.0, 1.0 + k, -9.0, n, price_impact=impact):
            p.append(t["price"]), q.append(t["quantity"]), z.append(t["instrument"]), g.append(k)
    return p, q, z, g


def test_iv_removes_the_simultaneity_bias_that_ols_has():
    p, q, z, g = _book(np.random.default_rng(5), impact=0.02)
    ols = estimate_elasticity(p, q, g)
    iv = estimate_elasticity(p, q, g, instruments=z)
    assert iv.method == "IV" and iv.ols_elasticity == pytest.approx(ols.elasticity)
    assert iv.ci_low < -9.0 < iv.ci_high                     # IV recovers the truth
    assert not ols.ci_low < -9.0 < ols.ci_high               # OLS is biased towards zero
    assert ols.elasticity > iv.elasticity + 1.0
    assert iv.first_stage_f > 100


def test_iv_interval_coverage_is_close_to_nominal():
    rng = np.random.default_rng(6)
    reps, hits = 400, 0
    for _ in range(reps):
        t = simulate_trades(rng, "B", 100.0, 5.0, -4.0, 80, price_impact=0.02)
        est = estimate_elasticity([x["price"] for x in t], [x["quantity"] for x in t],
                                  instruments=[x["instrument"] for x in t])
        hits += est.ci_low <= -4.0 <= est.ci_high
    assert 0.92 <= hits / reps <= 0.98                       # binomial SE at 400 draws: 1.1 pp


def test_an_instrument_unrelated_to_price_is_flagged_weak():
    rng = np.random.default_rng(7)
    t = simulate_trades(rng, "B", 100.0, 5.0, -9.0, 200, price_impact=0.02)
    est = estimate_elasticity([x["price"] for x in t], [x["quantity"] for x in t],
                              instruments=rng.normal(size=200))
    assert est.first_stage_f < 10


def test_instrument_errors():
    with pytest.raises(ValueError, match="match prices"):
        estimate_elasticity([100, 101, 99, 98, 102, 97], [1, 2, 3, 4, 5, 6], instruments=[1, 2])
    with pytest.raises(ValueError, match="does not move prices"):
        estimate_elasticity([100, 101, 99, 98, 102, 97], [1, 2, 3, 4, 5, 6], instruments=[1] * 6)


def test_sample_book_is_fitted_by_iv_and_recovers_the_true_elasticity(sample_dir, tmp_path):
    run_pipeline(sample_dir, tmp_path / "out")
    pooled = json.loads((tmp_path / "out" / "elasticity.json").read_text())["pooled_fixed_effects"]
    assert pooled["method"] == "IV" and pooled["first_stage_f"] > 100
    assert pooled["ci_low"] < -9.0 < pooled["ci_high"]       # the generator's MEAN_TRUE_ELASTICITY
    assert pooled["ols_elasticity"] > pooled["elasticity"] + 1.0


def _copy(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    return data


def _rewrite_trades(data, fn):
    """Rewrite trades.csv row by row with fn(dict) -> dict (or None to drop the column set)."""
    with open(data / "trades.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows = [fn(r) for r in rows]
    with open(data / "trades.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_without_an_instrument_the_fit_is_ols_and_says_so(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    (data / "benchmark.csv").unlink()
    res = run_pipeline(data, tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "elasticity.json").read_text())
    assert saved["pooled_fixed_effects"]["method"] == "OLS" and saved["instrument"] == "none (OLS)"
    assert any(w.startswith("trades.csv has no instrument, so elasticities are OLS") for w in res["warnings"])


def test_a_benchmark_without_trade_dates_cannot_be_matched(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    _rewrite_trades(data, lambda r: {k: v for k, v in r.items() if k != "trade_date"})
    res = run_pipeline(data, tmp_path / "out")
    assert any(w.startswith("benchmark.csv is present but trades.csv has no trade_date column")
               for w in res["warnings"])


def test_an_instrument_column_gives_the_same_fit_as_the_benchmark_it_holds(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    with open(data / "benchmark.csv", encoding="utf-8") as fh:
        bench = {r["date"]: r["yield"] for r in csv.DictReader(fh)}
    via_bench = run_pipeline(data, tmp_path / "a")
    _rewrite_trades(data, lambda r: {**r, "instrument": bench[r["trade_date"]]})
    via_column = run_pipeline(data, tmp_path / "b")
    a = json.loads((tmp_path / "a" / "elasticity.json").read_text())
    b = json.loads((tmp_path / "b" / "elasticity.json").read_text())
    assert (a["instrument"], b["instrument"]) == ("benchmark.csv", "instrument column")
    assert b["pooled_fixed_effects"] == a["pooled_fixed_effects"]
    assert "trades.csv has its own instrument column, so benchmark.csv is not used" in via_column["notes"]
    assert via_bench["warnings"] == via_column["warnings"]


def test_a_row_without_its_instrument_is_rejected(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    _rewrite_trades(data, lambda r: {**r, "instrument": "0.065"})
    with open(data / "trades.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,2026-12-01,98.1,1000,\nSYN-GSEC-718-2034,2026-12-01,98.1,1000,abc\n")
    rej = {r["stage"]: r["reason"] for r in run_pipeline(data, tmp_path / "out")["rejections"]}
    assert rej["trades row 810"].startswith("instrument is missing")
    assert rej["trades row 811"] == "instrument 'abc' is not a number"


# ------------------------------------------------- the benchmark yield as instrument
def test_each_print_uses_the_last_benchmark_close_on_or_before_its_date():
    bm = Benchmark((date(2026, 11, 26), date(2026, 11, 27), date(2026, 11, 30)), (0.0650, 0.0652, 0.0649))
    assert bm.on(date(2026, 11, 27)) == (date(2026, 11, 27), 0.0652)
    assert bm.on(date(2026, 11, 29)) == (date(2026, 11, 27), 0.0652)     # Sunday: Friday's close
    assert bm.on(date(2026, 11, 25)) is None


@pytest.mark.parametrize("row,reason", [
    ("SYN-GSEC-718-2034,2026-12-02,98.1,1000", "trade_date 2026-12-02 is after as-of 2026-12-01"),
    ("SYN-GSEC-718-2034,01/12/2026,98.1,1000", "trade_date '01/12/2026' is not a YYYY-MM-DD date"),
    ("SYN-GSEC-718-2034,,98.1,1000", "trade_date '' is not a YYYY-MM-DD date"),
    ("SYN-GSEC-718-2034,2025-01-06,98.1,1000",
     "no benchmark yield on or before 2025-01-06 (benchmark.csv starts 2025-10-27)"),
])
def test_a_print_the_benchmark_cannot_date_is_rejected(sample_dir, tmp_path, row, reason):
    data = _copy(sample_dir, tmp_path)
    with open(data / "trades.csv", "a", encoding="utf-8") as fh:
        fh.write(row + "\n")
    rej = {r["stage"]: r["reason"] for r in run_pipeline(data, tmp_path / "out")["rejections"]}
    assert rej["trades row 810"] == reason


def test_a_print_after_a_gap_in_the_benchmark_is_rejected(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    lines = (data / "benchmark.csv").read_text(encoding="utf-8").splitlines()
    kept = [l for l in lines if not "2026-11-20" <= l[:10] <= "2026-11-30"]   # a missing fortnight
    (data / "benchmark.csv").write_text("\n".join(kept) + "\n", encoding="utf-8")
    with open(data / "trades.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,2026-11-30,98.1,1000\n")
    rej = {r["stage"]: r["reason"] for r in run_pipeline(data, tmp_path / "out")["rejections"]}
    assert rej["trades row 810"] == ("latest benchmark yield before 2026-11-30 is from 2026-11-19, "
                                     "11 days earlier (max_staleness_days 5)")


@pytest.mark.parametrize("body,message", [
    ("date,yield\n2026-11-30,6.52\n", "benchmark.csv line 2: yield 6.52 outside sanity band [-0.1, 2.0] "
                                      "(yields are decimals: 0.08 means 8%)"),
    ("date,yield\n2026-11-30,0.065\n2026-11-30,0.066\n", "benchmark.csv line 3: 2026-11-30 already has a "
                                                          "yield on line 2"),
    ("date,yield\n30-11-2026,0.065\n", "benchmark.csv line 2: date '30-11-2026' is not a YYYY-MM-DD date"),
    ("date,yield\n2026-11-30,\n", "benchmark.csv line 2: yield must be a finite number, got ''"),
    ("date,yield\n2026-11-30,nan\n", "benchmark.csv line 2: yield must be a finite number, got 'nan'"),
    ("date,yield\n", "benchmark.csv has a header but no rows"),
    ("day,yield\n2026-11-30,0.065\n", "no 'date' column"),
])
def test_a_bad_benchmark_file_stops_the_run_naming_the_line(sample_dir, tmp_path, body, message):
    data = _copy(sample_dir, tmp_path)
    (data / "benchmark.csv").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        run_pipeline(data, tmp_path / "out")
    assert message in str(exc.value)


def test_benchmark_comment_lines_and_extra_columns_are_allowed(tmp_path):
    (tmp_path / "b.csv").write_text("date,yield,source\n# closing levels\n2026-11-30,0.065,x\n",
                                    encoding="utf-8")
    bm = load_benchmark_csv(tmp_path / "b.csv", ValidationConfig(as_of=date(2026, 12, 1)))
    assert bm.dates == (date(2026, 11, 30),) and bm.yields == (0.065,)


# ------------------------------------------------- weak identification and the sign of a noisy estimate
def test_a_weakly_identified_bond_uses_the_pooled_value(sample_dir, tmp_path):
    res = run_pipeline(sample_dir, tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "elasticity.json").read_text())
    pooled = saved["pooled_fixed_effects"]["elasticity"]
    for bid in ("SYN-FINAL-PERIOD-2027", "SYN-ZCB-2028"):        # 2.5 and 13 months to maturity
        assert bid not in saved["per_bond"]
        assert any(w.startswith(f"{bid}: weak instrument (first-stage F ") for w in res["warnings"])
        rows = [r for r in res["priced"] if r["bond_id"] == bid]
        assert rows and all(r["demand_elasticity_price"] == pooled for r in rows)
    assert all(v["first_stage_f"] >= WEAK_INSTRUMENT_F for v in saved["per_bond"].values())


def _est(value, lo, hi):
    return ElasticityEstimate(value, 1.0, lo, hi, 0.1, 50, 1, 0.95, "IV", 50.0, value)


def test_a_noisy_positive_estimate_that_pricing_does_not_use_is_a_note():
    warnings, notes = sign_messages([("B", _est(3.0, -5.0, 11.0))], {"B": (-8.0, 0.1)})
    assert warnings == [] and notes == [
        "B: own estimate +3 is positive but not significant (interval -5 to +11); shrinkage towards "
        "the pooled value gives -8, which pricing uses"]


@pytest.mark.parametrize("est,shrunk", [
    (_est(3.0, 1.0, 5.0), (-8.0, 0.1)),        # significant: the data say demand rises with price
    (_est(3.0, -5.0, 11.0), (0.5, 0.9)),       # not significant, but pricing would use a positive value
])
def test_a_positive_estimate_that_is_significant_or_used_is_a_warning(est, shrunk):
    warnings, notes = sign_messages([("B", est)], {"B": shrunk})
    assert notes == [] and len(warnings) == 1 and "B: demand elasticity +3 is positive" in warnings[0]


def test_a_positive_pooled_estimate_is_always_a_warning():
    warnings, notes = sign_messages([("pooled (all bonds)", _est(2.0, -1.0, 5.0))], {})
    assert notes == [] and warnings[0].startswith("pooled (all bonds): demand elasticity +2 is positive")


# ------------------------------------------------- trade-screen thresholds, by simulation
def test_screen_defaults_reject_no_clean_print_and_every_decimal_shift():
    sys.path.insert(0, str(ROOT / "scripts"))
    import screen_study
    cfg = ValidationConfig(as_of=date(2026, 12, 1))
    dev, mads = cfg.max_trade_price_deviation, cfg.max_trade_price_mads
    bad, total = screen_study.false_rejections(dev, mads, reps=12)
    assert total > 10_000 and bad == 0
    for name in ("x10 (decimal shift)", "/10 (decimal shift)"):
        assert screen_study.detection(dev, mads, screen_study.ERRORS[name], reps=12) == 1.0
    # A fixed 15% band would wrongly reject prints of long, volatile bonds.
    assert screen_study.false_rejections(0.15, mads, reps=12)[0] > 100


def test_the_simulator_takes_given_yield_moves():
    t = simulate_trades(np.random.default_rng(1), "B", 100.0, 5.0, -9.0, 3, yield_moves=[0.0, 0.01, -0.01])
    assert [x["instrument"] for x in t] == [0.0, 0.01, -0.01]
    with pytest.raises(ValueError, match="yield_moves needs 4 values, got 3"):
        simulate_trades(np.random.default_rng(1), "B", 100.0, 5.0, -9.0, 4, yield_moves=[0.0, 0.01, -0.01])


# ------------------------------------------------- the estimator when the data break its assumptions
@pytest.mark.parametrize("scenario", ["heavy tails", "uneven noise", "few prints", "mixed bonds"])
def test_iv_stays_on_target_when_the_data_break_its_assumptions(scenario):
    sys.path.insert(0, str(ROOT / "scripts"))
    from elasticity_study import study
    r = study(scenario, reps=120)
    assert abs(r["iv_mean"] - r["target"]) < 0.4
    assert 0.88 <= r["iv_cover"] <= 1.0                      # binomial SE at 120 draws: 2 pp
    assert r["ols_mean"] > r["iv_mean"] + 1.0                # OLS still biased towards zero


def test_an_invalid_instrument_breaks_iv_as_documented():
    sys.path.insert(0, str(ROOT / "scripts"))
    from elasticity_study import study
    r = study("bad instrument", reps=60)
    assert r["iv_cover"] < 0.2 and r["iv_mean"] < -11.0


def test_sample_book_pools_bonds_partially_and_keeps_their_order(sample_dir, tmp_path):
    # The generator gives each bond its own true elasticity (-12 for SYN-EOM-FEB-2036,
    # -6 for SYN-ISDA-BACKSTUB-2035), so shrinkage keeps part of each bond's own estimate.
    run_pipeline(sample_dir, tmp_path / "out")
    per_bond = json.loads((tmp_path / "out" / "elasticity.json").read_text())["per_bond"]
    assert all(0 < v["shrinkage_weight"] < 1 for v in per_bond.values())
    used = {k: v["shrunk_elasticity"] for k, v in per_bond.items()}
    assert used["SYN-EOM-FEB-2036"] < used["SYN-ISDA-BACKSTUB-2035"] and len(set(used.values())) == len(used)
