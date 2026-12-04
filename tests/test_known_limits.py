"""The former known limits, now fixed: PAR stub coupons on the curve, the
Z-spread's time origin, simultaneity bias in demand elasticity (IV), and the
trade-print screen's thresholds (checked by simulation)."""
import json
import math
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine.curve import CurveInstrument, ZeroCurve, curve_dirty_price, z_spread
from bondengine.elasticity import estimate_elasticity
from bondengine.engine import run_pipeline
from bondengine.marketdata import ValidationConfig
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
    assert pooled["ci_low"] < -9.0 < pooled["ci_high"]       # the generator's TRUE_ELASTICITY
    assert pooled["ols_elasticity"] > pooled["elasticity"] + 1.0


def test_without_an_instrument_the_fit_is_ols_and_says_so(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    lines = (data / "trades.csv").read_text(encoding="utf-8").splitlines()
    (data / "trades.csv").write_text("\n".join(l.rsplit(",", 1)[0] for l in lines) + "\n", encoding="utf-8")
    res = run_pipeline(data, tmp_path / "out")
    pooled = json.loads((tmp_path / "out" / "elasticity.json").read_text())["pooled_fixed_effects"]
    assert pooled["method"] == "OLS" and pooled["first_stage_f"] is None
    assert any(w.startswith("trades.csv has no instrument column, so elasticities are OLS") for w in res["warnings"])


def test_a_row_without_its_instrument_is_rejected(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    with open(data / "trades.csv", "a", encoding="utf-8") as fh:
        fh.write("SYN-GSEC-718-2034,98.1,1000,\nSYN-GSEC-718-2034,98.1,1000,abc\n")
    rej = {r["stage"]: r["reason"] for r in run_pipeline(data, tmp_path / "out")["rejections"]}
    assert rej["trades row 819"].startswith("instrument is missing")
    assert rej["trades row 820"] == "instrument 'abc' is not a number"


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
