import math
from datetime import date

import numpy as np
import pytest

from bondengine.curve import CurveInstrument, ZeroCurve, curve_dirty_price, z_spread
from bondengine.elasticity import estimate_elasticity, shrink_to_pooled, t_quantile
from bondengine.marketdata import Quote, QuoteCheck, ValidationConfig, validate
from bondengine.pricing import PricingError
from tests.conftest import make_bond

INSTR = [CurveInstrument("ZERO", 0.25, 0.056), CurveInstrument("ZERO", 1, 0.0585),
         CurveInstrument("PAR", 2, 0.060, 2), CurveInstrument("PAR", 5, 0.063, 2),
         CurveInstrument("PAR", 10, 0.065, 2), CurveInstrument("PAR", 30, 0.069, 2),
         CurveInstrument("PAR", 7.25, 0.064, 4)]


# ---------------------------------------------------------------- curve
def test_bootstrap_reprices_every_input_exactly():
    c = ZeroCurve.bootstrap(INSTR)
    for inst in INSTR:
        assert c.reprice(inst) == pytest.approx(1.0, abs=1e-13)


def test_discount_factors_decrease_for_positive_rates():
    c = ZeroCurve.bootstrap(INSTR)
    t = np.linspace(0, 40, 400)
    df = c.df(t)
    assert df[0] == 1.0 and np.all(np.diff(df) < 0)


def test_curve_input_validation():
    with pytest.raises(ValueError):
        ZeroCurve.bootstrap([CurveInstrument("ZERO", 1, 0.05), CurveInstrument("PAR", 1, 0.05)])
    with pytest.raises(ValueError):
        CurveInstrument("SWAP", 1, 0.05)
    with pytest.raises(ValueError):
        CurveInstrument("PAR", -1, 0.05)
    with pytest.raises(ValueError):
        ZeroCurve([1.0, 0.5], [-0.01, -0.02])


@pytest.mark.parametrize("z", [-0.01, 0.0, 0.0125, 0.08])
def test_z_spread_recovers_injected_spread(z):
    c = ZeroCurve.bootstrap(INSTR)
    b = make_bond(calendar="WEEKENDS")
    s = date(2025, 2, 4)
    prof = b.profile(s)
    dirty = curve_dirty_price(c, prof.pay_years, prof.amounts, z)
    assert z_spread(b, c, s, dirty - prof.accrued) == pytest.approx(z, abs=1e-12)


def test_z_spread_rejects_bad_price():
    with pytest.raises(PricingError):
        z_spread(make_bond(), ZeroCurve.bootstrap(INSTR), date(2025, 2, 4), -500.0)


# ---------------------------------------------------------------- market data
CFG = ValidationConfig(as_of=date(2026, 12, 1))


def _check(**kw):
    q = dict(bond_id="T", trade_date=date(2026, 12, 1), quote_type="CLEAN_PRICE", bid=99.0, ask=99.2)
    q.update(kw)
    return validate(QuoteCheck(Quote(**q), 2), {"T"}, CFG)


@pytest.mark.parametrize("kw,needle", [
    ({"bid": 99.5, "ask": 99.0}, "crossed"),
    ({"quote_type": "YIELD", "bid": 0.070, "ask": 0.072}, "crossed"),
    ({"trade_date": date(2026, 11, 1)}, "stale"),
    ({"trade_date": date(2026, 12, 9)}, "after as-of"),
    ({"bond_id": "X"}, "unknown bond_id"),
    ({"bid": None, "ask": None}, "no bid or ask"),
    ({"bid": math.nan}, "bid is not a finite number"),
    ({"bid": -1.0, "ask": None}, "sanity band"),
    ({"bid": 80.0, "ask": 95.0}, "too wide"),
    ({"quote_type": "SPREAD"}, "quote_type"),
    ({"quantity": -5.0}, "quantity"),
])
def test_quote_rejections(kw, needle):
    chk = _check(**kw)
    assert not chk.ok and chk.mid is None
    assert any(needle in r for r in chk.reasons)


def test_rejection_reasons_state_their_limit():
    # A reason that gives only the measured value leaves the reader to look up the rule.
    assert "stale quote (30 days old, max 5 days)" in _check(trade_date=date(2026, 11, 1)).reasons
    assert "bid/ask spread 17.14% too wide (max 5.00%)" in _check(bid=80.0, ask=95.0).reasons


def test_quote_accept_and_one_sided():
    assert _check().mid == pytest.approx(99.1)
    one = _check(ask=None)          # one side is a bid, not a market: refused, as the README says
    assert not one.ok and one.mid is None
    assert one.reasons == ["one-sided quote (bid only): a two-sided market is needed for a mid"]
    assert "ask only" in _check(bid=None).reasons[0]
    yq = _check(quote_type="YIELD", bid=0.072, ask=0.070)
    assert yq.ok and yq.mid == pytest.approx(0.071)


# ---------------------------------------------------------------- elasticity
def _simulate(rng, e, n, groups=1, level_corr=False):
    g = np.repeat(np.arange(groups), n)
    lvl = rng.normal(0, 1, groups)
    lp = rng.normal(0, 0.02, n * groups) + (0.05 * lvl[g] if level_corr else 0)
    lq = 10 + 2 * lvl[g] + e * lp + rng.normal(0, 0.2, n * groups)
    return np.exp(lp) * 100, np.exp(lq), g


def test_recovers_true_elasticity():
    rng = np.random.default_rng(1)
    p, q, _ = _simulate(rng, -7.0, 3000)
    est = estimate_elasticity(p, q)
    assert est.ci_low < -7.0 < est.ci_high
    assert abs(est.elasticity + 7.0) < 4 * est.std_err


def test_fixed_effects_remove_level_confounding():
    rng = np.random.default_rng(2)
    p, q, g = _simulate(rng, -5.0, 200, groups=10, level_corr=True)
    naive = estimate_elasticity(p, q)
    fe = estimate_elasticity(p, q, g)
    assert fe.ci_low < -5.0 < fe.ci_high
    assert abs(naive.elasticity + 5.0) > abs(fe.elasticity + 5.0)


def test_confidence_interval_coverage_is_nominal():
    rng = np.random.default_rng(3)
    hits = 0
    reps = 4000                      # the figure quoted in SUBMISSION §5 (93.9%)
    for _ in range(reps):
        p, q, _ = _simulate(rng, -4.0, 60)
        est = estimate_elasticity(p, q)
        hits += est.ci_low <= -4.0 <= est.ci_high
    # Binomial SE at 4,000 draws is 0.34 pp. HC1 with 60 points under-covers
    # slightly, so the band is asymmetric around the nominal 95%.
    assert 0.93 <= hits / reps <= 0.97


@pytest.mark.parametrize("dof,expected", [(5, 2.570582), (10, 2.228139), (30, 2.042272), (120, 1.979930)])
def test_t_quantile(dof, expected):
    assert t_quantile(0.975, dof) == pytest.approx(expected, abs=2e-3)


def test_elasticity_input_errors():
    with pytest.raises(ValueError):
        estimate_elasticity([100] * 10, list(range(1, 11)))          # no price variation
    with pytest.raises(ValueError):
        estimate_elasticity([100, 101, -1, 99, 98], [1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        estimate_elasticity([100, 101, 102], [1, 2, 3])               # too few observations


def test_partial_pooling():
    rng = np.random.default_rng(4)
    same = {}
    for k in range(8):
        p, q, _ = _simulate(rng, -6.0, 80)
        same[k] = estimate_elasticity(p, q)
    pooled = estimate_elasticity(*_simulate(rng, -6.0, 640)[:2])
    weights = [w for _, w in shrink_to_pooled(same, pooled).values()]
    assert max(weights) < 0.6                       # homogeneous truth -> mostly pooled
    diff = {k: estimate_elasticity(*_simulate(rng, -2.0 - 3 * k, 2000)[:2]) for k in range(6)}
    weights = [w for _, w in shrink_to_pooled(diff, pooled).values()]
    assert min(weights) > 0.9                       # genuinely different bonds keep their own estimate
