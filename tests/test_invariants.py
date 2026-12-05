"""Property-based invariants over randomly generated term sheets.

Each example draws a fresh bond that uses every supported convention: all day
counts, stubs, calendars, business-day rules, XIRR and street yields,
amortisation, step-ups, calls and ex-coupon windows. It then checks the
invariants the engine guarantees.
"""
from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.batch import BatchPricer
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.synthetic import random_bond

AS_OF = date(2026, 12, 1)
seeds = st.integers(0, 2**32 - 1)
yields = st.floats(-0.02, 0.35, allow_nan=False)


def draw(seed: int):
    rng = np.random.default_rng(seed)
    bond = random_bond(rng, AS_OF, 0)
    span = (bond.periods[-1].accrual_end - bond.ts.issue_date).days
    settle = bond.ts.issue_date + timedelta(days=int(rng.integers(0, max(span, 1))))
    try:
        bond.profile(settle)
    except ValueError:
        settle = bond.ts.issue_date
    return bond, settle


@given(seeds, yields)
def test_price_yield_round_trip_and_identities(seed, y):
    bond, s = draw(seed)
    r = price_from_yield(bond, s, y)
    assert r.dirty == pytest.approx(r.clean + r.accrued, abs=1e-12)
    back = yield_from_price(bond, s, r.clean)
    assert back.yield_ == pytest.approx(y, abs=1e-10)
    assert back.dirty == pytest.approx(r.dirty, rel=1e-12)


@given(seeds, yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex(seed, y, dy):
    bond, s = draw(seed)
    p0 = price_from_yield(bond, s, y - dy).dirty
    p1 = price_from_yield(bond, s, y).dirty
    p2 = price_from_yield(bond, s, y + dy).dirty
    assert p0 > p1 > p2
    assert p0 + p2 >= 2 * p1 * (1 - 1e-14)


@given(seeds, yields)
def test_risk_measures_are_sane(seed, y):
    bond, s = draw(seed)
    r = price_from_yield(bond, s, y)
    prof = bond.profile(s)
    horizon = max(prof.times) / prof.frequency
    assert r.dv01 > 0 and r.modified_duration > 0 and r.convexity > 0
    assert r.macaulay_duration <= horizon + 1e-12          # never longer than the last cash flow
    h = 1e-6
    fd = (price_from_yield(bond, s, y - h).dirty - price_from_yield(bond, s, y + h).dirty) / (2 * h)
    assert r.dv01 == pytest.approx(fd * 1e-4, rel=1e-5)


@given(seeds)
def test_cash_flow_conservation_and_exactness(seed):
    bond, _ = draw(seed)
    cfs = bond.cashflows
    face = Fraction(bond.ts.face_value)
    redeemed = sum(cf.principal for cf in cfs)
    amort = sum((Fraction(p) for _, p in bond.ts.amortization), Fraction(0)) / 100 * face
    assert redeemed == amort + (face - amort) * Fraction(bond.ts.redemption) / 100   # exact equality
    for i, cf in enumerate(cfs):
        assert cf.interest >= 0 and cf.notional > 0
        assert float(cf.amount) == pytest.approx(bond._amount_f[i], rel=1e-12, abs=1e-12)
    assert cfs[0].accrual_start == bond.ts.issue_date


@given(seeds)
def test_accrued_interest_bounds(seed):
    bond, s = draw(seed)
    ai, ex = bond.accrued_interest(s)
    i = bond._period_index(s)
    full = bond.cashflows[i].interest
    if ex:
        assert -full <= ai <= 0
    else:
        assert 0 <= ai <= full
    start = bond.cashflows[i].accrual_start
    assert bond.accrued_interest(start)[0] == 0 or bond._is_ex(i, start)


@given(seeds, yields)
def test_pull_to_par_near_maturity(seed, y):
    """One day before final accrual end only the final flow is left, discounted over days."""
    bond, _ = draw(seed)
    last = bond.cashflows[-1]
    s = last.accrual_end - timedelta(days=1)
    try:
        r = price_from_yield(bond, s, y)
    except ValueError:
        return  # final ex-coupon window: nothing left to price
    prof = bond.profile(s)
    per100 = float(last.amount / last.notional * 100)
    assert len(prof.times) == 1 and prof.amounts[0] == pytest.approx(per100, rel=1e-12)
    years = prof.times[0] / prof.frequency
    # exponent is a few days, not periods (30/360 can count 28-Feb -> 1-Mar as 3 days)
    assert years <= ((max(last.payment_date, last.accrual_end) - s).days + 3) / 360
    assert r.dirty == pytest.approx(per100 * (1 + y / prof.frequency) ** -prof.times[0], rel=1e-13)


@given(st.lists(seeds, min_size=2, max_size=25, unique=True), st.lists(yields, min_size=25, max_size=25))
def test_vector_kernel_matches_scalar(seed_list, ys):
    drawn = [draw(s) for s in seed_list]
    profs = [b.profile(s) for b, s in drawn]
    y = np.array(ys[: len(profs)])
    bp = BatchPricer(profs)
    scalar = [price_from_yield(b, s, yy) for (b, s), yy in zip(drawn, y)]
    np.testing.assert_allclose(bp.dirty(y), [r.dirty for r in scalar], rtol=1e-12)
    risk = bp.risk(y)
    np.testing.assert_allclose(risk["modified_duration"], [r.modified_duration for r in scalar], rtol=1e-10)
    np.testing.assert_allclose(risk["convexity"], [r.convexity for r in scalar], rtol=1e-10)
    solved, ok = bp.solve_yields([r.clean for r in scalar])
    assert ok.all()
    np.testing.assert_allclose(solved, y, atol=1e-10)


def test_30e360_isda_final_coupon_on_a_february_maturity_is_a_full_coupon():
    # Found by the stress profile (seed 7098): the grid put the February maturity at -2/360
    # of a period, so the exact last coupon was 4.2761 while the float kernel paid 4.30.
    from tests.conftest import make_bond
    b = make_bond(issue_date="2046-02-28", maturity_date="2051-02-28", coupon_rate="0.043", frequency=1,
                  day_count="30E/360-ISDA", eom=True)
    assert b.coupon_grid.pos(b.ts.maturity_date) == 0
    assert b.cashflows[-1].interest == Fraction(43, 10)
    assert float(b.cashflows[-1].amount) == b._amount_f[-1]
