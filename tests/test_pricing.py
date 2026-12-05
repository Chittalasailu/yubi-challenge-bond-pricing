"""Known-value and edge-case tests for the scalar pricing kernel."""
import math
from datetime import date
from fractions import Fraction

import pytest

from bondengine.pricing import (PricingError, price_from_yield, price_to_worst, solve_yield,
                                yield_from_price, yield_to_worst)
from tests.conftest import make_bond


def annuity_price(c, y, n, f=2, face=100.0):
    r = y / f
    if abs(r) < 1e-3:   # closed form cancels badly near zero; sum the terms instead
        return math.fsum(c / f * face * (1 + r) ** -k for k in range(1, n + 1)) + face * (1 + r) ** -n
    return c / f * face * (1 - (1 + r) ** -n) / r + face * (1 + r) ** -n


def test_par_on_coupon_date():
    b = make_bond()
    r = price_from_yield(b, date(2024, 1, 15), 0.06)
    assert r.accrued == 0
    assert r.clean == pytest.approx(100.0, abs=1e-11)


@pytest.mark.parametrize("y", [0.0001, 0.03, 0.07, 0.15, 0.4])
def test_closed_form_annuity(y):
    b = make_bond()
    r = price_from_yield(b, date(2020, 1, 15), y)
    assert r.dirty == pytest.approx(annuity_price(0.06, y, 20), rel=1e-13)


def test_between_coupons_street_convention_by_hand():
    b = make_bond()
    s, y = date(2024, 3, 1), 0.07
    prev, nxt = date(2024, 1, 15), date(2024, 7, 15)
    w = (nxt - s).days / (nxt - prev).days               # fraction of period remaining
    remaining = 12                                       # coupons from 2024-07-15 to 2030-01-15
    expect = sum(3.0 / 1.035 ** (w + k) for k in range(remaining)) + 100 / 1.035 ** (w + remaining - 1)
    r = price_from_yield(b, s, y)
    assert r.dirty == pytest.approx(expect, rel=1e-13)
    assert r.accrued == pytest.approx(3.0 * (s - prev).days / (nxt - prev).days, rel=1e-15)


def test_accrued_is_exact_rational():
    b = make_bond(day_count="30E/360", issue_date="2020-01-15", maturity_date="2030-01-15")
    ai, ex = b.accrued_interest(date(2024, 3, 25))      # 70 days of 30/360
    assert ai == Fraction(7, 6) and not ex
    assert b.profile(date(2024, 3, 25)).accrued_exact == Fraction(7, 6)


def test_zero_coupon_xirr_closed_form():
    b = make_bond(coupon_rate="0", frequency=0, day_count="ACT/365F", yield_convention="XIRR",
                  issue_date="2025-01-10", maturity_date="2028-01-10")
    s, y = date(2026, 12, 2), 0.07
    t = (date(2028, 1, 10) - s).days / 365
    r = price_from_yield(b, s, y)
    assert r.dirty == pytest.approx(100 / 1.07 ** t, rel=1e-14)
    assert r.macaulay_duration == pytest.approx(t, rel=1e-14)
    assert r.modified_duration == pytest.approx(t / 1.07, rel=1e-13)


def test_xirr_by_hand():
    b = make_bond(coupon_rate="0.0785", frequency=1, day_count="ACT/365F", yield_convention="XIRR",
                  issue_date="2024-03-15", maturity_date="2029-03-15", calendar="WEEKENDS")
    s, y = date(2026, 12, 2), 0.08
    pv = 0.0
    for cf in b.cashflows:
        if cf.accrual_end > s:
            pv += float(cf.amount) / (1 + y) ** ((cf.payment_date - s).days / 365)
    assert price_from_yield(b, s, y).dirty == pytest.approx(pv, rel=1e-13)


def test_risk_matches_finite_differences():
    b = make_bond()
    s, y, h = date(2024, 3, 1), 0.07, 1e-5
    r = price_from_yield(b, s, y)
    up, dn = price_from_yield(b, s, y + h).dirty, price_from_yield(b, s, y - h).dirty
    assert r.dv01 == pytest.approx((dn - up) / (2 * h) * 1e-4, rel=1e-7)
    assert r.convexity == pytest.approx((up - 2 * r.dirty + dn) / (h * h) / r.dirty, rel=1e-4)
    assert r.yield_elasticity == pytest.approx(-r.modified_duration * y)
    assert 0 < r.macaulay_duration < (date(2030, 1, 15) - s).days / 365.25 + 0.01


def test_ex_coupon_window():
    b = make_bond(ex_coupon_days=5, calendar="WEEKENDS")
    s = date(2024, 7, 12)                      # 1 business day before 15-Jul payment
    ai, ex = b.accrued_interest(s)
    cum, _ = make_bond(calendar="WEEKENDS").accrued_interest(s)
    assert ex and ai < 0
    assert ai == cum - 3                       # ex accrued = cum accrued - full coupon
    p_ex = b.profile(s)
    assert p_ex.ex_coupon and len(p_ex.times) == 11   # the 15-Jul coupon goes to the seller


def test_amortising_bond():
    b = make_bond(frequency=4, day_count="ACT/365F", issue_date="2025-06-30", maturity_date="2030-06-30",
                  amortization=[["2028-06-30", "25"], ["2029-06-30", "25"]])
    assert sum(cf.principal for cf in b.cashflows) == 100
    late = b.profile(date(2029, 8, 1))
    assert late.outstanding == 50
    # Per-100 normalisation: at a zero yield the dirty price is total cash per 100 outstanding.
    assert sum(late.amounts) == pytest.approx(100 + 100 * 0.06 * sum(
        float(cf.year_fraction) for cf in b.cashflows if cf.accrual_end > date(2029, 8, 1)), rel=1e-12)


def test_step_up_coupons():
    b = make_bond(coupon_rate="0.08", coupon_steps=[["2027-09-01", "0.085"]], issue_date="2023-09-01",
                  maturity_date="2031-09-01")
    rates = {cf.accrual_start: cf.rate for cf in b.cashflows}
    assert rates[date(2027, 3, 1)] == Fraction(8, 100)
    assert rates[date(2027, 9, 1)] == Fraction(85, 1000)


def test_callable_yield_to_worst():
    b = make_bond(coupon_rate="0.0875", frequency=1, day_count="ACT/365F", issue_date="2023-11-20",
                  maturity_date="2033-11-20", call_schedule=[["2028-11-20", "100"]])
    s = date(2026, 12, 2)
    high = yield_to_worst(b, s, 106.0)
    assert high.workout_date == date(2028, 11, 20)
    assert high.yield_ < yield_from_price(b, s, 106.0).yield_
    low = yield_to_worst(b, s, 94.0)
    assert low.workout_date == date(2033, 11, 20)
    assert price_to_worst(b, s, 0.05).dirty <= price_from_yield(b, s, 0.05).dirty
    with pytest.raises(ValueError):
        b.profile(s, call_date=date(2029, 11, 20))


def test_sebi_holiday_maturity_shortens_final_accrual():
    kw = dict(coupon_rate="0.0785", frequency=1, day_count="ACT/ACT-SEBI", calendar="WEEKENDS",
              issue_date="2025-10-15", maturity_date="2028-10-15", maturity_bdc="PRECEDING")
    plain, sebi = make_bond(**kw), make_bond(adjust_final_accrual=True, **kw)
    assert sebi.cashflows[-1].payment_date == date(2028, 10, 13)
    assert sebi.cashflows[-1].interest < plain.cashflows[-1].interest
    assert sebi.cashflows[-1].year_fraction == Fraction(364, 366)


@pytest.mark.parametrize("y", [-0.02, -0.0001, 0.0, 0.25, 1.5, 5.0])
def test_round_trip_extreme_yields(y):
    b = make_bond()
    s = date(2025, 2, 3)
    r = price_from_yield(b, s, y)
    assert yield_from_price(b, s, r.clean).yield_ == pytest.approx(y, abs=1e-11)


def test_solver_handles_any_positive_price():
    b = make_bond()
    prof = b.profile(date(2025, 2, 3))
    for target in (1e-6, 0.5, 50.0, 500.0, 1e4):
        y, _ = solve_yield(prof.times, prof.amounts, prof.frequency, target)
        assert y > -prof.frequency
        assert sum(a * (1 + y / 2) ** -t for t, a in zip(prof.times, prof.amounts)) == pytest.approx(target, rel=1e-9)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_invalid_prices_rejected(bad):
    with pytest.raises(PricingError):
        yield_from_price(make_bond(), date(2025, 2, 3), bad)


def test_invalid_yields_and_dates():
    b = make_bond()
    with pytest.raises(PricingError):
        price_from_yield(b, date(2025, 2, 3), -2.0)       # at -f
    with pytest.raises(PricingError):
        price_from_yield(b, date(2025, 2, 3), math.nan)
    with pytest.raises(ValueError, match="precedes issue"):
        b.profile(date(2019, 12, 31))
    with pytest.raises(ValueError, match="final accrual"):
        b.profile(date(2030, 1, 15))


@pytest.mark.parametrize("bad", [
    {"maturity_date": "2019-01-01"}, {"frequency": 5}, {"coupon_rate": "-0.01"}, {"coupon_rate": "abc"},
    {"day_count": "ACT/999"}, {"face_value": "0"}, {"amortization": [["2025-01-15", "100"]]},
    {"amortization": [["2025-01-16", "10"]]}, {"call_schedule": [["2025-01-16", "100"]]},
    {"frequency": 0}, {"coupon_rat": "0.07"},
])
def test_term_sheet_validation(bad):
    with pytest.raises(ValueError):
        make_bond(**bad)
