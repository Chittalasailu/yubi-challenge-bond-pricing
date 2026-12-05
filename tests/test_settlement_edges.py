"""Regression tests: coupons already paid at settlement, yield-quote spreads, API settlement days."""
from datetime import date
from fractions import Fraction

import pytest

from bondengine.calendars import load_market_holidays
from bondengine.instrument import Bond, TermSheet
from bondengine.marketdata import Quote, QuoteCheck, ValidationConfig, validate
from bondengine.pricing import price_from_yield
from bondengine.server import handle_price

# Monthly 12% 30/360 bond. The coupon due Sunday 31-Jan-2027 is paid Friday 29-Jan (PRECEDING).
MONTHLY = dict(bond_id="PRE", issue_date="2025-01-31", maturity_date="2030-01-31", coupon_rate="0.12",
               frequency=12, day_count="30/360", calendar="WEEKENDS", bdc="PRECEDING")
PAID_EARLY = date(2027, 1, 29)


def _bond(**kw) -> Bond:
    return Bond(TermSheet.from_dict({**MONTHLY, **kw}))


def test_schedule_moves_the_payment_before_the_accrual_end():
    b = _bond()
    p = next(p for p in b.periods if p.accrual_end == date(2027, 1, 31))
    assert p.payment_date == PAID_EARLY


def test_coupon_paid_on_settlement_day_goes_to_the_seller():
    b = _bond()
    ai, ex = b.accrued_interest(PAID_EARLY)
    assert ex and ai < 0                         # buyer is owed interest for 29-31 Jan
    # Ex accrued = cum accrued - full coupon. On 30/360, 31-Dec -> 29-Jan is 29 days of a
    # 30-day period, so 29/30 of the 1.00 coupon has accrued.
    assert ai == Fraction(29, 30) - 1
    prof = b.profile(PAID_EARLY)
    assert prof.ex_coupon
    assert all(t > 0 for t in prof.pay_years)    # nothing the buyer receives is already paid


def test_day_before_the_early_payment_still_receives_it():
    b = _bond()
    ai, ex = b.accrued_interest(date(2027, 1, 28))
    assert not ex and ai > 0
    assert b.profile(date(2027, 1, 28)).pay_years[0] > 0


def test_dirty_price_drops_by_the_coupon_when_it_is_paid():
    b = _bond()
    before = price_from_yield(b, date(2027, 1, 28), 0.12)
    after = price_from_yield(b, PAID_EARLY, 0.12)
    # Dirty falls by the 1.00 coupon less one day of accrual (1/30); clean stays continuous.
    assert before.dirty - after.dirty == pytest.approx(1.0 - 1 / 30, abs=0.005)
    assert after.clean == pytest.approx(before.clean, abs=0.005)


def test_final_payment_already_made_leaves_nothing_to_price():
    # Maturity Sunday 28-Feb-2027 is paid Friday 26-Feb under PRECEDING.
    b = _bond(issue_date="2025-02-28", maturity_date="2027-02-28", maturity_bdc="PRECEDING")
    assert b.periods[-1].payment_date == date(2027, 2, 26)
    with pytest.raises(ValueError, match="already paid"):
        b.profile(date(2027, 2, 26))
    assert b.profile(date(2027, 2, 25)).amounts[-1] > 100


# ------------------------------------------------------------- yield-quote spreads
def _yield_quote(bid, ask) -> QuoteCheck:
    q = Quote("B", date(2026, 12, 1), "YIELD", bid, ask, 1e6)
    return validate(QuoteCheck(q, 2), {"B"}, ValidationConfig(as_of=date(2026, 12, 1)))


def test_wide_yield_quote_is_rejected():
    chk = _yield_quote(0.50, 0.05)
    assert not chk.ok and any("yield spread" in r for r in chk.reasons)


def test_normal_yield_quote_is_accepted():
    chk = _yield_quote(0.074932, 0.073932)        # 10 bp, as in the sample book
    assert chk.ok and chk.mid == pytest.approx(0.074432)


def test_yield_spread_limit_is_configurable():
    q = Quote("B", date(2026, 12, 1), "YIELD", 0.08, 0.07, 1e6)  # 100 bp
    tight = validate(QuoteCheck(q, 2), {"B"}, ValidationConfig(as_of=date(2026, 12, 1)))
    loose = validate(QuoteCheck(q, 2), {"B"}, ValidationConfig(as_of=date(2026, 12, 1), max_yield_spread=0.02))
    assert not tight.ok and loose.ok


# ------------------------------------------------------------- API settlement days
TS = dict(bond_id="X", issue_date="2024-03-15", maturity_date="2029-03-15", coupon_rate="0.08",
          frequency=2, day_count="30/360", calendar="IN")


@pytest.mark.parametrize("settle", ["2026-12-05", "2026-12-06"])   # Saturday, Sunday
def test_api_refuses_weekend_settlement(settle):
    with pytest.raises(ValueError, match="not a business day"):
        handle_price({"term_sheet": TS, "settlement_date": settle, "yield": 0.08})


def test_api_refuses_settlement_on_a_listed_holiday(sample_dir):
    body = {"term_sheet": TS, "settlement_date": "2026-11-09", "yield": 0.08}   # holidays_IN.csv
    with pytest.raises(ValueError, match="not a business day"):
        handle_price(body, load_market_holidays(sample_dir))
    assert handle_price(body)["settlement"] == "2026-11-09"   # without the holiday file it is a Monday


def test_api_accepts_business_day_settlement():
    assert handle_price({"term_sheet": TS, "settlement_date": "2026-12-07", "yield": 0.08})["settlement"] == "2026-12-07"


def test_ex_coupon_window_longer_than_a_coupon_period_is_refused():
    # 30 business days before each monthly coupon is before the previous payment, so a buyer
    # could settle after the next coupon's record date: two coupons ex at once.
    with pytest.raises(ValueError, match=r"ex-coupon window must be shorter than a coupon period"):
        _bond(ex_coupon_days=30)
    _bond(ex_coupon_days=15)
