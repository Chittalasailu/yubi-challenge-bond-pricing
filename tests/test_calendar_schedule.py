from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import BDC, BusinessCalendar, get_calendar, load_holidays_csv
from bondengine.dates import add_months
from bondengine.daycount import DayCount
from bondengine.schedule import NotionalGrid, StubType, build_schedule

WK = get_calendar("WEEKENDS")
IN = get_calendar("IN")


def test_adjust_conventions_around_month_end():
    sat = date(2026, 1, 31)
    assert WK.adjust(sat, BDC.FOLLOWING) == date(2026, 2, 2)
    assert WK.adjust(sat, BDC.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    assert WK.adjust(sat, BDC.PRECEDING) == date(2026, 1, 30)
    assert WK.adjust(date(2026, 2, 1), BDC.MODIFIED_PRECEDING) == date(2026, 2, 2)
    assert WK.adjust(sat, BDC.UNADJUSTED) == sat


def test_india_fixed_date_holidays_any_year():
    assert not IN.is_business_day(date(2026, 1, 26))       # Republic Day (Monday)
    assert IN.adjust(date(2026, 1, 26), BDC.FOLLOWING) == date(2026, 1, 27)
    assert not IN.is_business_day(date(2041, 8, 15))       # rule works decades ahead
    assert IN.add_business_days(date(2026, 8, 14), 1) == date(2026, 8, 17)


def test_holiday_file_and_union(tmp_path):
    f = tmp_path / "h.csv"
    f.write_text("date,name\n# comment row\n2026-03-04,x\n", encoding="utf-8")
    hol = load_holidays_csv(f)
    assert hol == frozenset({date(2026, 3, 4)})
    cal = WK.union(BusinessCalendar("X", holidays=hol))
    assert not cal.is_business_day(date(2026, 3, 4))
    assert cal.add_business_days(date(2026, 3, 3), 1) == date(2026, 3, 5)
    assert cal.add_business_days(date(2026, 3, 5), -1) == date(2026, 3, 3)


def test_bad_calendars():
    with pytest.raises(ValueError):
        BusinessCalendar("ALLWEEKEND", weekend=frozenset(range(7)))
    with pytest.raises(ValueError):
        get_calendar("MARS")
    assert get_calendar("IN+WEEKENDS").is_business_day(date(2026, 12, 1))


def test_add_months_eom_and_no_drift():
    assert add_months(date(2026, 6, 30), 6, eom=True) == date(2026, 12, 31)
    assert add_months(date(2026, 6, 30), 6, eom=False) == date(2026, 12, 30)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    # schedule dates come from the anchor, so 31st survives a short month
    s = build_schedule(date(2029, 1, 31), date(2031, 1, 31), 12, eom=False, calendar=WK)
    assert date(2030, 3, 31) in {p.accrual_end for p in s}


def test_regular_schedule():
    s = build_schedule(date(2020, 1, 15), date(2030, 1, 15), 2, calendar=WK)
    assert len(s) == 20 and not any(p.is_stub for p in s)
    assert s[0].accrual_start == date(2020, 1, 15) and s[-1].accrual_end == date(2030, 1, 15)


def test_eom_leap_maturity():
    s = build_schedule(date(2025, 8, 31), date(2036, 2, 29), 2, eom=True, calendar=WK)
    ends = {p.accrual_end for p in s}
    assert {date(2035, 8, 31), date(2035, 2, 28), date(2032, 2, 29), date(2026, 2, 28)} <= ends


def test_front_stubs():
    issue, mat = date(2025, 5, 5), date(2032, 11, 15)
    short = build_schedule(issue, mat, 2, stub=StubType.SHORT_FRONT, calendar=WK)
    long_ = build_schedule(issue, mat, 2, stub=StubType.LONG_FRONT, calendar=WK)
    # 10-day short stub to 15-May, or a long stub that absorbs it up to 15-Nov.
    assert (short[0].accrual_start, short[0].accrual_end, short[0].is_stub) == (issue, date(2025, 5, 15), True)
    assert (long_[0].accrual_end, long_[0].is_stub) == (date(2025, 11, 15), True)
    assert len(long_) == len(short) - 1


def test_back_stubs():
    issue, mat = date(2025, 4, 10), date(2035, 1, 31)
    short = build_schedule(issue, mat, 1, stub=StubType.SHORT_BACK, calendar=WK)
    long_ = build_schedule(issue, mat, 1, stub=StubType.LONG_BACK, calendar=WK)
    assert short[-1].accrual_start == date(2034, 4, 10) and short[-1].is_stub
    assert long_[-1].accrual_start == date(2033, 4, 10)


def test_payment_adjustment_and_final_accrual():
    # 2028-10-15 is a Sunday.
    s = build_schedule(date(2025, 10, 15), date(2028, 10, 15), 1, calendar=WK,
                       bdc=BDC.FOLLOWING, maturity_bdc=BDC.PRECEDING, adjust_final_accrual=True)
    assert s[-1].payment_date == date(2028, 10, 13)
    assert s[-1].accrual_end == date(2028, 10, 13)
    assert s[0].accrual_end == date(2026, 10, 15)      # accrual stays unadjusted


def test_zero_coupon_and_invalid():
    s = build_schedule(date(2025, 1, 10), date(2028, 1, 10), 0, calendar=WK)
    assert len(s) == 1
    with pytest.raises(ValueError):
        build_schedule(date(2025, 1, 10), date(2024, 1, 10), 2, calendar=WK)
    with pytest.raises(ValueError):
        build_schedule(date(2025, 1, 10), date(2028, 1, 10), 5, calendar=WK)


issue_dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 1, 1))


@given(issue_dates, st.integers(15, 365 * 40), st.sampled_from([1, 2, 3, 4, 6, 12]),
       st.sampled_from(list(StubType)), st.booleans(),
       st.sampled_from([BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING, BDC.MODIFIED_PRECEDING]))
def test_schedule_invariants(issue, days, freq, stub, eom, bdc):
    mat = issue + timedelta(days=days)
    try:
        s = build_schedule(issue, mat, freq, stub=stub, eom=eom, calendar=IN, bdc=bdc, maturity_bdc=bdc)
    except ValueError as exc:
        assert "collide" in str(exc)   # only legitimate failure: tiny stubs adjusted onto each other
        return
    assert s[0].accrual_start == issue and s[-1].accrual_end == mat
    for a, b in zip(s, s[1:]):
        assert a.accrual_end == b.accrual_start            # contiguous
        assert a.payment_date < b.payment_date             # strictly increasing payments
    for p in s:
        assert p.accrual_start < p.accrual_end
        assert IN.is_business_day(p.payment_date)
        assert abs((p.payment_date - p.accrual_end).days) <= 10
    assert sum(p.is_stub for p in s) <= 1


@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 1, 1)), st.sampled_from([1, 3, 6, 12]),
       st.booleans(), st.sampled_from([DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360]),
       st.lists(st.integers(-4000, 4000), min_size=2, max_size=8))
def test_grid_position_monotone_and_integral(anchor, months, eom, dc, offsets):
    g = NotionalGrid(anchor, months, eom, dc)
    xs = sorted(anchor + timedelta(days=o) for o in offsets)
    exact = g.positions(xs)
    assert exact == [g.pos(x) for x in xs]
    assert all(a <= b for a, b in zip(exact, exact[1:]))
    assert [float(p) for p in exact] == pytest.approx(g.positions(xs, exact=False), abs=1e-12)
    for k in (-3, 0, 2):
        assert g.pos(g.date_at(k)) == -k
