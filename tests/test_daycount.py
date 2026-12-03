from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import DayCount, year_fraction, year_fraction_float
from bondengine.schedule import NotionalGrid

D = DayCount


# --- ISDA reference cases (ISDA "EMU and market conventions" examples) -------
def test_act_act_regular_period():
    a, b = date(2003, 11, 1), date(2004, 5, 1)
    assert year_fraction(D.ACT_ACT_ISDA, a, b) == Fraction(61, 365) + Fraction(121, 366)
    assert year_fraction(D.ACT_ACT_ICMA, a, b, ref_start=a, ref_end=b, frequency=2) == Fraction(1, 2)
    assert year_fraction(D.ACT_365F, a, b) == Fraction(182, 365)
    assert year_fraction(D.ACT_360, a, b) == Fraction(182, 360)


def test_act_act_short_first_period():
    a, b = date(1999, 2, 1), date(1999, 7, 1)
    assert year_fraction(D.ACT_ACT_ISDA, a, b) == Fraction(150, 365)
    grid = NotionalGrid(date(1999, 7, 1), 12, False, D.ACT_ACT_ICMA)
    assert grid.year_fraction(a, b) == Fraction(150, 365)


def test_act_act_long_first_period():
    a, b = date(2002, 8, 15), date(2003, 7, 15)
    assert year_fraction(D.ACT_ACT_ISDA, a, b) == Fraction(334, 365)
    grid = NotionalGrid(date(2003, 7, 15), 6, False, D.ACT_ACT_ICMA)
    yf = grid.year_fraction(a, b)
    assert yf == Fraction(153, 368) + Fraction(1, 2)
    assert float(yf) == pytest.approx(0.915760869565, abs=1e-12)


# --- 30/360 family: Feb month-end to the 31st separates the variants ----------
@pytest.mark.parametrize("dc,days", [(D.THIRTY_360_US, 183), (D.THIRTY_E_360, 182), (D.THIRTY_E_360_ISDA, 180)])
def test_thirty_360_variants(dc, days):
    assert year_fraction(dc, date(2007, 2, 28), date(2007, 8, 31)) == Fraction(days, 360)


def test_thirty_e_isda_maturity_exception():
    a, mat = date(2006, 8, 31), date(2007, 2, 28)
    assert year_fraction(D.THIRTY_E_360_ISDA, a, mat, maturity=mat) == Fraction(178, 360)
    assert year_fraction(D.THIRTY_E_360_ISDA, a, mat) == Fraction(180, 360)


def test_thirty_360_us_d1_rule():
    assert year_fraction(D.THIRTY_360_US, date(2020, 1, 31), date(2020, 3, 31)) == Fraction(60, 360)
    assert year_fraction(D.THIRTY_360_US, date(2020, 1, 29), date(2020, 3, 31)) == Fraction(62, 360)


def test_sebi_leap_denominator():
    # One-year window ending 2028-03-15 contains 29-Feb-2028.
    assert year_fraction(D.ACT_ACT_SEBI, date(2027, 3, 15), date(2028, 3, 15)) == Fraction(366, 366)
    assert year_fraction(D.ACT_ACT_SEBI, date(2026, 3, 15), date(2027, 3, 15)) == Fraction(365, 365)
    # Semi-annual period ending 2028-09-15: window (2027-09-15, 2028-09-15] contains 29-Feb.
    assert year_fraction(D.ACT_ACT_SEBI, date(2028, 3, 15), date(2028, 9, 15)) == Fraction(184, 366)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(D.ACT_ACT_ICMA, date(2020, 1, 1), date(2020, 2, 1))
    with pytest.raises(ValueError):
        year_fraction(D.ACT_ACT_ICMA, date(2020, 1, 1), date(2020, 8, 1),
                      ref_start=date(2020, 1, 1), ref_end=date(2020, 7, 1), frequency=2)


def test_parse_aliases_and_unknown():
    assert DayCount.parse("act/365") is D.ACT_365F
    assert DayCount.parse("Actual/360") is D.ACT_360
    assert DayCount.parse("ACT/ACT") is D.ACT_ACT_ICMA
    assert DayCount.parse("bond basis") is D.THIRTY_360_US
    with pytest.raises(ValueError):
        DayCount.parse("ACT/999")


dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2080, 12, 31))
additive = st.sampled_from([D.ACT_360, D.ACT_365F, D.ACT_ACT_ISDA])
non_icma = st.sampled_from([d for d in DayCount if d is not D.ACT_ACT_ICMA])


@given(additive, dates, dates, dates)
def test_actual_conventions_are_additive(dc, a, b, c):
    a, b, c = sorted((a, b, c))
    assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)


@given(non_icma, dates, dates)
def test_antisymmetry_and_float_parity(dc, a, b):
    assert year_fraction(dc, a, b) == -year_fraction(dc, b, a)
    exact = year_fraction(dc, a, b)
    assert abs(year_fraction_float(dc, a, b) - float(exact)) <= 1e-15 * max(1.0, abs(float(exact)))


@given(non_icma, dates, st.integers(1, 20000))
def test_year_fraction_positive_and_bounded(dc, a, n):
    b = a + timedelta(days=n)
    yf = year_fraction(dc, a, b)
    assert 0 <= yf <= Fraction(n + 3, 360)
