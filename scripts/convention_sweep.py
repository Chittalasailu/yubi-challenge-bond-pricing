"""Check every combination of conventions, not just random draws.

    python scripts/convention_sweep.py          # the full grid: 36,864 cases, about 9 minutes
    python scripts/convention_sweep.py --every 25

Random property tests sample conventions; a rare combination can slip
through. (A stress run once found a 30E/360-ISDA bond maturing on a February
month-end whose exact last coupon was short.) This sweep builds a bond for
every day count x frequency x stub x end-of-month flag x business-day rule x
awkward issue date x awkward maturity date, with ex-coupon days, a coupon
step or amortisation rotating across the cases, and checks each one:

* exact (rational) cash flows equal the float kernel's to 1e-12;
* every notional-grid date sits at a whole number of periods;
* in the 30/360 family a regular period pays exactly rate / frequency;
* principal repaid equals face, interest is never negative;
* accrued interest lies in [0, coupon], or [-coupon, 0] when ex-coupon, at
  the start, inside and on the last day of every period;
* price -> yield -> price round-trips to 1e-10 at mid-life.

Result: 36,528 bonds checked and no failures. The other 336 term sheets were
refused by the engine's own validation (counted, not checked); 80 of them are
one-day final stubs (28 -> 29 February) whose 3-day record window would reach
back past the previous payment. Against the grid code before the February fix it fails 348 of
1,529 30E/360-ISDA cases. tests/test_convention_sweep.py runs every 97th case.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondengine.calendars import BDC  # noqa: E402
from bondengine.daycount import DayCount  # noqa: E402
from bondengine.instrument import Bond, TermSheet  # noqa: E402
from bondengine.pricing import price_from_yield, yield_from_price  # noqa: E402
from bondengine.schedule import StubType  # noqa: E402

FREQS = (1, 2, 4, 12)
BDCS = (BDC.UNADJUSTED, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING)
ISSUES = (date(2024, 2, 29), date(2024, 8, 31), date(2025, 1, 30), date(2025, 2, 28),
          date(2024, 11, 30), date(2025, 3, 17))
MATURITIES = (date(2031, 2, 28), date(2032, 2, 29), date(2031, 8, 31), date(2031, 4, 30),
              date(2031, 3, 31), date(2031, 1, 30), date(2031, 7, 15), date(2033, 12, 31))
FEATURES = ("plain", "ex_coupon", "step", "amortisation")


def cases():
    """Every (index, term-sheet dict) in the grid, in a fixed order."""
    grid = itertools.product(DayCount, FREQS, StubType, (True, False), BDCS, ISSUES, MATURITIES)
    for idx, (dc, f, stub, eom, bdc, issue, mat) in enumerate(grid):
        yield idx, {
            "bond_id": f"SWEEP-{idx}", "issue_date": str(issue), "maturity_date": str(mat),
            "coupon_rate": "0.0725", "frequency": f, "day_count": dc.value, "stub": stub.value,
            "eom": eom, "bdc": bdc.value, "maturity_bdc": bdc.value, "calendar": "WEEKENDS",
        }, FEATURES[idx % len(FEATURES)]


def build(raw: dict, feature: str) -> Bond | None:
    """The bond, or None when the engine refuses the term sheet (that is input validation, not a bug)."""
    try:
        bond = Bond(TermSheet.from_dict(raw))
    except ValueError:
        return None
    if feature == "plain":
        return bond
    ends = [p.accrual_end for p in bond.periods[:-1]]
    extra: dict = {}
    if feature == "ex_coupon":
        extra["ex_coupon_days"] = 3
    elif feature == "step" and len(bond.periods) >= 3:
        p = bond.periods[len(bond.periods) // 2]
        mid = p.accrual_start + (p.accrual_end - p.accrual_start) // 2
        extra["coupon_steps"] = [[str(mid), "0.0800"]]           # a mid-period step
    elif feature == "amortisation" and len(ends) >= 3:
        extra["amortization"] = [[str(ends[len(ends) // 3]), "20"], [str(ends[2 * len(ends) // 3]), "30"]]
    if not extra:
        return bond
    try:
        return Bond(TermSheet.from_dict({**raw, **extra}))
    except ValueError:
        return None


def check(bond: Bond) -> list[str]:
    """Every invariant the bond breaks, as messages (empty when it keeps them all)."""
    bad: list[str] = []
    cfs = bond.cashflows
    face = Fraction(bond.ts.face_value)
    if sum(cf.principal for cf in cfs) != face:
        bad.append("principal repaid is not face")
    for i, cf in enumerate(cfs):
        if cf.interest < 0 or cf.notional <= 0:
            bad.append(f"period {i}: negative interest or notional")
        exact, fast = float(cf.amount), bond._amount_f[i]
        if abs(exact - fast) > 1e-12 * max(1.0, abs(exact)):
            bad.append(f"period {i} ({cf.accrual_start}..{cf.accrual_end}): exact {exact!r} != float {fast!r}")
        if bond._fixed_coupon[i] and not bond._split[i]:
            regular = cf.notional * bond._rates[bond._rate_idx[i]] * bond.coupon_grid.months / 12
            if cf.interest != regular:
                bad.append(f"period {i}: 30/360 regular coupon {cf.interest} != rate / frequency {regular}")
    grid = bond.coupon_grid
    if grid is not None:
        k0, k1 = grid.locate(cfs[-1].accrual_end), grid.locate(cfs[0].accrual_start)
        for k in range(k0 - 1, k1 + 2):
            if grid.pos(grid.date_at(k)) != -k:
                bad.append(f"grid date {grid.date_at(k)} sits at {grid.pos(grid.date_at(k))}, not {-k}")
    for i, cf in enumerate(cfs):
        full = cf.interest
        for d in {cf.accrual_start, cf.accrual_start + (cf.accrual_end - cf.accrual_start) // 2,
                  cf.accrual_end - timedelta(days=1)}:
            if not cf.accrual_start <= d < cf.accrual_end or bond._period_index(d) != i:
                continue
            ai, ex = bond.accrued_interest(d)
            if not (-full <= ai <= 0 if ex else 0 <= ai <= full):
                bad.append(f"accrued {float(ai):.6g} on {d} outside its bounds (coupon {float(full):.6g}, ex {ex})")
    settle = cfs[len(cfs) // 2].accrual_start + timedelta(days=11)
    try:
        r = price_from_yield(bond, settle, 0.07)
        back = yield_from_price(bond, settle, r.clean)
        if abs(back.yield_ - 0.07) > 1e-10:
            bad.append(f"price/yield round trip on {settle}: 0.07 -> {back.yield_!r}")
    except ValueError:
        pass                                    # inside an ex-coupon window with nothing left: refused
    return bad


def run(every: int = 1) -> tuple[int, int, list[tuple[str, str, list[str]]]]:
    built = refused = 0
    failures = []
    for idx, raw, feature in cases():
        if idx % every:
            continue
        bond = build(raw, feature)
        if bond is None:
            refused += 1
            continue
        built += 1
        bad = check(bond)
        if bad:
            failures.append((raw["bond_id"], f"{raw['day_count']} f={raw['frequency']} {raw['stub']} "
                             f"eom={raw['eom']} {raw['bdc']} {raw['issue_date']}->{raw['maturity_date']} "
                             f"{feature}", bad))
    return built, refused, failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=int, default=1, help="check every Nth case (default: all)")
    args = ap.parse_args()
    built, refused, failures = run(args.every)
    for bid, what, bad in failures[:30]:
        print(f"{bid}  {what}")
        for b in bad[:3]:
            print(f"    {b}")
    print(f"{built} bonds checked, {refused} term sheets refused, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
