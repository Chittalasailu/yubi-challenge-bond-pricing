"""Every 97th case of scripts/convention_sweep.py (the full grid runs as a script)."""
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import convention_sweep as sweep  # noqa: E402


def test_a_slice_of_every_convention_combination_keeps_every_invariant():
    built, refused, failures = sweep.run(every=97)
    assert built > 300
    assert failures == []


def test_the_sweep_catches_the_february_grid_bug_it_was_written_for(monkeypatch):
    import bondengine.schedule as schedule

    def old_grid_pos(grid, x):            # before the fix: no special case for a grid date
        k = grid.locate(x)
        g0, g1 = grid.date_at(k), grid.date_at(k - 1)
        return Fraction(-k) + Fraction(grid._days(g0, x), grid._days(g0, g1))

    monkeypatch.setattr(schedule, "_grid_pos", old_grid_pos)
    raw = {"bond_id": "FEB", "issue_date": "2025-02-28", "maturity_date": "2031-02-28", "coupon_rate": "0.0725",
           "frequency": 2, "day_count": "30E/360-ISDA", "stub": "SHORT_FRONT", "eom": True,
           "bdc": "UNADJUSTED", "maturity_bdc": "UNADJUSTED", "calendar": "WEEKENDS"}
    bad = sweep.check(sweep.build(raw, "plain"))
    assert any("exact" in b and "!= float" in b for b in bad)
    assert any(b.startswith("grid date 2031-02-28 sits at") for b in bad)


@pytest.mark.parametrize("feature", sweep.FEATURES)
def test_each_feature_is_exercised(feature):
    raw = next(r for _, r, f in sweep.cases() if f == feature and r["day_count"] == "30/360"
               and r["frequency"] == 2)
    bond = sweep.build(raw, feature)
    assert bond is not None
    ts = bond.ts
    assert {"plain": True, "ex_coupon": ts.ex_coupon_days == 3, "step": bool(ts.coupon_steps),
            "amortisation": bool(ts.amortization)}[feature]
