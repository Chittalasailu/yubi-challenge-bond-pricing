from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondengine.instrument import Bond, TermSheet  # noqa: E402

settings.register_profile("ci", max_examples=60, deadline=None, derandomize=True,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("stress", max_examples=3000, deadline=None, derandomize=False,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


def make_bond(**kw) -> Bond:
    base = dict(bond_id="T", issue_date="2020-01-15", maturity_date="2030-01-15",
                coupon_rate="0.06", frequency=2, day_count="ACT/ACT-ICMA", calendar="NONE")
    base.update(kw)
    return Bond(TermSheet.from_dict(base))


@pytest.fixture
def bond_factory():
    return make_bond


@pytest.fixture
def sample_dir() -> Path:
    return ROOT / "data" / "sample"
