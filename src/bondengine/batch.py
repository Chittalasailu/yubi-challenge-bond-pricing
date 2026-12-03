"""Vectorised pricing for large books.

Cash flows of N bonds are stored *ragged*: one flat array of exponents, one
of amounts, and a row offset per bond. Nothing is padded to the longest bond,
so a book that mixes 1-year bills with 30-year monthly payers does no wasted
work. Per-bond sums use ``np.add.reduceat``. Discount factors are computed as
``exp(-t * log1p(y/f))``, with one log per bond and one exp per cash flow,
which is cheaper than an elementwise ``pow``. The tests check that results
match the scalar kernel in ``pricing.py``.
"""
from __future__ import annotations

from datetime import date

import numpy as np

from .instrument import Bond, DiscountProfile

_TOL = 1e-12          # yield step size treated as converged
_PRICE_RTOL = 2e-13   # |P - target| / target treated as converged (above summation noise)


class BatchPricer:
    def __init__(self, profiles: list[DiscountProfile]):
        if not profiles:
            raise ValueError("empty batch")
        lens = np.array([len(p.times) for p in profiles], dtype=np.int64)
        if np.any(lens == 0):
            raise ValueError("every bond needs at least one cash flow")
        self.n = len(profiles)
        self.offsets = np.concatenate(([0], np.cumsum(lens)[:-1]))
        self.rid = np.repeat(np.arange(self.n), lens)
        self.times = np.fromiter((t for p in profiles for t in p.times), dtype=float, count=int(lens.sum()))
        self.amounts = np.fromiter((a for p in profiles for a in p.amounts), dtype=float, count=int(lens.sum()))
        self.freq = np.array([p.frequency for p in profiles], dtype=float)
        self.accrued = np.array([p.accrued for p in profiles])

    @classmethod
    def from_bonds(cls, bonds: list[Bond], settles: list[date]) -> "BatchPricer":
        return cls([b.profile(s) for b, s in zip(bonds, settles)])

    def _rowsum(self, v: np.ndarray) -> np.ndarray:
        return np.add.reduceat(v, self.offsets)

    # ----------------------------------------------------------------- kernels
    def _pv(self, y: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logb = np.log1p(y / self.freq)
            return self._rowsum(self.amounts * np.exp(-self.times * logb[self.rid]))

    def _pv_d(self, y: np.ndarray):
        f = self.freq
        base = 1.0 + y / f
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v = self.amounts * np.exp(-self.times * np.log1p(y / f)[self.rid])
        tv = self.times * v
        p = self._rowsum(v)
        dp = -self._rowsum(tv) / (f * base)
        d2 = self._rowsum((self.times + 1.0) * tv) / (f * f * base * base)
        return p, dp, d2

    def _check(self, y) -> np.ndarray:
        y = np.broadcast_to(np.asarray(y, dtype=float), (self.n,))
        if not np.all(np.isfinite(y)) or np.any(y <= -self.freq):
            raise ValueError("yields must be finite and above -frequency")
        return y

    def dirty(self, y) -> np.ndarray:
        return self._pv(self._check(y))

    def clean(self, y) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def risk(self, y) -> dict[str, np.ndarray]:
        y = self._check(y)
        p, dp, d2 = self._pv_d(y)
        mod = -dp / p
        return {"dirty": p, "modified_duration": mod, "convexity": d2 / p,
                "dv01": -dp * 1e-4, "yield_elasticity": -mod * y}

    # ------------------------------------------------------------ yield solve
    def solve_yields(self, clean_prices) -> tuple[np.ndarray, np.ndarray]:
        """Return (yields, converged). Rows with an invalid price come back NaN / False."""
        target = np.asarray(clean_prices, dtype=float) + self.accrued
        valid = np.isfinite(target) & (target > 0)
        f = self.freq
        lo, hi = -0.5 * f, np.ones(self.n)
        plo, phi = self._pv(lo), self._pv(hi)
        for _ in range(80):
            need = valid & (plo < target)
            if not need.any():
                break
            lo = np.where(need, (lo - f) / 2.0, lo)      # halfway towards -f
            plo = self._pv(lo)
        for _ in range(80):
            need = valid & (phi > target)
            if not need.any():
                break
            hi = np.where(need, hi * 2.0 + 1.0, hi)
            phi = self._pv(hi)
        valid &= (plo >= target) & (phi <= target)

        total = self._rowsum(self.amounts)
        wavg = self._rowsum(self.times * self.amounts) / total
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(wavg > 0, f * ((total / target) ** (1.0 / wavg) - 1.0), 0.0)
        y = np.where((y > lo) & (y < hi), y, 0.5 * (lo + hi))

        done = ~valid
        out = np.full(self.n, np.nan)
        for _ in range(200):
            if done.all():
                break
            p, dp, _ = self._pv_d(np.where(done, 0.0, y))
            err = p - target
            act = ~done
            lo = np.where(act & (err > 0), y, lo)
            hi = np.where(act & (err <= 0), y, hi)
            hit = act & (np.abs(err) <= _PRICE_RTOL * target)
            with np.errstate(divide="ignore", invalid="ignore"):
                yn = y - np.where(dp != 0, err / dp, 0.0)
            bad = ~((yn > lo) & (yn < hi)) | (yn == y)
            yn = np.where(bad, 0.5 * (lo + hi), yn)
            small = act & ((np.abs(yn - y) <= _TOL * np.maximum(1.0, np.abs(y))) | (hi - lo <= _TOL))
            out = np.where(hit, y, np.where(small, yn, out))
            done |= hit | small
            y = np.where(done, y, yn)
        converged = valid & np.isfinite(out)
        return out, converged
