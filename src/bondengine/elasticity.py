"""Price elasticity of demand, estimated from trade or RFQ prints.

Model (constant elasticity, one demand level per bond):

    ln Q_ij = a_i + e * ln P_ij + u_ij

Estimated with the within (fixed-effects) estimator: ln P and ln Q are
demeaned per bond, then e comes from OLS on the demeaned data. Standard
errors are heteroskedasticity-robust (HC1). The interval uses Student-t
quantiles with n - (groups + 1) degrees of freedom.

OLS assumes prices are not moved by demand. In a market they are: a buyer
who wants size pays up, so price and quantity are set together and OLS is
biased towards zero or even positive (simultaneity). Given an instrument z,
something that moves the price but not demand itself (such as the day's
change in the benchmark yield, which reprices every bond through its
duration), the estimate is two-stage least squares instead:
    e = sum(z~ y~) / sum(z~ x~)        (~ = demeaned within bond)
with HC1 errors for IV. The first-stage F statistic is reported; below 10
the instrument is weak and the estimate unreliable.

A bond price moves very little for a given yield move, so price elasticity is
also reported as a yield elasticity:
    e_y = e * (dlnP/dlny) = e * (-D_mod * y).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np


def t_quantile(p: float, dof: int) -> float:
    """Student-t quantile via the Cornish-Fisher expansion about the normal.

    Absolute error is below 1e-3 for dof >= 5 at the 97.5% level, which is
    enough for reporting an interval.
    """
    if dof < 1:
        raise ValueError("dof must be >= 1")
    z = NormalDist().inv_cdf(p)
    v = float(dof)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    return z + g1 / v + g2 / v ** 2 + g3 / v ** 3 + g4 / v ** 4


@dataclass(frozen=True)
class ElasticityEstimate:
    elasticity: float
    std_err: float
    ci_low: float
    ci_high: float
    r_squared: float
    n_obs: int
    n_groups: int
    confidence: float
    method: str = "OLS"                    # "OLS" or "IV" (two-stage least squares)
    first_stage_f: float | None = None     # IV only: instrument strength (weak below 10)
    ols_elasticity: float | None = None    # IV only: the OLS value, to show the bias removed

    def demand_at(self, price: float, ref_price: float, ref_qty: float) -> float:
        return ref_qty * (price / ref_price) ** self.elasticity

    def price_for_quantity(self, qty: float, ref_price: float, ref_qty: float) -> float:
        """Price at which demand equals ``qty``: P = P0 * (Q/Q0)^(1/e)."""
        if self.elasticity == 0:
            raise ValueError("zero elasticity: demand does not respond to price")
        return ref_price * (qty / ref_qty) ** (1.0 / self.elasticity)

    def as_dict(self) -> dict:
        return asdict(self)


def estimate_elasticity(prices, quantities, groups=None, confidence: float = 0.95,
                        instruments=None) -> ElasticityEstimate:
    """Within-bond OLS, or two-stage least squares when ``instruments`` are given."""
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("prices and quantities must be 1-D arrays of equal length")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("non-finite observations")
    zr = None
    if instruments is not None:
        zr = np.asarray(instruments, dtype=float)
        if zr.shape != p.shape:
            raise ValueError("instruments must match prices in length")
        if not np.all(np.isfinite(zr)):
            raise ValueError("non-finite instrument values")
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("prices and quantities must be strictly positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    g = np.zeros(p.size, dtype=np.int64) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    n_groups = int(g.max()) + 1 if g.size else 0
    n = p.size
    k = n_groups + 1
    if n - k < 3:
        raise ValueError(f"need at least {k + 3} observations, got {n}")

    lp, lq = np.log(p), np.log(q)
    counts = np.bincount(g, minlength=n_groups).astype(float)

    def within(v: np.ndarray) -> np.ndarray:
        return v - (np.bincount(g, weights=v, minlength=n_groups) / counts)[g]

    x, y = within(lp), within(lq)
    sxx = float(np.dot(x, x))
    if sxx <= 1e-18:
        raise ValueError("no within-group price variation; elasticity not identified")
    dof_scale = n / (n - k)
    ols = float(np.dot(x, y)) / sxx
    if zr is None:
        beta = ols
        resid = y - beta * x
        se = math.sqrt(dof_scale * float(np.dot(x * x, resid * resid)) / sxx ** 2)
        extra: dict = {}
    else:
        z = within(zr)
        szz, szx = float(np.dot(z, z)), float(np.dot(z, x))
        if szz <= 1e-30 or abs(szx) <= 1e-30:
            raise ValueError("the instrument does not move prices within a bond; elasticity not identified")
        beta = float(np.dot(z, y)) / szx
        resid = y - beta * x
        se = math.sqrt(dof_scale * float(np.dot(z * z, resid * resid)) / szx ** 2)
        pi = szx / szz                                       # first stage: x~ = pi z~ + v
        v = x - pi * z
        se_pi = math.sqrt(dof_scale * float(np.dot(z * z, v * v)) / szz ** 2)
        extra = {"method": "IV", "first_stage_f": (pi / se_pi) ** 2 if se_pi > 0 else math.inf,
                 "ols_elasticity": ols}
    syy = float(np.dot(y, y))
    r2 = 1.0 - float(np.dot(resid, resid)) / syy if syy > 0 else 0.0
    tq = t_quantile(0.5 + confidence / 2, n - k)
    return ElasticityEstimate(beta, se, beta - tq * se, beta + tq * se, r2, n, n_groups, confidence, **extra)


def screen_prices(prices, max_deviation: float, max_mads: float, min_prints: int = 5) -> list[str | None]:
    """A reason for each print whose price is far from the bond's other prints, else None.

    One mistyped print (9.81 for 98.1) sits so far out in log price that it
    decides the within-bond slope, and through the pooled estimate and the
    shrinkage it moves every bond's elasticity. A print is refused when it is
    more than ``max_mads`` robust standard deviations (1.4826 * MAD of log
    price) from the bond's median price. The scale is the bond's own, so a
    30-year bond's normal swings are not mistaken for errors. As a backstop
    for bonds whose prints mostly repeat one price (MAD 0), a print more than
    ``max_deviation`` (relative) from the median is refused too. With fewer
    than ``min_prints`` prints the median cannot tell the bad print from the
    good ones, so nothing is refused.
    """
    p = np.asarray(prices, dtype=float)
    out: list[str | None] = [None] * p.size
    if p.size < min_prints:
        return out
    lp = np.log(p)
    med = float(np.median(lp))
    dev = np.abs(lp - med)
    mad = 1.4826 * float(np.median(dev))
    band = math.log1p(max_deviation)
    ref = math.exp(med)
    factor = 1.0 + max_deviation
    for k in range(p.size):
        if dev[k] > band:
            out[k] = (f"price {p[k]:g} is {p[k] / ref:.3g} times the bond's median trade price {ref:.6g} "
                      f"(refused above {factor:g}x or below 1/{factor:g} of the median); likely a bad print")
        elif mad > 0 and dev[k] > max_mads * mad:
            out[k] = (f"price {p[k]:g} is {dev[k] / mad:.1f} robust standard deviations from the bond's "
                      f"median trade price {ref:.6g} (limit {max_mads:g}); likely a bad print")
    return out


def sign_warning(label: str, est_value: float, ci: tuple[float, float] | None = None) -> str | None:
    """A warning when an estimated price elasticity of demand is positive (demand rising with price)."""
    if not est_value > 0:
        return None
    sig = ""
    if ci is not None:
        sig = (", and its interval excludes 0" if ci[0] > 0 else
               ", though its interval includes 0")
    return (f"{label}: demand elasticity {est_value:+.4g} is positive{sig}. Demand should fall as price rises; "
            f"the prints may follow supply or contain bad data, so check them before using this number")


def yield_elasticity_of_demand(price_elasticity: float, price_yield_elasticity: float) -> float:
    """% change in demand per 1% relative change in yield."""
    return price_elasticity * price_yield_elasticity


def shrink_to_pooled(per_bond: dict[str, ElasticityEstimate],
                     pooled: ElasticityEstimate) -> dict[str, tuple[float, float]]:
    """Empirical-Bayes partial pooling of per-bond elasticities.

    tau^2 (the between-bond variance of the true elasticities) uses the
    DerSimonian-Laird estimator, which weights each bond by its precision and
    so stays robust when standard errors differ a lot between bonds. Each bond
    moves towards the pooled value with weight w_i = tau^2/(tau^2 + se_i^2).
    A short-dated bond barely moves in price, so its noisy estimate is pulled
    almost entirely to the pooled value. Returns {bond: (shrunk_value, w_i)}.
    """
    if not per_bond:
        return {}
    b = np.array([e.elasticity for e in per_bond.values()])
    se2 = np.array([e.std_err ** 2 for e in per_bond.values()])
    tau2 = 0.0
    if b.size > 1 and np.all(se2 > 0):
        w = 1.0 / se2
        b_bar = float(np.sum(w * b) / np.sum(w))
        q = float(np.sum(w * (b - b_bar) ** 2))
        c = float(np.sum(w) - np.sum(w * w) / np.sum(w))
        tau2 = max(0.0, (q - (b.size - 1)) / c) if c > 0 else 0.0
    out = {}
    for (k, e), s2 in zip(per_bond.items(), se2):
        w = tau2 / (tau2 + s2) if tau2 + s2 > 0 else 0.0
        out[k] = (w * e.elasticity + (1 - w) * pooled.elasticity, w)
    return out
