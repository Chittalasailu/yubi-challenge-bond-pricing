"""End-to-end pipeline: term sheets + quotes + curve + trades -> priced book.

The pipeline is deterministic. The same inputs give byte-identical output
files: no wall-clock timestamps, stable row order, and shortest round-trip
float formatting.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from .calendars import extend_calendar, load_holidays_csv
from .curve import ZeroCurve, load_curve_csv, z_spread
from .dates import parse_date
from .elasticity import (ElasticityEstimate, estimate_elasticity, shrink_to_pooled,
                         yield_elasticity_of_demand)
from .instrument import Bond, TermSheet
from .marketdata import QuoteCheck, ValidationConfig, load_quotes_csv, validate
from .pricing import PriceResult, price_from_yield, price_to_worst, yield_from_price, yield_to_worst

PAISA = Decimal("0.01")
MIN_TRADES_PER_BOND = 20


@dataclass
class Universe:
    bonds: dict[str, Bond]
    errors: list[dict]


def load_term_sheets(path: str | Path) -> Universe:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("term_sheets.json must hold a JSON list")
    bonds: dict[str, Bond] = {}
    errors: list[dict] = []
    for i, item in enumerate(raw):
        bid = item.get("bond_id", f"#{i}") if isinstance(item, dict) else f"#{i}"
        try:
            if not isinstance(item, dict):
                raise ValueError("term sheet must be an object")
            if bid in bonds:
                raise ValueError("duplicate bond_id")
            bonds[bid] = Bond(TermSheet.from_dict(item))
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"bond_id": bid, "stage": "term_sheet", "reason": str(exc)})
    return Universe(bonds, errors)


def settlement_amount(dirty_per_100: float, quantity: float) -> Decimal:
    """Cash consideration rounded to the paisa, half-even."""
    return (Decimal(repr(dirty_per_100)) * Decimal(repr(quantity)) / 100).quantize(PAISA, ROUND_HALF_EVEN)


def _f(x: float | None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return repr(round(x, 12))


def estimate_demand(trades_path: Path, bonds: dict[str, Bond]) -> tuple[ElasticityEstimate | None,
                                                                         dict[str, ElasticityEstimate]]:
    by_bond: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with open(trades_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                p, q = float(row["price"]), float(row["quantity"])
            except (KeyError, ValueError):
                continue
            if row.get("bond_id") in bonds and p > 0 and q > 0 and math.isfinite(p) and math.isfinite(q):
                by_bond[row["bond_id"]].append((p, q))
    per_bond: dict[str, ElasticityEstimate] = {}
    for bid, obs in sorted(by_bond.items()):
        if len(obs) >= MIN_TRADES_PER_BOND:
            try:
                per_bond[bid] = estimate_elasticity([o[0] for o in obs], [o[1] for o in obs])
            except ValueError:
                pass
    pooled = None
    rows = [(bid, p, q) for bid, obs in sorted(by_bond.items()) for p, q in obs]
    if rows:
        try:
            pooled = estimate_elasticity([r[1] for r in rows], [r[2] for r in rows], [r[0] for r in rows])
        except ValueError:
            pooled = None
    return pooled, per_bond


def _side_yield(bond: Bond, settle: date, qt: str, value: float | None) -> float | None:
    if value is None:
        return None
    if qt == "YIELD":
        return value
    return yield_from_price(bond, settle, value).yield_


def price_quote(bond: Bond, chk: QuoteCheck, curve: ZeroCurve | None) -> dict:
    q = chk.quote
    settle = bond.settlement_date(q.trade_date)
    if q.quote_type == "CLEAN_PRICE":
        ytm: PriceResult = yield_from_price(bond, settle, chk.mid)
        worst = yield_to_worst(bond, settle, chk.mid) if bond.ts.call_schedule else ytm
    else:
        ytm = price_from_yield(bond, settle, chk.mid)
        worst = price_to_worst(bond, settle, chk.mid) if bond.ts.call_schedule else ytm
    zs = z_spread(bond, curve, settle, worst.clean) if curve is not None else None
    return {
        "bond_id": bond.bond_id, "status": "OK", "trade_date": str(q.trade_date),
        "settlement": str(settle), "quote_type": q.quote_type,
        "clean_mid": worst.clean, "accrued": worst.accrued, "dirty_mid": worst.dirty,
        "ytm": ytm.yield_, "ytw": worst.yield_, "workout_date": str(worst.workout_date),
        "bid_yield": _side_yield(bond, settle, q.quote_type, q.bid),
        "ask_yield": _side_yield(bond, settle, q.quote_type, q.ask),
        "macaulay_duration": worst.macaulay_duration, "modified_duration": worst.modified_duration,
        "convexity": worst.convexity, "dv01": worst.dv01,
        "price_yield_elasticity": worst.yield_elasticity, "z_spread": zs,
        "ex_coupon": worst.ex_coupon, "convention": worst.convention,
        "quantity": q.quantity, "settlement_amount": str(settlement_amount(worst.dirty, q.quantity)),
    }


COLUMNS = ["bond_id", "status", "trade_date", "settlement", "quote_type", "clean_mid", "accrued",
           "dirty_mid", "ytm", "ytw", "workout_date", "bid_yield", "ask_yield", "macaulay_duration",
           "modified_duration", "convexity", "dv01", "price_yield_elasticity", "z_spread",
           "demand_elasticity_price", "demand_elasticity_yield", "ex_coupon", "convention",
           "quantity", "settlement_amount"]


def run_pipeline(data_dir: str | Path, out_dir: str | Path) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    as_of = parse_date(cfg_raw["as_of"])
    vcfg = ValidationConfig(as_of=as_of, **{k: v for k, v in cfg_raw.items() if k != "as_of"})

    hol = data_dir / "holidays_IN.csv"
    if hol.exists():
        extend_calendar("IN", load_holidays_csv(hol))
    universe = load_term_sheets(data_dir / "term_sheets.json")
    curve = load_curve_csv(data_dir / "curve.csv") if (data_dir / "curve.csv").exists() else None
    trades = data_dir / "trades.csv"
    pooled, per_bond = estimate_demand(trades, universe.bonds) if trades.exists() else (None, {})
    shrunk = shrink_to_pooled(per_bond, pooled) if pooled is not None else {}

    rejections = list(universe.errors)
    priced: list[dict] = []
    for chk in load_quotes_csv(data_dir / "quotes.csv"):
        validate(chk, set(universe.bonds), vcfg)
        ident = chk.quote.bond_id if chk.quote else ""
        if not chk.ok:
            rejections.append({"bond_id": ident, "stage": f"quote row {chk.row}",
                               "reason": "; ".join(chk.reasons)})
            continue
        try:
            row = price_quote(universe.bonds[ident], chk, curve)
        except ValueError as exc:   # PricingError is a ValueError
            rejections.append({"bond_id": ident, "stage": f"pricing row {chk.row}", "reason": str(exc)})
            continue
        e_price = shrunk[ident][0] if ident in shrunk else (pooled.elasticity if pooled else None)
        if e_price is not None:
            row["demand_elasticity_price"] = e_price
            row["demand_elasticity_yield"] = yield_elasticity_of_demand(e_price, row["price_yield_elasticity"])
        priced.append(row)

    priced.sort(key=lambda r: (r["bond_id"], r["trade_date"]))
    rejections.sort(key=lambda r: (r["bond_id"], r["stage"]))
    with open(out_dir / "pricing.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in priced:
            w.writerow([_f(r.get(c)) if isinstance(r.get(c), float) else
                        ("" if r.get(c) is None else r.get(c)) for c in COLUMNS])
    with open(out_dir / "rejections.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["bond_id", "stage", "reason"], lineterminator="\n")
        w.writeheader()
        w.writerows(rejections)
    elasticity = {
        "pooled_fixed_effects": pooled.as_dict() if pooled else None,
        "per_bond": {k: {**v.as_dict(), "shrunk_elasticity": shrunk[k][0], "shrinkage_weight": shrunk[k][1]}
                     for k, v in per_bond.items()},
    }
    (out_dir / "elasticity.json").write_text(json.dumps(elasticity, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "as_of": str(as_of), "term_sheets_loaded": len(universe.bonds),
        "term_sheets_rejected": len(universe.errors), "quotes_priced": len(priced),
        "quotes_rejected": len(rejections) - len(universe.errors),
        "curve_pillars": 0 if curve is None else int(curve.times.size - 1),
        "pooled_demand_elasticity": None if pooled is None else round(pooled.elasticity, 6),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {"summary": summary, "priced": priced, "rejections": rejections}
