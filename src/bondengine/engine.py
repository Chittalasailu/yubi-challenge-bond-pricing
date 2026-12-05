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
from dataclasses import dataclass, fields
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path

from .calendars import HolidayMap, get_calendar, load_market_holidays
from .curve import ZeroCurve, load_curve_csv, z_spread
from .dates import parse_date
from .elasticity import (ElasticityEstimate, estimate_elasticity, screen_prices, shrink_to_pooled,
                         sign_warning, yield_elasticity_of_demand)
from .fileio import read_csv, read_json
from .instrument import Bond, TermSheet
from .marketdata import (Benchmark, QuoteCheck, ValidationConfig, exact_mid, load_benchmark_csv,
                         load_quotes_csv, validate)
from .pricing import PriceResult, price_from_yield, price_to_worst, yield_from_price, yield_to_worst

PAISA = Decimal("0.01")
MIN_TRADES_PER_BOND = 20
# Errors that bad input can raise. ArithmeticError covers OverflowError from
# date arithmetic near year 9999 and float overflow in extreme inputs.
INPUT_ERRORS = (ValueError, TypeError, KeyError, ArithmeticError)


@dataclass
class Universe:
    bonds: dict[str, Bond]
    errors: list[dict]
    notes: list[str]


def load_term_sheets(path: str | Path, holidays: HolidayMap | None = None) -> Universe:
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError("term_sheets.json must hold a JSON list")
    bonds: dict[str, Bond] = {}
    errors: list[dict] = []
    ignored: dict[str, int] = defaultdict(int)     # unused field -> how many term sheets have it
    for i, item in enumerate(raw):
        # Same key quotes and trades use: surrounding spaces removed.
        bid = str(item.get("bond_id", f"#{i}")).strip() if isinstance(item, dict) else f"#{i}"
        try:
            if not isinstance(item, dict):
                raise ValueError("term sheet must be an object")
            if bid in bonds:
                raise ValueError("duplicate bond_id")
            extra: list[str] = []
            ts = TermSheet.from_dict(item, extra)
            bonds[ts.bond_id] = Bond(ts, get_calendar(ts.calendar, holidays))
            for k in extra:
                ignored[k] += 1
        except INPUT_ERRORS as exc:
            errors.append({"bond_id": bid, "stage": "term_sheet", "reason": _reason(exc)})
    notes = [f"{Path(path).name}: field {k!r} not used (in {c} term sheet{'s' if c > 1 else ''})"
             for k, c in sorted(ignored.items())]
    return Universe(bonds, errors, notes)


def _reason(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"


def _exact(x: float | int | Decimal | Fraction) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(Decimal(repr(x)))   # the decimal the user wrote, not its binary expansion
    return Fraction(x)


def settlement_amount(dirty_per_100: float | Decimal | Fraction, quantity: float | Decimal | Fraction,
                      outstanding_factor: Fraction = Fraction(1)) -> Decimal:
    """Cash consideration, computed exactly and rounded once to the paisa (half-even).

    ``dirty_per_100`` is per 100 of outstanding notional and ``quantity`` is
    original face, so an amortised bond pays on quantity * outstanding_factor.
    """
    paise = _exact(dirty_per_100) * _exact(quantity) * outstanding_factor   # rupees * 100
    return (Decimal(round(paise)) / 100).quantize(PAISA, ROUND_HALF_EVEN)   # round(Fraction) is half-even


def _f(x: float | None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    # float() first: NumPy 2 scalars repr as "np.float64(...)", which no CSV reader parses as a number.
    return repr(round(float(x), 12))


def _rejection_key(r: dict) -> tuple[str, str, int]:
    """Sort by bond, then stage, then row number as a number ("quote row 9" before "quote row 10")."""
    stage = r["stage"]
    head, _, tail = stage.rpartition(" ")
    if head and tail.isdigit():
        return r["bond_id"], head, int(tail)
    return r["bond_id"], stage, 0


def _trade_row_problem(row: dict, bonds: dict[str, Bond]) -> tuple[str | None, float, float]:
    """Return (reason, price, quantity); reason is None for a usable trade print."""
    bid = (row.get("bond_id") or "").strip()
    try:
        p, q = float(row["price"]), float(row["quantity"])
    except (KeyError, TypeError, ValueError):
        return f"unparseable trade: price={row.get('price')!r} quantity={row.get('quantity')!r}", 0.0, 0.0
    if not (math.isfinite(p) and math.isfinite(q)):
        return "non-finite price/quantity", p, q
    if p <= 0 or q <= 0:
        return f"price and quantity must be positive (price={p}, quantity={q})", p, q
    if bid not in bonds:
        return f"unknown or rejected bond_id {bid!r}", p, q
    return None, p, q


WEAK_INSTRUMENT_F = 10.0   # first-stage F below this: the usual rule of thumb for a weak instrument


@dataclass
class DemandFit:
    """What the trade prints say about demand, and how far to trust it.

    ``per_bond`` holds only the estimates kept as a bond's own: a bond with too
    few prints, an unidentified fit or a weak instrument uses the pooled value.
    ``shrunk`` maps each kept bond to (value used for pricing, weight on its own
    estimate). ``warnings`` need action; ``notes`` explain a number without
    needing any.
    """
    pooled: ElasticityEstimate | None
    per_bond: dict[str, ElasticityEstimate]
    shrunk: dict[str, tuple[float, float]]
    rejections: list[dict]
    warnings: list[str]
    notes: list[str]
    instrument: str          # "instrument column", "benchmark.csv" or "none (OLS)"


NO_DEMAND = DemandFit(None, {}, {}, [], [], [], "none (OLS)")


def estimate_demand(trades_path: Path, bonds: dict[str, Bond], cfg: ValidationConfig,
                    benchmark: Benchmark | None = None) -> DemandFit:
    """Fit demand elasticity from trade prints.

    Each unusable row, including a price far from the bond's other prints,
    comes back as a rejection with a reason. The fit is IV (two-stage least
    squares) when there is an instrument: an ``instrument`` column in
    trades.csv, or else the benchmark yield on each print's ``trade_date``.
    Without one it is OLS, with a warning.

    A per-bond IV fit whose first-stage F is below ``WEAK_INSTRUMENT_F`` is not
    kept: a weak instrument biases IV towards OLS and makes its interval
    unreliable, so that bond uses the pooled value. A positive elasticity is a
    warning when it is significant or when it is the value pricing would use;
    a positive but insignificant own estimate that shrinkage pulls below zero
    is a note.
    """
    rows = read_csv(trades_path, ("bond_id", "price", "quantity"), other_columns=True)
    cols = rows[0].values if rows else {}
    has_dates = "trade_date" in cols
    source = ("instrument column" if "instrument" in cols else
              "benchmark.csv" if benchmark is not None and has_dates else "none (OLS)")
    by_bond: dict[str, list[tuple[float, float, int, float]]] = defaultdict(list)
    rejections: list[dict] = []
    warnings: list[str] = []
    notes: list[str] = []
    for r in rows:
        bid = r.values["bond_id"].strip()
        reason, p, q = (r.problem, 0.0, 0.0) if r.problem else _trade_row_problem(r.values, bonds)
        if reason is None and not cfg.min_price <= p <= cfg.max_price:
            reason = f"price {p:g} outside sanity band [{cfg.min_price}, {cfg.max_price}]"
        traded = None
        if reason is None and has_dates:
            reason, traded = _print_date(r.values["trade_date"], cfg)
        z = 0.0
        if reason is None and source == "instrument column":
            reason, z = _instrument_value(r.values["instrument"])
        elif reason is None and source == "benchmark.csv":
            reason, z = _benchmark_value(benchmark, traded, cfg)
        if reason is not None:
            rejections.append({"bond_id": bid, "stage": f"trades row {r.line}", "reason": reason})
            continue
        by_bond[bid].append((p, q, r.line, z))
    for bid, obs in by_bond.items():
        flags = screen_prices([o[0] for o in obs], cfg.max_trade_price_deviation, cfg.max_trade_price_mads)
        rejections += [{"bond_id": bid, "stage": f"trades row {o[2]}", "reason": why}
                       for o, why in zip(obs, flags) if why]
        by_bond[bid] = [o for o, why in zip(obs, flags) if not why]
    iv = source != "none (OLS)"

    def fit(obs, groups=None) -> ElasticityEstimate:
        return estimate_elasticity([o[0] for o in obs], [o[1] for o in obs], groups,
                                   instruments=[o[3] for o in obs] if iv else None)

    per_bond: dict[str, ElasticityEstimate] = {}
    for bid, obs in sorted(by_bond.items()):
        if len(obs) < MIN_TRADES_PER_BOND:
            warnings.append(f"{bid}: {len(obs)} usable trade prints, fewer than {MIN_TRADES_PER_BOND}; "
                            f"the pooled elasticity is used")
            continue
        try:
            e = fit(obs)
        except ValueError as exc:
            warnings.append(f"{bid}: no elasticity of its own ({exc}); the pooled elasticity is used")
            continue
        if e.first_stage_f is not None and e.first_stage_f < WEAK_INSTRUMENT_F:
            warnings.append(f"{bid}: weak instrument (first-stage F {e.first_stage_f:.1f}, below "
                            f"{WEAK_INSTRUMENT_F:g}), so its own IV estimate {e.elasticity:+.4g} is not used; "
                            f"the pooled elasticity is used")
            continue
        per_bond[bid] = e
    pooled = None
    flat = [(bid, o) for bid, obs in sorted(by_bond.items()) for o in obs]
    if flat:
        try:
            pooled = fit([o for _, o in flat], [bid for bid, _ in flat])
        except ValueError as exc:
            warnings.append(f"pooled demand elasticity not estimated ({exc}); demand columns are left blank")
    if rows and not iv:
        why = ("benchmark.csv is present but trades.csv has no trade_date column to match it on"
               if benchmark is not None else "trades.csv has no instrument")
        warnings.append(f"{why}, so elasticities are OLS. OLS assumes prices do not respond to demand; "
                        f"where they do (simultaneity) it is biased towards zero. Add a trade_date column "
                        f"and a benchmark.csv (date,yield), or an instrument column, for an IV estimate")
    if benchmark is not None and source == "instrument column":
        notes.append("trades.csv has its own instrument column, so benchmark.csv is not used")
    if pooled is not None and pooled.first_stage_f is not None and pooled.first_stage_f < WEAK_INSTRUMENT_F:
        warnings.append(f"pooled (all bonds): weak instrument (first-stage F {pooled.first_stage_f:.1f}, below "
                        f"{WEAK_INSTRUMENT_F:g}); the IV estimate and its interval are unreliable")
    shrunk = shrink_to_pooled(per_bond, pooled) if pooled is not None else {}
    fits = ([("pooled (all bonds)", pooled)] if pooled is not None else []) + sorted(per_bond.items())
    sign_w, sign_n = sign_messages(fits, shrunk)
    return DemandFit(pooled, per_bond, shrunk, rejections, warnings + sign_w, notes + sign_n, source)


def sign_messages(fits: list[tuple[str, ElasticityEstimate]], shrunk: dict[str, tuple[float, float]]
                  ) -> tuple[list[str], list[str]]:
    """(warnings, notes) about positive elasticities.

    A positive estimate is a warning when its interval excludes 0, or when it is
    the value pricing uses. An own estimate that is positive but not significant,
    and that shrinkage pulls to zero or below, is only a note: the data cannot
    tell it from a negative one, and it is not what pricing uses.
    """
    warnings, notes = [], []
    for label, e in fits:
        used = shrunk[label][0] if label in shrunk else e.elasticity
        if e.elasticity > 0 and e.ci_low <= 0 and used <= 0:
            notes.append(f"{label}: own estimate {e.elasticity:+.4g} is positive but not significant "
                         f"(interval {e.ci_low:+.4g} to {e.ci_high:+.4g}); shrinkage towards the pooled "
                         f"value gives {used:+.4g}, which pricing uses")
            continue
        w = sign_warning(label, e.elasticity, (e.ci_low, e.ci_high))
        if w:
            warnings.append(w)
    return warnings, notes


def _print_date(raw: str, cfg: ValidationConfig) -> tuple[str | None, date | None]:
    try:
        d = parse_date(raw or "", "trade_date")
    except ValueError as exc:
        return str(exc), None
    if d > cfg.as_of:
        return f"trade_date {d} is after as-of {cfg.as_of}", None
    return None, d


def _benchmark_value(bm: Benchmark, traded: date, cfg: ValidationConfig) -> tuple[str | None, float]:
    hit = bm.on(traded)
    if hit is None:
        return f"no benchmark yield on or before {traded} ({bm.name} starts {bm.dates[0]})", 0.0
    seen, y = hit
    if (traded - seen).days > cfg.max_staleness_days:
        return (f"latest benchmark yield before {traded} is from {seen}, {(traded - seen).days} days earlier "
                f"(max_staleness_days {cfg.max_staleness_days})"), 0.0
    return None, y


def _instrument_value(raw: str) -> tuple[str | None, float]:
    text = (raw or "").strip()
    if not text:
        return "instrument is missing (the column is present, so every row needs a value)", 0.0
    try:
        z = float(text)
    except ValueError:
        return f"instrument {text!r} is not a number", 0.0
    if not math.isfinite(z):
        return "instrument is not a finite number", 0.0
    return None, z


def _side_yield(bond: Bond, settle: date, qt: str, value: float | None) -> float | None:
    """Yield of one side of the quote: to worst for callable bonds, to maturity otherwise."""
    if value is None:
        return None
    if qt == "YIELD":
        return value
    solve = yield_to_worst if bond.ts.call_schedule else yield_from_price
    return solve(bond, settle, value).yield_


def price_quote(bond: Bond, chk: QuoteCheck, curve: ZeroCurve | None,
                curve_date: date | None = None) -> dict:
    q = chk.quote
    settle = bond.settlement_date(q.trade_date)
    prof = bond.profile(settle)                      # maturity workout: exact accrued, outstanding
    callable_ = bool(bond.ts.call_schedule)
    if q.quote_type == "CLEAN_PRICE":
        clean_exact = exact_mid(q)                   # the quoted mid, exactly
        ytm: PriceResult = yield_from_price(bond, settle, chk.mid)
        worst = yield_to_worst(bond, settle, chk.mid) if callable_ else ytm
    else:
        # A quoted yield on a callable bond is a yield to worst. The price is the
        # lowest across workouts, and the YTM is the maturity yield at that price.
        worst = price_to_worst(bond, settle, chk.mid) if callable_ else price_from_yield(bond, settle, chk.mid)
        ytm = worst if worst.workout_date == prof.workout_date else yield_from_price(bond, settle, worst.clean)
        clean_exact = _exact(worst.clean)
    dirty_exact = clean_exact + prof.accrued_exact
    clean = float(clean_exact)
    zs = z_spread(bond, curve, settle, clean, curve_date) if curve is not None else None
    outstanding_factor = prof.outstanding / Fraction(bond.ts.face_value)
    return {
        "bond_id": bond.bond_id, "status": "OK", "trade_date": str(q.trade_date),
        "settlement": str(settle), "quote_type": q.quote_type,
        "clean_mid": clean, "accrued": float(prof.accrued_exact), "dirty_mid": float(dirty_exact),
        "ytm": ytm.yield_, "ytw": worst.yield_, "workout_date": str(worst.workout_date),
        "bid_yield": _side_yield(bond, settle, q.quote_type, q.bid),
        "ask_yield": _side_yield(bond, settle, q.quote_type, q.ask),
        "macaulay_duration": worst.macaulay_duration, "modified_duration": worst.modified_duration,
        "convexity": worst.convexity, "dv01": worst.dv01,
        "price_yield_elasticity": worst.yield_elasticity, "z_spread": zs,
        "ex_coupon": worst.ex_coupon, "convention": worst.convention,
        # A whole face amount prints as 25000000, not 25000000.0. Without a quantity there is
        # nothing to settle, so the amount is left blank.
        "quantity": None if q.quantity is None else int(q.quantity) if q.quantity.is_integer() else q.quantity,
        "settlement_amount": None if q.quantity is None else
        str(settlement_amount(dirty_exact, q.quantity, outstanding_factor)),
    }


def _check_implied(row: dict, cfg: ValidationConfig) -> None:
    """Refuse a computed price or yield outside the sanity bands, as the HTTP API does.

    The quoted side is checked in ``validate``. This checks the other side: the
    price implied by a YIELD quote, and the yield (to worst) implied by a
    CLEAN_PRICE quote.
    """
    if row["quote_type"] == "YIELD":
        value, lo, hi, what = row["clean_mid"], cfg.min_price, cfg.max_price, "implied clean price"
    else:
        value, lo, hi, what = row["ytw"], cfg.min_yield, cfg.max_yield, "implied yield"
    if not lo <= value <= hi:
        raise ValueError(f"{what} {value!r} outside sanity band [{lo}, {hi}]")


def _load_curve(path: Path, notes: list[str] | None = None) -> tuple[ZeroCurve | None, list[dict]]:
    """The discount curve, or None with a rejection row if curve.csv cannot be used.

    A bad curve costs only the Z-spread column. Prices, yields and risk do not
    depend on it, so the book is still priced.
    """
    if not path.exists():
        return None, []
    try:
        return load_curve_csv(path, notes), []
    except INPUT_ERRORS as exc:
        return None, [{"bond_id": "", "stage": "curve", "reason": f"curve not used, Z-spread left blank: "
                                                                   f"{_reason(exc)}"}]


def load_config(path: Path) -> ValidationConfig:
    """Read config.json. Every problem raises ValueError starting "config.json:"."""
    raw = read_json(path)
    try:
        if not isinstance(raw, dict):
            raise ValueError("must hold a JSON object of settings")
        if "as_of" not in raw:
            raise ValueError("as_of is missing (the valuation date, YYYY-MM-DD)")
        known = {f.name for f in fields(ValidationConfig)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown settings {unknown}; known ones are {sorted(known)}")
        return ValidationConfig(**{**raw, "as_of": parse_date(raw["as_of"], "as_of")})
    except ValueError as exc:
        raise ValueError(f"config.json: {exc}") from None


COLUMNS = ["bond_id", "status", "trade_date", "settlement", "quote_type", "clean_mid", "accrued",
           "dirty_mid", "ytm", "ytw", "workout_date", "bid_yield", "ask_yield", "macaulay_duration",
           "modified_duration", "convexity", "dv01", "price_yield_elasticity", "z_spread",
           "demand_elasticity_price", "demand_elasticity_yield", "ex_coupon", "convention",
           "quantity", "settlement_amount"]


def run_pipeline(data_dir: str | Path, out_dir: str | Path) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vcfg = load_config(data_dir / "config.json")
    as_of = vcfg.as_of

    # Holidays are scoped to this run; the global calendar registry is never modified.
    universe = load_term_sheets(data_dir / "term_sheets.json", load_market_holidays(data_dir))
    input_notes = list(universe.notes)
    curve, curve_errors = _load_curve(data_dir / "curve.csv", input_notes)
    trades, bench = data_dir / "trades.csv", data_dir / "benchmark.csv"
    benchmark = load_benchmark_csv(bench, vcfg) if bench.exists() else None
    demand = estimate_demand(trades, universe.bonds, vcfg, benchmark) if trades.exists() else NO_DEMAND
    pooled, per_bond, shrunk = demand.pooled, demand.per_bond, demand.shrunk
    trade_rejections, demand_warnings = demand.rejections, demand.warnings

    quote_rejections: list[dict] = []
    priced: list[dict] = []
    first_row: dict[tuple, int] = {}   # quote -> the row it first appeared on
    known_ids = universe.bonds.keys()
    for chk in load_quotes_csv(data_dir / "quotes.csv", input_notes):
        validate(chk, known_ids, vcfg)
        ident = chk.quote.bond_id if chk.quote else chk.bond_id
        if chk.ok:
            # The same quote twice (same bond, date, type, sides, size and source) is a
            # feed error. Pricing both would count its settlement twice.
            q = chk.quote
            seen = first_row.setdefault((q.bond_id, q.trade_date, q.quote_type, q.bid, q.ask, q.quantity,
                                         q.source), chk.row)
            if seen != chk.row:
                chk.reasons.append(f"duplicate of quote row {seen}")
        if not chk.ok:
            quote_rejections.append({"bond_id": ident, "stage": f"quote row {chk.row}",
                                     "reason": "; ".join(chk.reasons)})
            continue
        try:
            row = price_quote(universe.bonds[ident], chk, curve, as_of)
            _check_implied(row, vcfg)
        except INPUT_ERRORS as exc:   # one bad bond never stops the book
            quote_rejections.append({"bond_id": ident, "stage": f"pricing row {chk.row}",
                                     "reason": _reason(exc)})
            continue
        e_price = shrunk[ident][0] if ident in shrunk else (pooled.elasticity if pooled else None)
        if e_price is not None:
            row["demand_elasticity_price"] = e_price
            row["demand_elasticity_yield"] = yield_elasticity_of_demand(e_price, row["price_yield_elasticity"])
        priced.append(row)

    priced.sort(key=lambda r: (r["bond_id"], r["trade_date"]))
    rejections = sorted(curve_errors + universe.errors + quote_rejections + trade_rejections,
                        key=_rejection_key)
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
        "instrument": demand.instrument,
        "warnings": demand_warnings,
        "notes": demand.notes,
    }
    (out_dir / "elasticity.json").write_text(json.dumps(elasticity, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "as_of": str(as_of), "term_sheets_loaded": len(universe.bonds),
        "term_sheets_rejected": len(universe.errors), "quotes_priced": len(priced),
        "quotes_rejected": len(quote_rejections), "trade_rows_rejected": len(trade_rejections),
        "curve_pillars": 0 if curve is None else int(curve.times.size - 1),
        "pooled_demand_elasticity": None if pooled is None else round(pooled.elasticity, 6),
        "demand_warnings": len(demand_warnings),
        "input_notes": input_notes,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {"summary": summary, "priced": priced, "rejections": rejections, "warnings": demand_warnings,
            "notes": demand.notes, "input_notes": input_notes}
