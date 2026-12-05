"""Command-line entry point: ``python -m bondengine <command>``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .bench import format_report, run_benchmark
from .fileio import read_json


LEGEND = ("Q: C = clean-price quote, Y = yield quote.  clean, accrued: per 100 outstanding.  YTM/YTW: % a year.\n"
          "ModDur: years.  DV01: price change per 100 for a 1 bp fall in yield.  Z bp: Z-spread over the curve.\n"
          "eD(y): % change in demand for a 1% change in yield (from trade prints).")


def _cmd_run(args: argparse.Namespace) -> int:
    from .engine import run_pipeline

    t0 = time.perf_counter()
    res = run_pipeline(args.data, args.out)
    elapsed = time.perf_counter() - t0
    s = res["summary"]
    print(f"== Pricing run (as of {s['as_of']}) ==")
    print(f"term sheets loaded {s['term_sheets_loaded']}, rejected {s['term_sheets_rejected']}; "
          f"quotes priced {s['quotes_priced']}, rejected {s['quotes_rejected']}; "
          f"trade rows rejected {s['trade_rows_rejected']}; "
          f"curve pillars {s['curve_pillars']}; elapsed {elapsed:.2f} s")
    w = max([4] + [len(r["bond_id"]) for r in res["priced"]]) + 2     # widest bond_id sets the column
    hdr = f"{'bond':<{w}}{'Q':<2}{'settle':>11}{'clean':>11}{'accrued':>10}{'YTM %':>9}{'YTW %':>9}" \
          f"{'ModDur':>8}{'DV01':>8}{'Z bp':>8}{'eD(y)':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in res["priced"]:
        zs = r.get("z_spread")
        ed = r.get("demand_elasticity_yield")
        print(f"{r['bond_id']:<{w}}{r['quote_type'][0]:<2}{r['settlement']:>11}{r['clean_mid']:>11.4f}"
              f"{r['accrued']:>10.4f}{r['ytm'] * 100:>9.4f}{r['ytw'] * 100:>9.4f}{r['modified_duration']:>8.3f}"
              f"{r['dv01']:>8.4f}{'' if zs is None else f'{zs * 1e4:.1f}':>8}"
              f"{'' if ed is None else f'{ed:.2f}':>8}")
    print(LEGEND)
    if res["warnings"]:
        print("\nDemand elasticity warnings:")
        for w_ in res["warnings"]:
            print(f"  {w_}")
    if res.get("notes"):
        print("\nDemand elasticity notes:")
        for n_ in res["notes"]:
            print(f"  {n_}")
    if res.get("input_notes"):
        print("\nInput notes:")
        for n_ in res["input_notes"]:
            print(f"  {n_}")
    if res["rejections"]:
        wr = max(len(r["bond_id"] or "?") for r in res["rejections"]) + 2
        print("\nRejected inputs (row = line number in the file, header = line 1):")
        for r in res["rejections"]:
            print(f"  {r['bond_id'] or '?':<{wr}}{r['stage']:<18}{r['reason']}")
    print(f"\noutputs written to {Path(args.out).resolve()}")
    if not args.no_bench:
        print(f"\n== Benchmark ({args.bench_n:,} random bonds, seed {args.seed}) ==")
        print(format_report(run_benchmark(args.bench_n, args.seed)))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    rep = run_benchmark(args.n, args.seed)
    print(format_report(rep))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


def _cmd_price(args: argparse.Namespace) -> int:
    from .calendars import load_market_holidays
    from .server import handle_price

    payload = {"term_sheet": read_json(args.term_sheet),
               "settlement_date": args.settle}
    if args.yld is not None:
        payload["yield"] = args.yld
    if args.price is not None:
        payload["clean_price"] = args.price
    print(json.dumps(handle_price(payload, load_market_holidays(args.data)), indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .calendars import load_market_holidays
    from .server import make_server

    holidays = load_market_holidays(args.data)
    srv = make_server(args.host, args.port, holidays)
    print(f"holiday files loaded from {args.data}: {sorted(holidays) or 'none'}")
    print(f"serving on http://{args.host}:{args.port}  (POST /v1/price, GET /healthz)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="price the sample book end to end, then benchmark")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="out")
    r.add_argument("--no-bench", action="store_true")
    r.add_argument("--bench-n", type=int, default=10_000)
    r.add_argument("--seed", type=int, default=7)
    r.set_defaults(fn=_cmd_run)

    b = sub.add_parser("bench", help="throughput / latency benchmark")
    b.add_argument("--n", type=int, default=100_000)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--json")
    b.set_defaults(fn=_cmd_bench)

    p = sub.add_parser("price", help="price one bond from a term-sheet JSON file")
    p.add_argument("--term-sheet", required=True)
    p.add_argument("--settle", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--yield", dest="yld", type=float)
    g.add_argument("--price", type=float)
    p.add_argument("--data", default="data/sample", help="folder with holidays_<CAL>.csv files")
    p.set_defaults(fn=_cmd_price)

    s = sub.add_parser("serve", help="run the JSON pricing API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--data", default="data/sample", help="folder with holidays_<CAL>.csv files")
    s.set_defaults(fn=_cmd_serve)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except OSError as exc:      # missing input file, unwritable --out folder, port already in use
        where = f": {exc.filename}" if exc.filename else ""
        print(f"error: {exc.strerror or exc}{where}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
