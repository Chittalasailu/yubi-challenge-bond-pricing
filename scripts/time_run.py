"""Time the end-to-end ``run`` path on a seeded random book, against the vector kernel.

    PYTHONPATH=src python scripts/time_run.py 2000

The book is written to a temporary folder (term sheets, one two-sided price
quote per bond, the sample curve). ``run_pipeline`` prices quote by quote on
the scalar kernel; ``BatchPricer`` solves the same mid yields in one pass.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

from bondengine.batch import BatchPricer
from bondengine.engine import load_term_sheets, run_pipeline
from bondengine.pricing import price_from_yield
from bondengine.synthetic import random_bonds

ROOT = Path(__file__).resolve().parents[1]


def main(n: int, seed: int = 11) -> None:
    as_of = date(2026, 12, 1)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        shutil.copy(ROOT / "data" / "sample" / "curve.csv", data / "curve.csv")
        (data / "config.json").write_text(json.dumps({"as_of": str(as_of)}), encoding="utf-8")
        bonds = random_bonds(n, seed, as_of)
        (data / "term_sheets.json").write_text(json.dumps([b.ts.to_dict() for b in bonds]), encoding="utf-8")
        rng = np.random.default_rng(seed + 1)
        kept, settles, cleans = [], [], []
        with open(data / "quotes.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["bond_id", "trade_date", "quote_type", "bid", "ask", "quantity"])
            for b in bonds:
                try:
                    s = b.settlement_date(as_of)
                    c = price_from_yield(b, s, float(rng.uniform(0.04, 0.12))).clean
                except ValueError:
                    continue
                if 1.0 <= c <= 500.0:
                    w.writerow([b.bond_id, str(as_of), "CLEAN_PRICE", repr(c - 0.05), repr(c + 0.05), "1000000"])
                    kept.append(b)
                    settles.append(s)
                    cleans.append(c)

        t0 = time.perf_counter()
        load_term_sheets(data / "term_sheets.json")          # the schedule-build share of the run
        t_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = run_pipeline(data, Path(tmp) / "out")
        t_run = time.perf_counter() - t0
        t0 = time.perf_counter()
        _, ok = BatchPricer.from_bonds(kept, settles).solve_yields(np.array(cleans))
        t_vec = time.perf_counter() - t0
    q = res["summary"]["quotes_priced"]
    print(f"run_pipeline : {t_run:.2f} s for {n:,} term sheets and {q:,} priced quotes")
    print(f"  of which    {t_build:.2f} s builds the bonds (schedules) and about {t_run - t_build:.2f} s prices "
          f"quote by quote ({(t_run - t_build) / max(q, 1) * 1e3:.2f} ms per quote)")
    print(f"vector kernel: {t_vec:.2f} s for the same {len(kept):,} mid yields (profiles + solve), "
          f"converged {int(ok.sum()):,}/{len(kept):,}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
