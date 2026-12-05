"""End-to-end pipeline, determinism, out-of-sample universes and the HTTP API."""
import csv
import hashlib
import json
import shutil
import threading
import urllib.error
import urllib.request
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.engine import run_pipeline, settlement_amount
from bondengine.marketdata import PRICE_BAND, YIELD_BAND
from bondengine.pricing import price_from_yield, yield_to_worst
from bondengine.server import make_server
from bondengine.synthetic import random_bonds


def _digest(folder):
    h = hashlib.sha256()
    for name in ("pricing.csv", "rejections.csv", "elasticity.json", "summary.json"):
        h.update((folder / name).read_bytes())
    return h.hexdigest()


def test_sample_pipeline(sample_dir, tmp_path):
    res = run_pipeline(sample_dir, tmp_path / "a")
    s = res["summary"]
    assert (s["term_sheets_loaded"], s["term_sheets_rejected"]) == (12, 2)
    assert (s["quotes_priced"], s["quotes_rejected"]) == (24, 8)
    assert all(r["reason"] for r in res["rejections"])
    for r in res["priced"]:
        assert r["ytw"] <= r["ytm"] + 1e-15
        assert r["dirty_mid"] == pytest.approx(r["clean_mid"] + r["accrued"], abs=1e-12)
        assert r["dv01"] > 0 and r["modified_duration"] > 0
        assert r["demand_elasticity_price"] < 0
    pooled = json.loads((tmp_path / "a" / "elasticity.json").read_text())["pooled_fixed_effects"]
    assert pooled["ci_low"] < -9.0 < pooled["ci_high"]          # per-bond truths in the sample average -9


def test_pipeline_is_byte_deterministic(sample_dir, tmp_path):
    run_pipeline(sample_dir, tmp_path / "a")
    run_pipeline(sample_dir, tmp_path / "b")
    assert _digest(tmp_path / "a") == _digest(tmp_path / "b")


def test_settlement_amount_rounding():
    assert settlement_amount(100.5, 1) == Decimal("1.00")          # half-even: 1.005 -> 1.00
    assert settlement_amount(101.5, 1) == Decimal("1.02")          # 1.015 -> 1.02
    assert settlement_amount(99.123456, 10_000_000) == Decimal("9912345.60")


def test_out_of_sample_universe(sample_dir, tmp_path):
    """A fresh random book (different seed, different as-of) goes through the same pipeline."""
    as_of = date(2027, 6, 15)
    data = tmp_path / "oos"
    data.mkdir()
    shutil.copy(sample_dir / "curve.csv", data / "curve.csv")
    (data / "config.json").write_text(json.dumps({"as_of": str(as_of)}))
    bonds = random_bonds(150, seed=99, as_of=as_of)
    (data / "term_sheets.json").write_text(json.dumps([b.ts.to_dict() for b in bonds]))
    rng = np.random.default_rng(5)
    expected = {}
    with open(data / "quotes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "trade_date", "quote_type", "bid", "ask", "quantity"])
        for b in bonds:
            try:
                settle = b.settlement_date(as_of)
                y = float(rng.uniform(0.03, 0.14))
                clean = price_from_yield(b, settle, y).clean
                ytw = yield_to_worst(b, settle, clean).yield_ if b.ts.call_schedule else y
            except ValueError:
                continue
            # The engine refuses a quoted price or an implied yield to worst outside the sanity bands
            # (e.g. a callable priced at 191 with a call at 100.40 in 18 months: YTW -34%).
            if not (PRICE_BAND[0] <= clean <= PRICE_BAND[1] and YIELD_BAND[0] <= ytw <= YIELD_BAND[1]):
                continue
            expected[b.bond_id] = y
            w.writerow([b.bond_id, str(as_of), "CLEAN_PRICE", repr(clean), repr(clean), "1000000"])
    res = run_pipeline(data, tmp_path / "out")
    assert res["summary"]["quotes_priced"] == len(expected) > 100
    for r in res["priced"]:
        assert r["ytm"] == pytest.approx(expected[r["bond_id"]], abs=1e-9)


# ------------------------------------------------------------------- HTTP API
@pytest.fixture
def server():
    srv = make_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/price", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


TS = {"bond_id": "API", "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": "0.06",
      "frequency": 2, "day_count": "ACT/ACT-ICMA", "calendar": "NONE"}


def test_api_price_and_yield(server):
    with urllib.request.urlopen(server + "/healthz", timeout=10) as r:
        assert json.loads(r.read()) == {"status": "ok"}
    code, body = _post(server, {"term_sheet": TS, "settlement_date": "2024-01-15", "yield": 0.06})
    assert code == 200 and body["clean"] == pytest.approx(100.0, abs=1e-10)
    code, body2 = _post(server, {"term_sheet": TS, "settlement_date": "2024-03-01", "clean_price": 95.0})
    assert code == 200 and 0.06 < body2["yield"] < 0.08


@pytest.mark.parametrize("body", [
    {"term_sheet": TS, "settlement_date": "2024-03-01"},
    {"term_sheet": TS, "settlement_date": "2024-03-01", "yield": 0.05, "clean_price": 99},
    {"term_sheet": TS, "yield": 0.05},
    {"term_sheet": {**TS, "frequency": 7}, "settlement_date": "2024-03-01", "yield": 0.05},
    {"term_sheet": TS, "settlement_date": "2031-01-01", "yield": 0.05},
    {"term_sheet": TS, "settlement_date": "2024-03-01", "clean_price": -3},
    [1, 2, 3],
])
def test_api_rejects_bad_input(server, body):
    code, resp = _post(server, body)
    assert code == 400 and resp["error"]


def test_api_concurrent_requests_are_consistent(server):
    results, errors = [], []

    def worker(y):
        try:
            results.append((y, _post(server, {"term_sheet": TS, "settlement_date": "2025-02-03", "yield": y})[1]))
        except Exception as exc:  # pragma: no cover - surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(0.01 * (i % 10 + 1),)) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(results) == 40
    by_yield = {}
    for y, body in results:
        by_yield.setdefault(y, set()).add(body["clean"])
    assert all(len(v) == 1 for v in by_yield.values())   # identical answers under concurrency
