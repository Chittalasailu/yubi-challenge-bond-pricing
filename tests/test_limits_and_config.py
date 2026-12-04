"""Regression tests: config.json is checked up front, the API bounds its load,
the schedule cap explains itself, and every dependency is pinned exactly."""
import json
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import pytest

from bondengine.cli import main
from bondengine.marketdata import ValidationConfig
from bondengine.server import handle_price, make_server

ROOT = Path(__file__).resolve().parents[1]
SHEET = {"bond_id": "X", "issue_date": "2024-03-15", "maturity_date": "2029-03-15", "coupon_rate": "0.0785",
         "frequency": 1, "day_count": "ACT/ACT-SEBI", "calendar": "IN", "yield_convention": "XIRR"}


# ------------------------------------------------------------- config.json
def _run_with_config(sample_dir, tmp_path, text, capsys):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    (data / "config.json").write_text(text, encoding="utf-8")
    code = main(["run", "--data", str(data), "--out", str(tmp_path / "out"), "--no-bench"])
    return code, capsys.readouterr().err


BASE = {"as_of": "2026-12-01", "max_staleness_days": 5, "min_price": 1.0, "max_price": 500.0,
        "min_yield": -0.1, "max_yield": 2.0, "max_relative_spread": 0.05, "max_yield_spread": 0.005}


@pytest.mark.parametrize("config,expected", [
    ([], "must hold a JSON object of settings"),
    ({k: v for k, v in BASE.items() if k != "as_of"}, "as_of is missing"),
    ({**BASE, "as_of": "01/12/2026"}, "as_of '01/12/2026' is not a YYYY-MM-DD date"),
    ({**BASE, "max_staleness_days": "5"}, "max_staleness_days must be a whole number of days"),
    ({**BASE, "max_staleness_days": -1}, "max_staleness_days must be a whole number of days, 0 or more"),
    ({**BASE, "min_price": "1"}, "min_price must be a number, got '1'"),
    ({**BASE, "max_yield": True}, "max_yield must be a number, got True"),
    ({**BASE, "min_price": 600}, "price band needs 0 < min_price < max_price, got [600, 500.0]"),
    ({**BASE, "min_yield": 3.0}, "yield band needs min_yield < max_yield"),
    ({**BASE, "max_relative_spread": 0}, "max_relative_spread must be above 0"),
    ({**BASE, "max_stalenes_days": 5}, "unknown settings ['max_stalenes_days']"),
], ids=["list", "no-as_of", "bad-as_of", "text-staleness", "negative-staleness", "text-price", "bool-yield",
        "price-band-upside-down", "yield-band-upside-down", "zero-spread", "misspelt-key"])
def test_bad_config_is_refused_with_a_clear_message(sample_dir, tmp_path, capsys, config, expected):
    code, err = _run_with_config(sample_dir, tmp_path, json.dumps(config), capsys)
    assert code == 2
    assert err.startswith("error: config.json: ") and expected in err, err
    assert "Traceback" not in err and "not supported between" not in err


def test_config_that_is_not_json_is_refused(sample_dir, tmp_path, capsys):
    code, err = _run_with_config(sample_dir, tmp_path, "{as_of: 2026-12-01}", capsys)
    assert code == 2 and err.startswith("error: config.json: not valid JSON")


def test_whole_number_thresholds_are_accepted():
    cfg = ValidationConfig(as_of=date(2026, 12, 1), min_price=1, max_price=500, max_yield=2)
    assert cfg.max_price == 500


# ------------------------------------------------------------- schedule cap
def test_schedule_cap_error_gives_the_dates_and_the_limit():
    sheet = {**SHEET, "frequency": 12, "day_count": "30/360", "maturity_date": "2154-03-15"}
    with pytest.raises(ValueError, match=r"issue 2024-03-15 to maturity 2154-03-15 at frequency 12 "
                                         r"has more than 1440 coupon periods"):
        handle_price({"term_sheet": sheet, "settlement_date": "2026-12-01", "yield": 0.08})


# ------------------------------------------------------------- API load limits
def _serve(**kwargs):
    srv = make_server("127.0.0.1", 0, **kwargs)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _healthz(port):
    """The reply's first bytes, or b"" if the server closed or reset the connection."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
            return s.recv(200)
    except OSError:
        return b""


def test_connections_over_the_cap_are_closed_without_a_thread():
    srv = _serve(max_connections=1, request_timeout=5)
    port = srv.server_address[1]
    try:
        holder = socket.create_connection(("127.0.0.1", port))
        holder.sendall(b"GET /healthz HTTP/1.1\r\n")          # takes the only slot, headers unfinished
        time.sleep(0.3)
        assert _healthz(port) == b""                           # over the cap: closed at once
        holder.close()                                         # the slot frees as its thread ends
        deadline = time.monotonic() + 5
        reply = b""
        while time.monotonic() < deadline and not reply.startswith(b"HTTP/1.0 200"):
            reply = _healthz(port)
            time.sleep(0.05)
        assert reply.startswith(b"HTTP/1.0 200")
    finally:
        srv.shutdown()
        srv.server_close()


def test_pricing_over_the_cap_waits_then_gets_503_with_retry_after():
    srv = _serve(max_pricing=1, request_timeout=0.5)
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/price"
    body = json.dumps({"term_sheet": SHEET, "trade_date": "2026-12-01", "yield": 0.08}).encode()
    try:
        assert srv.pricing_slots.acquire(timeout=1)            # a long request holds the only slot
        t0 = time.perf_counter()
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST"), timeout=10)
        assert exc.value.code == 503 and exc.value.headers["Retry-After"] == "1"
        assert "server busy" in json.loads(exc.value.read())["error"]
        assert time.perf_counter() - t0 >= 0.4                 # it waited for a slot first
        srv.pricing_slots.release()
        with urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST"), timeout=10) as r:
            assert r.status == 200 and json.loads(r.read())["bond_id"] == "X"
    finally:
        srv.shutdown()
        srv.server_close()


def test_oversized_body_is_answered_413_not_reset():
    """The refused body is drained first: closing with unread data would reset the connection."""
    srv = _serve()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/price"
    try:
        for _ in range(10):   # the reset was a race, so try it more than once
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(urllib.request.Request(url, data=b" " * (300 * 1024), method="POST"),
                                       timeout=10)
            assert exc.value.code == 413
    finally:
        srv.shutdown()
        srv.server_close()


def test_huge_declared_body_that_never_arrives_still_gets_413_quickly():
    srv = _serve()
    try:
        with socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=10) as s:
            t0 = time.perf_counter()
            s.sendall(b"POST /v1/price HTTP/1.1\r\nHost: x\r\nContent-Length: 10000000000\r\n\r\n{")
            assert s.recv(200).startswith(b"HTTP/1.0 413")
            assert time.perf_counter() - t0 < 5        # drain gives up after 2 s
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------- pinning
# The Docker image holds requirements.txt but not the Dockerfile or the CI
# workflow, so those checks run only in a checkout.
def test_every_requirement_is_pinned_with_hashes():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").replace("\\\n", " ")
    reqs = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    assert reqs
    for line in reqs:
        assert re.match(r"^[A-Za-z0-9_.-]+==[0-9][^ ;]*", line), line
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", line), line


def test_base_image_and_ci_actions_are_pinned_by_digest():
    dockerfile = ROOT / "Dockerfile"
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    if not (dockerfile.exists() and workflows):
        pytest.skip("Dockerfile and workflows are not in the image")
    froms = [l for l in dockerfile.read_text(encoding="utf-8").splitlines() if l.startswith("FROM ")]
    assert froms and all(re.search(r"@sha256:[0-9a-f]{64}\b", l) for l in froms), froms
    assert {w.name for w in workflows} >= {"docker.yml", "tests.yml"}
    for workflow in workflows:
        uses = re.findall(r"uses:\s*(\S+)", workflow.read_text(encoding="utf-8"))
        assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses), (workflow.name, uses)
