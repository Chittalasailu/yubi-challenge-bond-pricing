"""Regression tests: byte-order marks, curves that cannot be fitted, stalled API clients,
implied price/yield bands in the batch run, and missing input files."""
import json
import shutil
import socket
import struct
import threading
import time

import pytest

from bondengine.cli import main
from bondengine.curve import CurveInstrument, ZeroCurve
from bondengine.engine import run_pipeline
from bondengine.server import make_server

OUTPUTS = ("pricing.csv", "rejections.csv", "elasticity.json", "summary.json")


def _copy(sample_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    return data


# ------------------------------------------------------------- byte-order marks
def test_inputs_saved_with_a_byte_order_mark_give_identical_outputs(sample_dir, tmp_path):
    """Excel's "CSV UTF-8" adds a BOM; it must not turn the header into '\\ufeffbond_id'."""
    run_pipeline(sample_dir, tmp_path / "plain")
    data = _copy(sample_dir, tmp_path)
    for path in data.iterdir():
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    run_pipeline(data, tmp_path / "bom")
    for name in OUTPUTS:
        assert (tmp_path / "bom" / name).read_bytes() == (tmp_path / "plain" / name).read_bytes(), name


# ------------------------------------------------------------- curve
def test_par_rate_that_cannot_be_fitted_raises_instead_of_looping():
    # The 1y zero fixes df(1) = 1, so a 500% annual coupon is worth more than par
    # whatever df(2) is. The bracket search used to run forever here.
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="cannot be fitted"):
        ZeroCurve.bootstrap([CurveInstrument("ZERO", 1.0, 0.0, 0), CurveInstrument("PAR", 2.0, 5.0, 1)])
    assert time.perf_counter() - t0 < 5


@pytest.mark.parametrize("bad_row", ["PAR,40,9.0,1", "PAR,40,abc,2", "SWAP,40,0.07,2", "PAR,40,0.07,2.5"])
def test_bad_curve_costs_only_the_z_spread(sample_dir, tmp_path, bad_row):
    base = run_pipeline(sample_dir, tmp_path / "base")
    data = _copy(sample_dir, tmp_path)
    with open(data / "curve.csv", "a", encoding="utf-8") as fh:
        fh.write(bad_row + "\n")
    res = run_pipeline(data, tmp_path / "out")
    assert res["summary"]["quotes_priced"] == base["summary"]["quotes_priced"]
    assert res["summary"]["curve_pillars"] == 0
    assert all(r["z_spread"] is None for r in res["priced"])
    curve_rows = [r for r in res["rejections"] if r["stage"] == "curve"]
    assert len(curve_rows) == 1 and "Z-spread left blank" in curve_rows[0]["reason"]
    for a, b in zip(base["priced"], res["priced"]):
        assert (a["bond_id"], a["clean_mid"], a["ytm"]) == (b["bond_id"], b["clean_mid"], b["ytm"])


def test_short_curve_row_with_kind_in_a_later_column_is_a_rejection(sample_dir, tmp_path):
    data = _copy(sample_dir, tmp_path)
    (data / "curve.csv").write_text("tenor_years,rate,frequency,kind\n1,0.05,0,ZERO\n2,0.06\n", encoding="utf-8")
    res = run_pipeline(data, tmp_path / "out")
    assert [r["stage"] for r in res["rejections"]].count("curve") == 1
    assert res["summary"]["quotes_priced"] > 0


# ------------------------------------------------------------- API timeout
@pytest.fixture
def slow_api():
    srv = make_server("127.0.0.1", 0, request_timeout=0.5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_stalled_body_gets_408_and_frees_the_thread(slow_api):
    with socket.create_connection(("127.0.0.1", slow_api)) as s:
        s.sendall(b"POST /v1/price HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n{")
        s.settimeout(5)
        reply = s.recv(200)
    assert reply.startswith(b"HTTP/1.0 408")


def test_stalled_headers_are_closed(slow_api):
    with socket.create_connection(("127.0.0.1", slow_api)) as s:
        s.sendall(b"POST /v1/price HTTP/1.1\r\n")    # headers never finished
        s.settimeout(5)
        assert s.recv(200) == b""                    # server closed the connection


def test_idle_connections_are_released_after_the_timeout(slow_api):
    stalled = [socket.create_connection(("127.0.0.1", slow_api)) for _ in range(5)]
    try:
        t0 = time.perf_counter()
        for s in stalled:
            s.settimeout(5)
            assert s.recv(200) == b""                # closed by the server, thread freed
        assert time.perf_counter() - t0 < 4          # timeout is 0.5 s
        with socket.create_connection(("127.0.0.1", slow_api)) as s:
            s.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
            s.settimeout(5)
            assert s.recv(200).startswith(b"HTTP/1.0 200")
    finally:
        for s in stalled:
            s.close()


def test_client_that_resets_mid_body_leaves_no_traceback(slow_api, capfd):
    s = socket.create_connection(("127.0.0.1", slow_api))
    s.sendall(b"POST /v1/price HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{")
    time.sleep(0.1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # close with RST
    s.close()
    time.sleep(1.0)
    assert "Traceback" not in capfd.readouterr().err


# ------------------------------------------------------------- implied bands in the batch run
def _with_config(sample_dir, tmp_path, quote_row, **cfg):
    data = _copy(sample_dir, tmp_path)
    config = json.loads((data / "config.json").read_text(encoding="utf-8"))
    (data / "config.json").write_text(json.dumps({**config, **cfg}), encoding="utf-8")
    with open(data / "quotes.csv", "a", encoding="utf-8") as fh:
        fh.write(quote_row + "\n")
    return run_pipeline(data, tmp_path / "out")


def test_yield_quote_with_an_out_of_band_implied_price_is_rejected(sample_dir, tmp_path):
    # -5% is inside the yield band, but the price it implies (about 215) is above max_price 150.
    res = _with_config(sample_dir, tmp_path, "SYN-GSEC-718-2034,2026-12-01,YIELD,-0.05,-0.0505,1000000,x",
                       max_price=150.0)
    assert not [r for r in res["priced"] if r["quote_type"] == "YIELD" and r["ytm"] < 0]
    assert any("implied clean price" in r["reason"] for r in res["rejections"])


def test_price_quote_with_an_out_of_band_implied_yield_is_rejected(sample_dir, tmp_path):
    # 20.0 is inside the price band, but implies a yield of about 44%, above max_yield 0.3.
    res = _with_config(sample_dir, tmp_path, "SYN-GSEC-718-2034,2026-12-01,CLEAN_PRICE,20.0,20.5,1000000,x",
                       max_yield=0.3)
    assert not [r for r in res["priced"] if r["clean_mid"] < 25]
    assert any("implied yield" in r["reason"] for r in res["rejections"])


# ------------------------------------------------------------- CLI
def test_missing_input_file_is_a_clean_error(tmp_path, capsys):
    assert main(["run", "--data", str(tmp_path / "nowhere"), "--out", str(tmp_path / "out"), "--no-bench"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "config.json" in err and "Traceback" not in err
