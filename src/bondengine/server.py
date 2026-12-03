"""Minimal JSON-over-HTTP pricing service (standard library only).

POST /v1/price   {"term_sheet": {...}, "trade_date" | "settlement_date": "YYYY-MM-DD",
                  "yield": 0.07  |  "clean_price": 99.5}
GET  /healthz

Every request is stateless and builds its own Bond, so handler threads share
nothing mutable. Bad input returns 400 with a reason and never a guessed price.
"""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .dates import parse_date
from .instrument import Bond, TermSheet
from .pricing import price_from_yield, price_to_worst, yield_from_price, yield_to_worst

MAX_BODY = 256 * 1024


def handle_price(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    bond = Bond(TermSheet.from_dict(payload.get("term_sheet") or {}))
    if "settlement_date" in payload:
        settle = parse_date(payload["settlement_date"])
    elif "trade_date" in payload:
        settle = bond.settlement_date(parse_date(payload["trade_date"]))
    else:
        raise ValueError("trade_date or settlement_date is required")
    has_y, has_p = "yield" in payload, "clean_price" in payload
    if has_y == has_p:
        raise ValueError("give exactly one of 'yield' or 'clean_price'")
    value = float(payload["yield"] if has_y else payload["clean_price"])
    if not math.isfinite(value):
        raise ValueError("input must be finite")
    if has_y:
        res = price_to_worst(bond, settle, value) if bond.ts.call_schedule else price_from_yield(bond, settle, value)
    else:
        res = yield_to_worst(bond, settle, value) if bond.ts.call_schedule else yield_from_price(bond, settle, value)
    return res.as_dict()


class Handler(BaseHTTPRequestHandler):
    server_version = "bondengine/1.0"

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/price":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._send(413 if length > MAX_BODY else 400, {"error": "missing or oversized body"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            self._send(200, handle_price(payload))
        except (ValueError, TypeError, KeyError) as exc:
            self._send(400, {"error": str(exc)})

    def log_message(self, fmt, *args) -> None:  # keep test output quiet
        pass


def make_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)
