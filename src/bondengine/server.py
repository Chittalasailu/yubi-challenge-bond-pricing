"""Minimal JSON-over-HTTP pricing service (standard library only).

POST /v1/price   {"term_sheet": {...}, "trade_date" | "settlement_date": "YYYY-MM-DD",
                  "yield": 0.07  |  "clean_price": 99.5}
GET  /healthz

Every request is stateless and builds its own Bond. Handler threads share only
read-only data (the holiday map) and thread-safe caches. Bad input returns 400
with a reason and never a guessed price. A settlement_date must be a business
day in the bond's calendar. Inputs and results outside the default sanity
bands of quote validation (PRICE_BAND, YIELD_BAND) are refused. Each socket
read times out after REQUEST_TIMEOUT_S, so a stalled client cannot hold a
handler thread.
"""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .calendars import HolidayMap, get_calendar
from .dates import parse_date
from .instrument import Bond, TermSheet
from .marketdata import PRICE_BAND, YIELD_BAND, yield_hint
from .pricing import price_from_yield, price_to_worst, yield_from_price, yield_to_worst

MAX_BODY = 256 * 1024
REQUEST_TIMEOUT_S = 10.0   # per socket read; a pricing request is a few hundred bytes


# Errors caused by bad input: answered with 400. OverflowError (an
# ArithmeticError) comes from date arithmetic near year 9999, RecursionError
# from absurdly nested JSON.
INPUT_ERRORS = (ValueError, TypeError, KeyError, ArithmeticError, RecursionError)


def _number(value: Any, name: str) -> float:
    """A JSON number. Strings such as "0.08" and booleans are refused, not coerced."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number, got {type(value).__name__} {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def _in_band(x: float, band: tuple[float, float], what: str, hint: str = "") -> None:
    lo, hi = band
    if not lo <= x <= hi:
        raise ValueError(f"{what} {x!r} outside sanity band [{lo}, {hi}]{hint}")


def handle_price(payload: dict, holidays: HolidayMap | None = None) -> dict:
    """Price one bond. ``holidays`` is the same per-calendar holiday map the batch run uses."""
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    raw_ts = payload.get("term_sheet")
    if not isinstance(raw_ts, dict):
        raise ValueError("term_sheet must be a JSON object")
    ts = TermSheet.from_dict(raw_ts)
    bond = Bond(ts, get_calendar(ts.calendar, holidays))
    if "settlement_date" in payload:
        settle = parse_date(payload["settlement_date"])
        if not bond.calendar.is_business_day(settle):
            raise ValueError(f"settlement_date {settle} is not a business day in calendar {bond.calendar.name!r}")
    elif "trade_date" in payload:
        settle = bond.settlement_date(parse_date(payload["trade_date"]))
    else:
        raise ValueError("trade_date or settlement_date is required")
    has_y, has_p = "yield" in payload, "clean_price" in payload
    if has_y == has_p:
        raise ValueError("give exactly one of 'yield' or 'clean_price'")
    callable_ = bool(bond.ts.call_schedule)
    if has_y:
        value = _number(payload["yield"], "yield")
        _in_band(value, YIELD_BAND, "yield", yield_hint(value, YIELD_BAND[1]))
        res = price_to_worst(bond, settle, value) if callable_ else price_from_yield(bond, settle, value)
        _in_band(res.clean, PRICE_BAND, "implied clean price")
    else:
        value = _number(payload["clean_price"], "clean_price")
        _in_band(value, PRICE_BAND, "clean_price")
        res = yield_to_worst(bond, settle, value) if callable_ else yield_from_price(bond, settle, value)
        _in_band(res.yield_, YIELD_BAND, "implied yield")
    return res.as_dict()


class Handler(BaseHTTPRequestHandler):
    server_version = "bondengine/1.0"

    def setup(self) -> None:
        # A socket timeout, so a client that sends half a request (or nothing)
        # cannot hold a handler thread forever. Header reads that time out are
        # closed by the base class; a body read that times out gets a 408.
        self.timeout = getattr(self.server, "request_timeout", REQUEST_TIMEOUT_S)
        super().setup()

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:   # client went away or stopped reading: drop the reply, not a traceback
            self.close_connection = True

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
        if length > MAX_BODY:
            self._send(413, {"error": f"request body of {length} bytes is over the {MAX_BODY}-byte limit"})
            return
        if length <= 0:
            self._send(400, {"error": "send a JSON body with a positive Content-Length header"})
            return
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            self.close_connection = True
            self._send(408, {"error": f"request body not received within {self.timeout} s"})
            return
        except ConnectionError:   # client reset the connection: there is nobody to answer
            self.close_connection = True
            return
        if len(raw) < length:   # client closed early
            self.close_connection = True
            self._send(400, {"error": "request body shorter than Content-Length"})
            return
        try:
            payload = json.loads(raw)
            body = handle_price(payload, getattr(self.server, "holidays", None))
        except INPUT_ERRORS as exc:
            msg = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            self._send(400, {"error": msg})
            return
        except Exception:  # noqa: BLE001 - a bug must still produce a response, not a dropped socket
            self._send(500, {"error": "internal error"})
            return
        self._send(200, body)

    def log_message(self, fmt, *args) -> None:  # keep test output quiet
        pass


def make_server(host: str = "127.0.0.1", port: int = 8080,
                holidays: HolidayMap | None = None,
                request_timeout: float = REQUEST_TIMEOUT_S) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.holidays = dict(holidays or {})   # read-only after start; shared by handler threads
    srv.request_timeout = request_timeout
    return srv
