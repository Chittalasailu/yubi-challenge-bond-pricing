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

Load is bounded. At most MAX_CONNECTIONS connections are served at once; a
connection beyond that is closed at once instead of getting a thread. At most
MAX_PRICING requests price at the same time (one large callable bond costs a
few seconds of CPU); a request that cannot start within REQUEST_TIMEOUT_S gets
503 with Retry-After.
"""
from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .calendars import HolidayMap, get_calendar
from .dates import parse_date
from .instrument import Bond, TermSheet
from .marketdata import PRICE_BAND, YIELD_BAND, yield_hint
from .pricing import price_from_yield, price_to_worst, yield_from_price, yield_to_worst

MAX_BODY = 256 * 1024
REQUEST_TIMEOUT_S = 10.0   # per socket read; a pricing request is a few hundred bytes
MAX_CONNECTIONS = 256      # open connections served at once; each holds one handler thread
MAX_PRICING = 4            # requests pricing at once; pure-Python CPU work shares one core anyway
# Before a 413, up to this much of the refused body is read and thrown away,
# for at most DRAIN_S seconds. Closing a socket with unread data makes the OS
# send a reset, and a client still sending its body would then see "connection
# reset" instead of the 413.
MAX_DRAIN = 4 * MAX_BODY
DRAIN_S = 2.0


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


REQUEST_FIELDS = frozenset({"term_sheet", "trade_date", "settlement_date", "yield", "clean_price"})


def parse_body(raw: bytes) -> Any:
    """The request body as JSON; a parse failure says where, in the same words as the file readers."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"request body is not valid JSON at line {exc.lineno} column {exc.colno} "
                         f"({exc.msg})") from None
    except UnicodeDecodeError:
        raise ValueError("request body is not valid UTF-8 JSON") from None


def handle_price(payload: dict, holidays: HolidayMap | None = None) -> dict:
    """Price one bond. ``holidays`` is the same per-calendar holiday map the batch run uses."""
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    # A misspelt key must not be dropped: "settlment_date" would otherwise price at
    # T+1 from trade_date without a word.
    unknown = set(payload) - REQUEST_FIELDS
    if unknown:
        raise ValueError(f"unknown request fields: {sorted(unknown)}; "
                         f"allowed: {sorted(REQUEST_FIELDS)}")
    raw_ts = payload.get("term_sheet")
    if not isinstance(raw_ts, dict):
        raise ValueError("term_sheet must be a JSON object")
    ts = TermSheet.from_dict(raw_ts)
    bond = Bond(ts, get_calendar(ts.calendar, holidays))
    # One date, as with yield / clean_price: given both, one would be ignored, and
    # a settlement before the trade would price without a word.
    if ("trade_date" in payload) == ("settlement_date" in payload):
        raise ValueError("give exactly one of 'trade_date' or 'settlement_date'")
    if "settlement_date" in payload:
        settle = parse_date(payload["settlement_date"], "settlement_date")
        if not bond.calendar.is_business_day(settle):
            raise ValueError(f"settlement_date {settle} is not a business day in calendar {bond.calendar.name!r}")
    else:
        settle = bond.settlement_date(parse_date(payload["trade_date"], "trade_date"))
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

    def _send(self, code: int, body: dict, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(body).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)
        except OSError:   # client went away or stopped reading: drop the reply, not a traceback
            self.close_connection = True

    def _discard(self, length: int) -> None:
        """Read and drop up to MAX_DRAIN bytes of a refused body, within DRAIN_S seconds."""
        left = min(length, MAX_DRAIN)
        deadline = time.monotonic() + DRAIN_S
        try:
            while left > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.connection.settimeout(min(remaining, self.timeout))
                chunk = self.rfile.read1(min(left, 64 * 1024))
                if not chunk:
                    break
                left -= len(chunk)
        except OSError:   # timeout or reset: answer anyway, then close
            pass
        finally:
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass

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
            self.close_connection = True
            self._discard(length)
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
        slots = getattr(self.server, "pricing_slots", None)
        if slots is not None and not slots.acquire(timeout=self.timeout):
            self._send(503, {"error": f"server busy: {self.server.max_pricing} requests are already "
                                      f"pricing; retry shortly"}, {"Retry-After": "1"})
            return
        try:
            payload = parse_body(raw)
            body = handle_price(payload, getattr(self.server, "holidays", None))
        except INPUT_ERRORS as exc:
            msg = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            self._send(400, {"error": msg})
            return
        except Exception:  # noqa: BLE001 - a bug must still produce a response, not a dropped socket
            self._send(500, {"error": "internal error"})
            return
        finally:
            if slots is not None:
                slots.release()
        self._send(200, body)

    def log_message(self, fmt, *args) -> None:  # keep test output quiet
        pass


class BoundedServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a cap on open connections, so a flood of idle
    or slow clients cannot create threads without limit."""

    # listen() backlog. socketserver's default is 5. macOS refuses connections
    # beyond the backlog at once (Linux and Windows are more forgiving), so 40
    # clients connecting together failed there with "connection refused".
    # The OS caps this at its own limit (somaxconn, 128 on macOS by default).
    request_queue_size = MAX_CONNECTIONS

    def __init__(self, address, handler, max_connections: int = MAX_CONNECTIONS):
        self.connection_slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address) -> None:
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)   # over the cap: close now rather than queue a thread
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()


def make_server(host: str = "127.0.0.1", port: int = 8080,
                holidays: HolidayMap | None = None,
                request_timeout: float = REQUEST_TIMEOUT_S,
                max_connections: int = MAX_CONNECTIONS,
                max_pricing: int = MAX_PRICING) -> ThreadingHTTPServer:
    srv = BoundedServer((host, port), Handler, max_connections)
    srv.holidays = dict(holidays or {})   # read-only after start; shared by handler threads
    srv.request_timeout = request_timeout
    srv.max_pricing = max_pricing
    srv.pricing_slots = threading.BoundedSemaphore(max_pricing)
    return srv
