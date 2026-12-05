# Bond Pricing Engine (Yubi Campus Challenge, Problem 1)

[![make run (Docker)](https://github.com/Chittalasailu/yubi-challenge-bond-pricing/actions/workflows/docker.yml/badge.svg)](https://github.com/Chittalasailu/yubi-challenge-bond-pricing/actions/workflows/docker.yml) [![tests (Linux, macOS, Windows)](https://github.com/Chittalasailu/yubi-challenge-bond-pricing/actions/workflows/tests.yml/badge.svg)](https://github.com/Chittalasailu/yubi-challenge-bond-pricing/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A deterministic fixed-income pricing engine. It reads term sheets and market quotes, builds coupon schedules under real market conventions, and returns price, yield, accrued interest, risk measures, Z-spread and a demand-elasticity estimate for every bond. It has a scalar path for single requests and a vectorised path for whole books.

## Run it (one command)

Prerequisites: Docker and GNU make for `make run`. The no-Docker scripts need Python 3.12 or newer (the NumPy 2.5.2 pin has no wheels for older Pythons; CI runs 3.12, and the suite also passes on 3.15); `run.sh` uses whatever `python3` is on the path.

```bash
make run            # docker build (runs the full test suite) + price the sample book + benchmark
make run DATA=/path/to/book   # the same on your own folder of input files (mounted read-only)
```

Without Docker:

```bash
./run.sh            # Linux / macOS: venv, pinned deps, tests, sample run
```
```powershell
.\run.ps1           # Windows
```

On the development laptop, a slow machine (see SUBMISSION §6), a fresh clone ran the test suite in 40 s and the default run in 52 s: the sample book takes under 1 s, and generating the 10,000 random bonds for the benchmark takes about 40 s. The Docker image runs the same test suite as a build step, so the image only builds when every test passes. Results are written to `out/` (with `make run`, the container's `out/` is mounted onto `./out`).

Other targets: `make test`, `make stress` (3,000 random bonds per property), `make bench` (100k bonds), `make serve` (HTTP API on port 8080). `PYTHONPATH=src python scripts/time_run.py 2000` times the end-to-end `run` on a random book against the vector kernel.

Two GitHub Actions workflows check every push on clean machines: `docker.yml` runs `make run` on Ubuntu (Docker build, in-image test suite, sample run), and `tests.yml` runs the no-Docker scripts natively, `./run.sh` on Ubuntu and macOS and `.\run.ps1` on Windows.

Pinning: the base image is pinned by digest, every package in `requirements.txt` (transitive ones included) is pinned to one version with the sha256 of each published file, and every install runs `pip install --no-deps --require-hashes` followed by `pip check` in the image. The CI action is pinned to a commit. A test checks all three.

## What it handles

| Area | Supported |
|---|---|
| Day counts | ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (including stub periods), ACT/ACT-SEBI (Indian NCDs), 30/360 Bond Basis, 30E/360, 30E/360-ISDA (a regular 30/360 period pays exactly rate ÷ frequency, so month-end bonds pay equal coupons; accrued is 30/360 days ÷ 360, capped at the coupon) |
| Schedules | annual to monthly and zero-coupon; short or long front and back stubs; end-of-month rule; anchor-based generation (no date drift) |
| Business days | Following, Modified Following, Preceding, Modified Preceding, Unadjusted; weekend sets, fixed-date annual holidays (rule-based, any year), dated holidays from CSV, joint calendars (`IN+WEEKENDS`) |
| Term-sheet features | settlement lag, ex-coupon (record-date) windows (when the payment also repays principal, the negative accrued is on the notional the buyer keeps), amortisation, step-up coupons (a step inside a period applies from its date: the old rate accrues before it, the new rate after), call schedules (yield/price to worst), redemption premium, SEBI rule for maturity on a holiday (pay on the previous business day, accrue to the payment date) |
| Yield conventions | Street (ICMA periodic compounding with a fractional first period) and XIRR (annual compounding on actual payment dates, the Indian corporate-bond quote basis) |
| Analytics | clean/dirty price, exact accrued interest, YTM, YTW, Macaulay/modified duration, convexity, DV01, price-yield elasticity, Z-spread over a bootstrapped curve (discounted from the curve date with forward rates, so a T+1 settlement does not shift the curve) |
| Demand | price elasticity of demand from trade prints (within-bond OLS, HC1 robust errors, t intervals), partial pooling across bonds, conversion to yield elasticity of demand; two-stage least squares (IV) on the benchmark yield at each print's trade date (from `benchmark.csv`) or an `instrument` column, which removes the simultaneity bias of OLS (prices respond to demand), with the first-stage F reported; a bond with a weak instrument (F below 10) uses the pooled value; a print far from its bond's median price is rejected before fitting, and a significant or used positive elasticity is reported as a warning |
| Market data | validation with a reason for every rejection: crossed, stale, future-dated, one-sided (a mid needs both sides), too wide, out of band, non-finite, unknown bond, unparseable row |

## Architecture and execution flow

```mermaid
flowchart LR
    TS[term_sheets.json] --> V1[TermSheet.from_dict<br/>strict validation]
    V1 --> SCH[build_schedule<br/>calendar + BDC + stubs]
    SCH --> BOND[Bond<br/>float cash flows, eager<br/>exact cash flows, lazy]
    Q[quotes.csv] --> MD[marketdata.validate]
    MD -->|accepted| PROF[Bond.profile settle<br/>exponents, amounts per 100, exact accrued]
    MD -->|rejected + reasons| REJ[rejections.csv]
    BOND --> PROF
    PROF --> K1[pricing.py scalar kernel<br/>bracketed Newton]
    PROF --> K2[batch.py vector kernel<br/>ragged arrays]
    CRV[curve.csv] --> BOOT[ZeroCurve.bootstrap] --> ZS[z_spread]
    TR[trades.csv + benchmark.csv] --> EL[elasticity: FE IV or OLS + partial pooling]
    K1 --> OUT[pricing.csv / summary.json]
    ZS --> OUT
    EL --> OUT
```

1. **Term sheets** are parsed strictly: a field that looks like a misspelt or abbreviated known one (`coupon_rat`, `cpn`, `settlment_lag`, refused with a "did you mean"), impossible dates, bad conventions, stray amortisation or call dates, coupon steps outside the bond's life, a missing `coupon_rate` on a coupon-paying bond, non-integer frequencies, booleans given as anything but `true`/`false`, settlement or ex-coupon lags above 30 business days, and an ex-coupon window as long as a coupon period (a record date on or before the previous payment) are rejected with a reason. Any other extra field, such as `isin` or `rating`, is metadata: it is not used, and `summary.json` and the console list it under input notes. A bad sheet never stops the rest of the book: any error while loading or pricing one bond, including date overflow, becomes a row in `rejections.csv`.
2. **Schedule.** Coupon dates are computed as `anchor ± k·months` from maturity (front stubs) or issue (back stubs). Payment dates are adjusted, and accrual dates stay unadjusted unless the term sheet asks otherwise.
3. **Bond.** One `NotionalGrid` maps every date to a position measured in coupon periods. ICMA accrual and street-convention exponents both come from this map, so they cannot disagree. Discounting uses doubles. Money that changes hands (accrued interest, cash-flow reports, settlement amounts) uses exact `Fraction` arithmetic, rounded once with banker's rounding. For a price quote the settlement amount is built from the quoted decimal mid plus the exact accrued, so no float enters it.
4. **Profile.** For a settlement date the bond produces exponents, amounts per 100 of outstanding notional and the exact accrued interest. Ex-coupon and called scenarios only change this profile, and the numeric kernels stay the same.
5. **Kernels.** `pricing.py` (scalar) and `batch.py` (vectorised) solve the same equation. The test suite checks they agree to 1e-12. `run` and the API price quote by quote on the scalar kernel, so each quote is exact and fails on its own; the vector kernel drives `bench` and is the path for whole books (SUBMISSION §7).

```
src/bondengine/
  dates.py        month arithmetic, leap years
  daycount.py     8 conventions, exact Fraction + float paths
  calendars.py    business-day calendars and adjustment rules
  schedule.py     schedule generation, NotionalGrid
  instrument.py   TermSheet, Bond, CashFlow, DiscountProfile
  pricing.py      price <-> yield, risk, yield/price to worst
  batch.py        vectorised book pricing and yield solving
  curve.py        bootstrap, interpolation, Z-spread
  marketdata.py   quote parsing and validation
  elasticity.py   demand elasticity, t quantiles, partial pooling
  engine.py       end-to-end pipeline, deterministic outputs
  server.py       JSON HTTP API (standard library)
  synthetic.py    seeded random universes for tests and benchmarks
  bench.py, cli.py
```

## Inputs

`data/sample/` holds a hand-written book of 14 term sheets, two of them deliberately invalid. Quotes come from the sample curve plus one credit spread per bond, and yesterday's quote differs from today's by the benchmark's move plus a few bp. Trade prints are drawn with a known elasticity per bond (−5 to −13, averaging −9), so the estimate and its partial pooling can be checked against the truth. Every identifier and issuer is synthetic. `scripts/make_sample_data.py` regenerates the folder deterministically. Every date in every file is written `YYYY-MM-DD`; other forms such as `20261201` or `01/12/2026` are refused with the field's name.

* `term_sheets.json`: a list of term sheets. Required fields: `bond_id`, `issue_date`, `maturity_date`, `frequency`, `day_count`, and `coupon_rate` (decimal string) unless `frequency` is 0. Optional: `face_value`, `redemption`, `bdc`, `maturity_bdc`, `calendar`, `settlement_lag`, `ex_coupon_days`, `stub`, `eom`, `yield_convention`, `yield_frequency`, `adjust_final_accrual`, `coupon_steps`, `amortization`, `call_schedule` (each a list of `[date, value]` pairs, or `{"date": ..., "value": ...}` objects; a malformed entry is refused with the field and entry number). Other fields are handled as in step 1 above: a misspelt known field is refused, anything else is not used and is listed in the input notes.
* `quotes.csv`: `bond_id,trade_date,quote_type(CLEAN_PRICE|YIELD),bid,ask,quantity,source`. Prices are per 100 of outstanding notional and `quantity` is original face, so an amortised bond settles on `quantity × outstanding / face`. A blank `quantity` prices the quote with no settlement amount; zero or a negative one is rejected. For callable bonds, a `YIELD` quote is read as a yield to worst, and `bid_yield`/`ask_yield` are yields to worst. `quote_type` is required: a blank one is rejected rather than guessed. A row that repeats an earlier quote exactly (same bond, date, type, bid, ask, quantity and source) is rejected as `duplicate of quote row N`, so its settlement is not counted twice; the same bond quoted by two sources is two quotes.
* `curve.csv`: `kind(ZERO|PAR),tenor_years,rate,frequency`. A PAR instrument whose tenor is not a whole number of coupon periods has a short first period, which pays only for the time it covers (a 2.25-year semi-annual par bond pays 0.25 years of coupon first).
* `trades.csv`: `bond_id,price,quantity`, optionally `trade_date` and `instrument` (other columns are ignored). An instrument is something that moves the price but not demand itself. With real data that is the benchmark yield: put a `benchmark.csv` (`date,yield`, decimal closes, e.g. the 10-year government bond) next to `trades.csv`, and each print is matched to the last close on or before its `trade_date`. A print dated after `as_of`, before the series starts, or more than `max_staleness_days` after the last close is rejected; a bad benchmark row stops the run, naming its line. An explicit `instrument` column takes precedence. With an instrument, elasticity is estimated by IV; without one, by OLS, with a warning that OLS is biased where prices respond to demand. A bond whose own first-stage F is below 10 (a weak instrument: short bonds barely move with yield) uses the pooled value. A positive estimate is a warning when it is significant or would be used for pricing; an insignificant one that shrinkage pulls below zero is a note. Before fitting, a print is rejected when its price is outside the price band, or more than `max_trade_price_mads` (default 8) robust standard deviations of log price from the bond's median, or (a backstop for bonds whose prints mostly repeat one price) more than five times or less than a fifth of the median; the factor is 1 + `max_trade_price_deviation`, which defaults to 4. One mistyped price would otherwise set the slope for its bond and, through pooling, move every bond's elasticity. How far to trust the estimate is measured by `scripts/elasticity_study.py`: over 400 simulated books per scenario, IV stays unbiased and its 95% interval covers 94–97% of the time with heavy-tailed shocks, uneven noise, 20 prints a bond, or elasticities that differ by bond (where pooled IV estimates an average weighted towards long bonds), while OLS is biased towards zero. It fails, as any IV does, when the instrument is invalid, that is when demand for the bond moves the benchmark itself; no diagnostic in the data can rule that out, so it is an assumption about the market. The screen defaults come from `scripts/screen_study.py`: on 220,097 simulated clean prints across durations 0.1–20 years and yield volatilities of 10–100 bp they rejected none, and they caught every decimal-shift error. A fixed 15% band, by contrast, wrongly rejected 5% of the prints of long, volatile bonds.
* `config.json`: `as_of` plus the validation thresholds (price band, yield band, staleness, `max_relative_spread` for price quotes, `max_yield_spread` for yield quotes, and the two trade-print screens above). It is checked before anything is priced: an unknown or misspelt setting, a number written as text, a negative staleness, a non-positive spread limit or an upside-down band stops the run with a one-line `error: config.json: ...` and exit code 2.
* `holidays_<CAL>.csv` (e.g. `holidays_IN.csv`): optional dated holidays added to that calendar for this run only. `run`, `price` and `serve` all read them from the same `--data` folder, so the batch and the API agree on business days. The file needs a `date` column (any case, any position; other columns are ignored, rows starting with `#` are comments). A file without one, or a row with a missing or malformed date, stops the run with an error naming the file and line: dropping holidays silently would move settlement dates. A file for a calendar that is not built in (`holidays_NSE.csv`) defines it: Saturday/Sunday weekends plus those dates, usable as `"calendar": "NSE"`.

All input files are read as UTF-8, with or without the byte-order mark that Excel adds. Column names match whatever their case or surrounding spaces. Nothing is dropped without a trace: a file that is not UTF-8, is empty, is not valid JSON, or has a missing or repeated column, or an unknown column that looks like a misspelt or abbreviated known one (`qty` for `quantity`), stops the run with one line naming the file (and line); any other extra column (an `isin`, say) is not used and is listed in the input notes of `summary.json` and the console; a row with too many or too few fields, or a quoted field left open (which would swallow the rows after it), is rejected with its line number. Only blank lines are skipped, and row numbers stay true to the file. A `curve.csv` that cannot be used (a bad row, or a par rate no discount factor can fit) is reported in `rejections.csv` with stage `curve`; the book is still priced and only the Z-spread column is left blank. The batch run applies the sanity bands to the implied side too, as the API does: the price implied by a YIELD quote and the yield to worst implied by a price quote.

## Outputs (`out/`)

`pricing.csv` (one row per accepted quote), `rejections.csv` (every rejected term sheet, quote and trade row, with its reason, ordered by bond, stage and row number), `elasticity.json` (each estimate with its `method`, IV or OLS, and for IV the `first_stage_f` and the `ols_elasticity` it replaces; `r_squared`, the within-bond R² of log quantity, which for IV comes from the structural residuals that IV does not minimise, so it can be negative (−0.29 for the sample's pooled estimate) and is not a measure of fit (judge the estimate by `std_err` and its interval); `instrument`, where the instrument came from; a `warnings` list: positive elasticities, weak instruments, OLS without an instrument, and bonds that fall back to the pooled value; a `notes` list for numbers that need explaining but no action, such as a positive own estimate too noisy to tell from a negative one), `summary.json` (counts, the pooled elasticity, and `input_notes`: extra fields and columns that were not used). The same inputs always produce byte-identical files: rows are sorted, there are no timestamps, and floats use round-trip formatting. A test checks this.

In `rejections.csv`, `stage` says where the input failed (`term_sheet`, `curve`, `quote row N`, `pricing row N`, `trades row N`), and N is the line number in that file, counting the header as line 1.

`pricing.csv` columns. Prices are per 100 of outstanding notional, rates and yields are decimals a year (0.0785 is 7.85%), and a blank cell means "not available":

| Column | Meaning |
|---|---|
| `bond_id`, `status`, `trade_date`, `settlement`, `quote_type` | the quote, its settlement date, `CLEAN_PRICE` or `YIELD` |
| `clean_mid`, `accrued`, `dirty_mid` | mid clean price, accrued interest (negative when ex-coupon), dirty price |
| `ytm`, `ytw`, `workout_date` | yield to maturity, yield to worst, and the date that gives the worst (maturity unless a call is worse) |
| `bid_yield`, `ask_yield` | yield of each quoted side (to worst for callable bonds) |
| `macaulay_duration`, `modified_duration`, `convexity` | in years, years, years² |
| `dv01` | price change per 100 for a 1 bp fall in yield |
| `price_yield_elasticity` | (dP/P) / (dy/y) |
| `z_spread` | continuously compounded spread over the bootstrapped curve, which starts at `as_of` (blank without a usable curve) |
| `demand_elasticity_price`, `demand_elasticity_yield` | % change in traded quantity for a 1% change in price, and in yield |
| `ex_coupon`, `convention` | `True` inside the record-date window; `STREET` or `XIRR` |
| `quantity`, `settlement_amount` | original face traded; cash to settle in rupees, exact and rounded once to the paisa (both blank when the quote has no quantity) |

## HTTP API

```bash
python -m bondengine serve --port 8080 --data data/sample     # --data: where the holiday files are
curl -s localhost:8080/v1/price -d '{"term_sheet": {"bond_id":"X","issue_date":"2024-03-15",
  "maturity_date":"2029-03-15","coupon_rate":"0.0785","frequency":1,"day_count":"ACT/ACT-SEBI",
  "calendar":"IN","yield_convention":"XIRR"}, "trade_date":"2026-12-01", "clean_price":99.5}'
```

Response (200), for the request above:

```json
{"bond_id": "X", "settlement": "2026-12-02", "workout_date": "2029-03-15", "clean": 99.5,
 "dirty": 105.134795, "accrued": 5.634795, "yield": 0.080575, "macaulay_duration": 2.07104,
 "modified_duration": 1.91661, "convexity": 5.71673, "dv01": 0.02015, "yield_elasticity": -0.15443,
 "ex_coupon": false, "convention": "XIRR"}
```

(Values rounded here; the API returns full doubles.) Errors come back as `{"error": "<reason>"}`:

| Status | When |
|---|---|
| 400 | bad input: body not valid JSON, unknown request field, misspelt term-sheet field, bad date, value outside the sanity bands, settlement after maturity, and so on |
| 404 | any path other than `POST /v1/price` and `GET /healthz` |
| 408 | the request body did not arrive within the 10 s socket timeout |
| 413 | the body is over 256 KB |
| 500 | an unexpected fault (the connection still gets an answer) |
| 503 | 4 requests were already pricing and none finished within 10 s; retry after the `Retry-After` seconds |

The request takes only `term_sheet`, `trade_date` or `settlement_date`, and `yield` or `clean_price`; any other key is refused with a 400 that names it, so a misspelt `settlement_date` cannot be dropped and the bond priced at T+1 instead. Send exactly one of `trade_date` (settlement then follows the bond's settlement lag) or `settlement_date`; with both, one would have to be ignored, so the request is refused. Send exactly one of `yield` or `clean_price`, as a JSON number (a string such as `"0.08"` is refused). The input and the computed result must sit inside the default sanity bands of quote validation (clean price 1–500, yield −10% to 200%). These API bands are fixed in code; the batch run reads its bands from `config.json`. A `settlement_date` must be a business day in the bond's calendar (holiday files included). Bad input returns HTTP 400 with the reason and never a guessed price; an unexpected fault returns 500 rather than a dropped connection. Each socket read times out after 10 s, so a client that stalls mid-request gets a 408 (or a closed connection) and cannot hold a handler thread. Load is bounded: at most 256 connections are served at once (one past that is closed straight away, without a thread), and at most 4 requests price at the same time, since the largest allowed callable bond (1,440 monthly periods with a call on each coupon date) costs a few seconds of CPU. Callable bonds return the worst-case workout.

The `price` command prices one bond from the command line, with the same checks and the same JSON output as the API. `--term-sheet` is a file holding one term sheet (the `term_sheet` object above), `--settle` the settlement date, and one of `--price` (clean) or `--yield` (decimal):

```bash
python -m bondengine price --term-sheet bond.json --settle 2026-12-02 --price 99.5 --data data/sample
python -m bondengine price --term-sheet bond.json --settle 2026-12-02 --yield 0.080575
```

Bad input prints `error: <reason>` and exits with code 2.

## Tests

```bash
PYTHONPATH=src python -m pytest                              # 359 tests (each property runs 60 random bonds)
HYPOTHESIS_PROFILE=stress PYTHONPATH=src python -m pytest tests/test_invariants.py tests/test_calendar_schedule.py tests/test_daycount.py
PYTHONPATH=src python scripts/convention_sweep.py          # every convention combination
PYTHONPATH=src python scripts/elasticity_study.py          # the estimator under broken assumptions
```

The suite has these kinds of test:

* **Reference values:** ISDA day-count examples, closed-form annuity prices, hand-computed XIRR and street prices, and t quantiles.
* **Properties over random term sheets:** price-yield round trip to 1e-10, strictly decreasing and convex price, duration bounded by the last cash flow, finite-difference DV01, exact principal conservation, accrued-interest bounds, pull to par, and scalar-vs-vector parity. A stress run once found a 30E/360-ISDA bond maturing on a February month-end whose exact last coupon was 2/360 of a year short; it is fixed and kept as a regression test.
* **End to end:** sample-book expectations, byte determinism, an out-of-sample random book, and HTTP API behaviour under concurrent requests.
* **Hardening (`tests/test_hardening.py`):** poisoned term sheets and date overflow become rejections instead of crashing the run, strict parsing, API sanity bands, the batch and the API agreeing on holidays, exact settlement amounts (including amortised bonds), and callable-bond yield columns.
* **Settlement edges (`tests/test_settlement_edges.py`):** a coupon that a PRECEDING or MODIFIED_FOLLOWING adjustment pays on or before settlement goes to the seller (negative accrued, as when ex-coupon), wide yield quotes are rejected, the API refuses a weekend or holiday `settlement_date`, and an ex-coupon window longer than a coupon period (a monthly bond with `ex_coupon_days` 30, whose next coupon's record date would already have passed) is refused.
* **Input strictness (`tests/test_input_strictness.py`):** a coupon bond without a `coupon_rate` and coupon steps outside the bond's life are rejected, bad trade prints become rows in `rejections.csv`, rejections sort by row number, the API takes only JSON numbers, spaces around a term sheet's `bond_id` are removed so it matches its quotes and trades, and a quote with quantity 0 is rejected while a blank quantity prices without a settlement amount.
* **Error messages (`tests/test_error_messages.py`):** curve errors name the file line and field, quote errors name the side and field, a yield sent as 8 for 8% gets a hint, a matured bond's error gives its dates, a malformed `coupon_steps`, `amortization` or `call_schedule` entry is named by field and entry number, 400 and 413 are told apart, the API refuses unknown request fields, both or neither of `trade_date` and `settlement_date`, and a body that is not JSON (each with a plain-words reason), the `price` command works as documented here, and every numeric cell of `pricing.csv` is a plain number. Stale and too-wide quote rejections state their limit (`tests/test_curve_market_elasticity.py`), and a bad trade print gives its ratio to the median and the 5x rule (`tests/test_review_fixes.py`).
* **Data intake (`tests/test_data_intake.py`):** the holiday `date` column is found whatever its case or position, a holiday file without one is an error rather than an empty list, a bad holiday row names its file and line, a holiday file defines a new market's calendar, duplicate quote rows are priced once, a blank `quote_type` is refused, only `YYYY-MM-DD` dates are accepted, with the field named in the error, an unrelated extra term-sheet field or CSV column (`isin`) leaves every output unchanged and is listed in the input notes, and a misspelt term-sheet field (`cpn`, `settlment_lag`) is refused with a guess.
* **Limits and config (`tests/test_limits_and_config.py`):** each kind of bad `config.json` is a one-line error, the schedule cap error gives the dates and the limit, connections over the cap are closed and the slot comes back, pricing over the cap waits and then gets 503 with `Retry-After`, an oversized body always gets its 413 (the refused body is drained first, so the client never sees a connection reset), and every requirement, the base image and the CI action are pinned by hash.
* **Review fixes (`tests/test_review_fixes.py`):** an ex-coupon payment that repays principal is rebated on the notional the buyer keeps, the API's listen queue holds a burst of 64 connections, one mistyped trade price is rejected and leaves every elasticity unchanged, positive elasticities are warned about in `elasticity.json`, `summary.json` and the CLI, the sample book's two weakly identified short bonds use the pooled value, one-sided quotes are rejected, a mid-period coupon step applies from its date, month-end 30/360 bonds pay equal coupons, and non-UTF-8, empty, misheaded or ragged CSV files and broken JSON are reported with their file and line.
* **Former known limits (`tests/test_known_limits.py`):** a stub PAR rate taken from a flat curve bootstraps back to that flat curve (the old full-coupon stub did not), the Z-spread is discounted from the curve date with forward rates, IV recovers the true elasticity where OLS is biased (and its 95% interval covers 92–98% of the time), a useless instrument is flagged weak, the sample book is fitted by IV on the benchmark yield at each print's date (and an `instrument` column holding the same yields gives the same fit), prints the benchmark cannot date (after `as_of`, before the series, after a gap) are rejected, a bad `benchmark.csv` row stops the run naming its line, a weakly identified bond uses the pooled value, a noisy positive estimate that pricing does not use is a note while a significant or used one is a warning, IV stays on target with heavy-tailed or uneven noise, few prints and mixed elasticities (from `scripts/elasticity_study.py`), an invalid instrument breaks it as documented, the screen's defaults reject no clean simulated print but every decimal shift, and on the sample book, whose bonds have different true elasticities, partial pooling keeps part of each bond's estimate and their order.
* **Convention sweep (`tests/test_convention_sweep.py`, full grid in `scripts/convention_sweep.py`):** random draws can miss a rare combination, so the sweep builds a bond for every day count x frequency x stub x end-of-month flag x business-day rule x awkward issue and maturity date (leap days, February month-ends, the 30th and 31st), with ex-coupon days, a mid-period coupon step or amortisation rotating across them. Each bond must match its float kernel to 1e-12, put every grid date at a whole period, pay 30/360 regular coupons of exactly rate / frequency, repay face, keep accrued interest in bounds and round-trip price and yield. All 36,864 cases: 36,528 bonds checked, no failures (the other 336 term sheets are refused by input validation, 80 of them one-day final stubs whose record window would reach back past the previous payment). The test runs every 97th case, and checks that the sweep fails on the February grid bug it was written after.
* **Adversarial inputs (`tests/test_adversarial_inputs.py`):** files saved with a byte-order mark give byte-identical outputs, a par rate that cannot be fitted raises instead of looping, a bad curve costs only the Z-spread, stalled API clients get a 408 or a closed connection within the timeout, a client that resets mid-request leaves no traceback, the batch run refuses out-of-band implied prices and yields, and a missing input file is a one-line error with exit code 2.

## Changelog

[CHANGELOG.md](CHANGELOG.md) lists each review round, with its commits and dates.

## License

MIT; see [LICENSE](LICENSE).
