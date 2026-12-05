# Changelog

The engine was written over three days, 3–5 December 2026. Each round of
review found problems, and each round's fixes landed with tests for them.
Dates and commits below are as recorded in git.

## 2026-12-06: realistic sample book, quote quantity

* The sample quotes drew a new credit spread every day, so a bond's price
  jumped up to 4% overnight (AMORT 104.78 to 100.47). Each bond now has one
  spread, and yesterday's quote differs from today's by the benchmark's move
  plus 2 bp of noise. The callable bond's yield quote is its yield to worst,
  as the engine reads it, not its maturity yield.
* Every sample bond was drawn with the same true elasticity (−9), so partial
  pooling correctly put all its weight on the pooled value and every bond
  showed −9.43. Each bond now has its own (−5 to −13, averaging −9): weights
  range from 0.04 to 0.38 and the values used keep the bonds' order. The
  pooled estimate is −9.38 [−11.70, −7.06].
* A quote with quantity 0 settled 0.00; it is now rejected. A blank quantity
  prices the quote and leaves the settlement amount blank. Whole face amounts
  print without ".0".
* The README and `pyproject.toml` no longer cap Python at 3.13; the suite
  passes on 3.15.
* 359 tests.

## 2026-12-05: out-of-sample input files, ex-coupon window

* **Fix:** one extra column in `quotes.csv` or `curve.csv` (an `isin`, say)
  stopped the whole run, and one extra field in each term sheet rejected the
  whole book. An extra name that looks like a misspelt or abbreviated known
  one (`qty`, `cpn`, `settlment_lag`) is still refused, now with a guess; any
  other is not used and is listed under `input_notes` in `summary.json` and
  the console.
* **Fix:** an ex-coupon window longer than a coupon period (a monthly bond
  with `ex_coupon_days` 30) let a buyer settle after the next coupon's record
  date and still be credited that coupon. Such a term sheet is now refused.
  The convention sweep now refuses 80 more of its cases (one-day final stubs,
  28 to 29 February, with a 3-day record window): 36,528 checked, 336
  refused, no failures.
* `make run DATA=/path/to/book` prices another folder in the container
  (`make serve DATA=...` reads its holiday files).
* The quote loop no longer rebuilds the set of known bonds for every quote,
  which made it quadratic in book size.
* 357 tests.

## 2026-12-05: API request strictness, `price` documented

* **Fix:** the API ignored unknown top-level keys, so a misspelt
  `settlement_date` was dropped and the bond priced at T+1 from `trade_date`
  without a word. Any key other than `term_sheet`, `trade_date`,
  `settlement_date`, `yield` and `clean_price` is now a 400 that names it.
* **Fix:** the API accepted both `trade_date` and `settlement_date` and
  silently ignored `trade_date`, even when settlement came before the trade.
  It now takes exactly one, as it already did for `yield` / `clean_price`.
* A body that is not valid JSON gets "request body is not valid JSON at line L
  column C (...)" instead of the bare parser message.
* The README documents the `price` command (`--term-sheet`, `--settle`,
  `--price` or `--yield`), and a test runs it as shown. The README's
  `.\run.ps1` had lost its backslash to a line break; restored.
* A malformed `coupon_steps`, `amortization` or `call_schedule` entry gave
  Python internals ("'int' object is not iterable", "not enough values to
  unpack", or "not a number: None" for a `{"date", "price"}` object). Each
  entry must now be a `[date, value]` pair or a `{"date", "value"}` object, and
  the error names the field and entry number. The README's test list is
  brought up to date.
* 353 tests.

## 2026-12-05: message wording

* The weak-instrument warning was cut off ("the pooled elasticity is"); it now
  ends "the pooled elasticity is used".
* The bad-print rejection said "99.0% from median (limit 400%)", which read as
  inside the limit. It now gives the ratio to the median and the rule: refused
  above 5x or below 1/5 of the median. The README describes it the same way.
* Stale-quote and too-wide-spread rejections now state their limit, as the
  yield-spread one already did: "30 days old, max 5 days", "17.14% too wide
  (max 5.00%)".
* The README explains `r_squared` in `elasticity.json`: for IV it can be
  negative and is not a measure of fit.
* 339 tests.

## 2026-12-05: checks beyond random draws

* `scripts/convention_sweep.py` builds a bond for every combination of day
  count, frequency, stub, end-of-month flag, business-day rule and awkward
  issue and maturity dates, and checks each against the invariants: 36,608 bonds, no failures (256 more
  term sheets are refused by input validation).
  Run against the old grid code, it fails 348 of 1,529 30E/360-ISDA cases, so
  it would have caught the February bug below at once.
* `scripts/elasticity_study.py` measures the estimator when the data break its
  assumptions: IV stays on target, with 94–97% interval coverage, under heavy
  tails, uneven noise, few prints and mixed elasticities. An invalid instrument
  breaks it, which is documented as the method's one assumption about the market.
* 338 tests.

## 2026-12-05: real-data instrument, weak identification, a stress-found fix

* **Fix:** a 30E/360-ISDA bond maturing on a February month-end had its exact
  last coupon 2/360 of a year short (4.2761 for 4.30), because 30E/360-ISDA
  turns a February month-end start into the 30th but leaves the maturity date
  alone, so maturity-to-maturity counted −2 days. The float kernel was right;
  the exact schedule now agrees. Found by the Hypothesis stress profile and kept
  as a regression test.
* **Demand:** the IV instrument can come from the data a desk actually has.
  `trades.csv` takes a `trade_date` column and `benchmark.csv` (`date,yield`)
  gives the benchmark yield on or before each print's date. Prints the
  benchmark cannot date are rejected, and a bad benchmark row stops the run
  naming its line. The sample book now uses this path: a year of dated prints
  against one benchmark series. The pooled IV estimate is −9.43 [−11.73, −7.13]
  against a true −9, while OLS on the same prints gives +2.93.
* **Demand:** a bond whose own first-stage F is below 10 (a weak instrument;
  short bonds barely move with yield) uses the pooled value, not its own
  estimate. A positive elasticity is a warning when it is significant or would
  be used for pricing; a noisy positive own estimate that shrinkage pulls below
  zero is a note in `elasticity.json` and the CLI.
* 327 tests.

## 2026-12-04: review fixes and former known limits

* `42a3b49`, `33ff45c`, `781c7ef`, `017ee14`, `b5e00d5`: PAR stub coupons are
  pro rata; the Z-spread is discounted from the curve date with forward rates;
  demand elasticity by two-stage least squares on an instrument; trade-print
  screen defaults set by simulation (`scripts/screen_study.py`); CI runs the
  no-Docker scripts on Linux, macOS and Windows; MIT licence. 304 tests.
* `34f210a`: submission details filled in.
* `bbe8a25`: ex-coupon rebates on the notional the buyer keeps; mid-period
  coupon steps apply from their date; month-end 30/360 bonds pay equal coupons;
  one-sided quotes are rejected; one bad trade print can no longer move every
  bond's elasticity; strict CSV and JSON intake naming file and line; the API
  listen queue holds a burst on macOS. 286 tests.

## 2026-12-03: first version and hardening

* `453342a`: the engine: conventions, schedules, exact and vector pricing
  kernels, curve bootstrap, demand elasticity, tests.
* `eda2fdf`, `5b62274`, `7699999`, `cc914b8`: overflow-proof input handling,
  run-scoped holidays, exact settlement amounts, coupons paid early by a
  business-day rule go to the seller, wide yield quotes rejected, weekend
  settlement refused by the API, strict term sheets and trade rows.
* `0654cb5`: byte-order marks, unfittable curves and stalled API clients.
* `f3dc7ea`, `0c48417`: clear error messages, plain-number CSV output, and a CI
  job that builds the Docker image and runs `make run`.
* `a53760e`, `d91e5c3`: config checked up front, bounded API load, base image
  and requirements pinned by digest and hash, strict holiday and quote intake.
  248 tests.
