**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** CHITTALA SAILU

**Institution & Roll Identifier:** VIT-AP University | 23BCE8066

**GitHub Repository Link:** https://github.com/Chittalasailu/yubi-challenge-bond-pricing

**Target Commit Hash:** 28e2d3eb4814a7ba67585a8fb10b88890805a0e7

## 1. Problem Definition
Turn term sheets and quotes into price, yield, accrued interest and risk that are reproducible to the paisa, follow market conventions, scale to a whole book, and show how demand reacts to price.

## 2. Solution Approach with Use Case
A dealer loads term sheets and end-of-day quotes:
1. Term sheets are validated strictly; a bad sheet is reported and the rest still prices.
2. Quotes are screened (crossed, stale, wide, one-sided, garbled), with a reason per rejection.
3. Accepted quotes give clean/dirty price, YTM/YTW, duration, convexity, DV01 and Z-spread.
4. Trade prints give price elasticity of demand, also restated against yield.

Trade-offs: exact rationals for money changing hands, doubles for discounting; street and XIRR yields (Indian corporates quote XIRR); NumPy as the only runtime dependency.

## 3. User Interface
A CLI (`run`, `bench`, `price`, `serve`) and a JSON API (`POST /v1/price`) for single requests, with CSV/JSON outputs.

## 4. System Architecture & Technical Approach
Dirty price per 100 outstanding is P(y) = Σ Aᵢ(1+y/f)^(−tᵢ) with Aᵢ > 0 and tᵢ ≥ 0. P is strictly decreasing and convex on y > −f, so every positive price has exactly one yield. Bracketed Newton (bisection fallback) cannot diverge; it starts from the zero-equivalent guess f((ΣA/P)^(1/t̄) − 1).

* **NotionalGrid** maps dates to coupon-period positions; ICMA stub accrual and street exponents share it, so they cannot drift apart.
* **Anchor-based schedules** (`maturity − k·months`) prevent 31st→28th drift.
* **Ragged vector kernel:** flat cash-flow arrays and `np.add.reduceat`, with no padding.
* **Curve:** log-linear discount factors bootstrapped one pillar at a time (Illinois root), so inputs reprice exactly.
* **Elasticity:** ln Q = aᵢ + ε ln P within bond, 2SLS on the trade-date benchmark yield (demand moves price, biasing OLS), HC1 errors, DerSimonian-Laird pooling; weak-instrument bonds (F < 10) pooled.

## 5. Invariants, Concurrency & Edge Conditions
338 tests, plus a 36,864-case convention sweep. Property tests draw random term sheets across every convention (3,000 cases each under stress):
* price↔yield round trip within 1e-10; price strictly decreasing and convex; Macaulay duration ≤ last cash-flow time;
* principal repaid equals face exactly; accrued interest within [0, coupon], or [−coupon, 0] when ex-coupon;
* scalar and vector kernels agree (price 1e-12 relative); outputs byte-identical across runs;
* curve reprices inputs to 1e-13; Z-spread recovers an injected spread to 1e-12;
* 95% elasticity intervals cover the truth in 93.9% of 4,000 simulations.

Edge cases: leap-day EOM maturities, holiday maturities, ex-coupon and early-paid coupons, ex-coupon amortisation, mid-period coupon steps, amortisation with calls, yields from −2% to 500%, NaN/∞/negative inputs, poisoned term sheets, 40 concurrent API calls.

## 6. Empirical Benchmarks
Setup: slow Windows 11 laptop (`sum(range(10⁷))` takes 1.8 s), Python 3.12.1, NumPy 2.5.2, one thread. Book: 20,000 seeded random bonds, 66.5 cash flows on average, all conventions.

| Stage | Result |
|---|---|
| Vector price | 143,000 bonds/s (140 ms) |
| Vector yield solve | 19,800 bonds/s; 20,000/20,000 converged; max error 1.8e-12 |
| Scalar price p50 / p99 | 258 / 1,780 µs |
| Scalar yield p50 / p99 | 565 / 5,685 µs |
| Generation + schedule build | 96 s total (one-off per term sheet) |
| `run`, 2,000 bonds | 22 s (pricing 7 ms/quote) |

## 7. Trade-Off Analysis & Scalability Limits
* Exact rational cash flows are built lazily; only reports and settlement pay for them.
* `run`'s bottleneck is quote-by-quote scalar pricing with full analytics (14 of 22 s), then schedules. The vector kernel solves the same yields in 0.7 s, but only `bench` uses it. At 10×: vector kernel for `run` yields and risk, scalar only for settlement and Z-spread; cache bonds by term-sheet hash; shard across processes.
* Vector memory is about 16 bytes per cash flow; larger books run in chunks.

## 8. AI Assistance Audit Log
Tools used: Claude Code (Anthropic's Claude models) for code, tests and reviews.

Flaws in AI output, diagnosed and fixed:
1. **Curve bootstrap:** the pillar was appended before its root solve, so the residual saw a duplicate time. It now solves first; an exact-reprice test covers it.
2. **Solver start:** the linear guess (ΣA/P − 1)/t gave 136% for a 29-year zero at 13.5%, forcing 27 bisection passes. The zero-equivalent guess solves 5× faster.
3. **Shrinkage:** a method-of-moments τ² gave per-bond estimates weight 0.95 on homogeneous data, because one short bond had a huge standard error. DerSimonian-Laird fixed it.
4. **Tests:** a wrong stub date and an over-tight pull-to-par tolerance, corrected by hand-checking.
5. **Conventions:** amortising ex-coupon rebates, late coupon steps, unequal month-end 30/360 coupons, a short 30E/360-ISDA February final coupon; all regression-tested.
