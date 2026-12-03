**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Full Name]

**Institution & Roll Identifier:** [College Name | Roll Number]

**GitHub Repository Link:** [URL]

**Target Commit Hash:** [7–40 character SHA]

## 1. Problem Definition
Turn term sheets and quotes into price, yield, accrued interest and risk that are reproducible to the paisa, follow real market conventions, scale to a whole book, and show how demand reacts to price.

## 2. Solution Approach with Use Case
A dealer loads term sheets and end-of-day quotes:
1. Term sheets are validated strictly. A bad sheet is reported and the rest of the book still prices.
2. Quotes are screened (crossed, stale, wide, one-sided, garbled), with a reason for each rejection.
3. Accepted quotes give clean/dirty price, YTM/YTW, duration, convexity, DV01 and Z-spread.
4. Trade prints give price elasticity of demand, also restated against yield.

Trade-offs: exact rationals for money that changes hands and doubles for discounting (auditable and fast); street and XIRR yields (Indian corporates quote XIRR); NumPy as the only runtime dependency.

## 3. User Interface
A CLI (`run`, `bench`, `price`, `serve`) and a JSON API (`POST /v1/price`) for single requests, with CSV/JSON outputs.

## 4. System Architecture & Technical Approach
Dirty price per 100 outstanding is P(y) = Σ Aᵢ(1+y/f)^(−tᵢ) with Aᵢ > 0 and tᵢ ≥ 0. P is strictly decreasing and convex on y > −f, so every positive price has exactly one yield. The solver is bracketed Newton with bisection fallback, so it cannot diverge. It starts from the zero-equivalent guess f((ΣA/P)^(1/t̄) − 1).

* **NotionalGrid** maps a date to its position in coupon periods. ICMA stub accrual and street exponents both use it, so they cannot drift apart.
* **Anchor-based schedules** (`maturity − k·months`) prevent 31st→28th drift.
* **Ragged vector kernel:** flat cash-flow arrays and `np.add.reduceat`, with no padding.
* **Curve:** log-linear discount factors bootstrapped one pillar at a time (Illinois root), so inputs reprice exactly.
* **Elasticity:** within-bond OLS, ln Q = aᵢ + ε ln P, with HC1 errors and t intervals, partially pooled across bonds (DerSimonian-Laird).

## 5. Invariants, Concurrency & Edge Conditions
Tested by 185 tests. The property tests draw random term sheets covering every convention, and each property was also run on 3,000 cases:
* price↔yield round trip within 1e-10; price strictly decreasing and convex; Macaulay duration no longer than the last cash flow;
* principal repaid equals face exactly; accrued interest within [0, coupon], or [−coupon, 0] when ex-coupon;
* scalar and vector kernels agree (price 1e-12 relative); outputs byte-identical across runs;
* curve reprices inputs to 1e-13; Z-spread recovers an injected spread to 1e-12;
* 95% elasticity intervals cover the truth in 93.9% of 4,000 simulations.

Edge cases: leap-day EOM maturities, all stub types, SEBI holiday maturity, ex-coupon windows and early-paid coupons, amortisation with calls, yields from −2% to 500%, NaN/∞/negative inputs, out-of-life settlement, poisoned term sheets, and 40 concurrent API calls on stateless handlers.

## 6. Empirical Benchmarks
Setup: Windows 11 laptop, Python 3.12.1, NumPy 2.5.2, one thread. The machine is slow (`sum(range(10⁷))` takes 1.8 s against about 0.2 s on a typical desktop). The book is 20,000 seeded random bonds with 66.5 cash flows on average, mixing all conventions.

| Stage | Result |
|---|---|
| Vector price | 143,000 bonds/s (140 ms) |
| Vector yield solve | 19,800 bonds/s; 20,000/20,000 converged; max error 1.8e-12 |
| Scalar price p50 / p99 | 258 / 1,780 µs |
| Scalar yield p50 / p99 | 565 / 5,685 µs |
| Generation + schedule build | 96 s total (one-off per term sheet) |

## 7. Trade-Off Analysis & Scalability Limits
* Exactness costs time, so rational cash flows are built lazily and only reports and settlement pay for them.
* At 10× scale the bottleneck is the one-off Python schedule build. Remedy: cache bonds by term-sheet hash, shard across processes, and port schedule generation to Rust behind the same interface.
* Vector memory is about 16 bytes per cash flow. Larger books run in chunks, since rows are independent.

## 8. AI Assistance Audit Log
Tools used: [list the AI tools used].

Flaws in AI output, diagnosed and fixed:
1. **Curve bootstrap:** the pillar was appended before its root solve, so the residual saw a duplicate time. Now it solves first, and an exact-reprice test covers it.
2. **Solver start:** the linear guess (ΣA/P − 1)/t gave 136% for a 29-year zero at 13.5%, forcing 27 bisection passes. The zero-equivalent guess solves 5× faster.
3. **Shrinkage:** a method-of-moments τ² gave weight 0.95 to per-bond estimates on homogeneous data, because one short bond had a huge standard error. DerSimonian-Laird fixed it.
4. **Tests:** a wrong stub date and an over-tight pull-to-par tolerance, both corrected after checking the dates by hand.
