Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Somavarapu Sai Venkata Teja
Institution & Roll Identifier: VIT-AP | 23BCE8409
GitHub Repository Link: https://github.com/SaiVenkataTej/yubi-challenge
Target Commit Hash: db647f780da04282b93c61174f6652160152521f

Code frozen at this commit; the submitted commit differs only by this line.

## 1. Problem Definition

Price fixed-rate and zero-coupon bonds, solve yields from dirty or clean prices, compute interest-rate risk metrics, and process CSV bond portfolios deterministically via CLI, isolating invalid or unsolvable rows without halting execution.

## 2. Solution Approach with usecase

User CSV workflow (`yield` or `price` per row):
1. Validate required headers and parse `YYYY-MM-DD` dates, finite numbers, and empty optional defaults (`face=100`, `30/360 US`, `Unadjusted`, `end_of_month=False`, `dirty`).
2. Construct validated immutable `Bond` specs.
3. Price from `yield` directly or solve `yield` from `price` first, then compute risk and accrued interest.
4. Write deterministic LF `results.csv`, `errors.csv`, and run summary.

Trade-offs: `float64` over `Decimal` prioritizes throughput; Newton+Brent combines quadratic local speed with guaranteed root bracketing; `Pool.map` guarantees input-order determinism; unadjusted period bounds isolate accrual from payment-date shifts.

## 3. User Interface Design

CLI only (`python -m bondengine.cli --input <csv> [--output <csv>] [--errors <csv>] [--workers N]`):

```text
$ python -m bondengine.cli --input data/sample_bonds.csv --output out/results.csv --errors out/errors.csv
Rows read:   24
Priced:      20
Errors:      4
Elapsed:     0.0060s
Throughput:  4015.05 bonds/sec
Results CSV: out/results.csv
Errors CSV:  out/errors.csv
```

## 4. System Architecture & Technical Approach

Periodic compounding at coupon frequency `f in {1,2,4,12}` on unadjusted period bounds:
- Price: `P(y) = sum CF*(1+y/f)^-(w+k-1)`, `w=days(settlement,next_coupon)/days(period_start,next_coupon)`.
- Accrued (ratio method): `period_coupon*days(accrual_start,settlement)/days(period_start,next_coupon)` (`issue` in short first stubs).
- Solver: Newton (`<=30` iterations) with Brent fallback on `[low>-f,high]` (widening `high`), `tol_eff=max(price_tol,16*eps*target_dirty)`.
- Risk (dirty price): Macaulay duration `(1/P)*sum((t/f)*PV)`, modified `D_mac/(1+y/f)`, convexity `(1/P)*sum(CF*t*(t+1)/(f^2*(1+y/f)^(t+2)))`, `dv01=D_mod*P*0.0001`. "Price elasticity" is interpreted as sensitivity to yield: `yield_elasticity=modified_duration*yield`.
- Primitives: frozen dataclasses (`Bond`, `YieldResult`, `RiskMeasures`), stdlib `csv`/`datetime`, and `float64` scalars avoid allocation and `Decimal` overhead while isolating row state across `Pool.map`.

## 5. Invariants, Concurrency & Edge Conditions

Invariants (86 tests pass locally and inside Docker):
- Par `30/360 US` bond on regular coupon dates (`coupon_rate==yield`): clean price `100` within `1e-9`.
- Price strictly falls as yield rises; round-trip `yield(price(y))` recovers `y` within `1e-10`.
- `input rows == priced + errors`; batch matches direct calls (`dirty_price`, `clean_price`, `accrued_interest`, `risk_measures`, `yield_from_price`) with exact `==` parity and stays byte-identical across runs and `--workers` counts (`Pool.map` ordered).

Edge cases tested: leap-day (`2024-02-29`), month-end, stub period, yield `-0.01`, `40`-year maturity, `1` day before maturity, face `1e7` (yield and price), fuzzed malformed/unicode/`nan` rows, monkeypatched `KeyError`.

## 6. Empirical Benchmarks & Performance Metrics

Environment: Python `3.12.9`, NumPy `2.5.5`, `Windows-11-10.0.26300`, 16 logical CPUs (`Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`), single machine.
- `scripts/benchmark.py --n 100000 --seed 42` (`workers=1`): Run 1: `50.51s`, `1,979.71 bonds/s`, `p50 0.2657ms`, `p95 1.6777ms`, `p99 3.9586ms`, `0` errors; Run 2: `50.69s`, `1,972.93 bonds/s`, `p50 0.2769ms`, `p95 1.6462ms`, `p99 3.3712ms`, `0` errors. `N=100,000` throughput (`~1,975/s`) trailed `N=5,000` (`~3,560/s`); cause not isolated.
- `cProfile` (`N=5,000`): before `2.55s` (`1,960 bonds/s`); hotspots `_subtract_months`, `weekday`, `monthrange`, `normalize_business_day_convention`, `_backward_coupon_grid`; after removing duplicate batch pricing calls: `1.40s` (`3,563 bonds/s`, `~1.8x`), preserving `==` parity.
- `--workers 4` (`N=5,000`): `~4,700 bonds/s` vs `3,563` (`~1.3x`); startup/pickling dominate.
- `docker run --rm bondengine` on the 24-row sample took 4.04 s including container start (image pre-built); cold `docker build` took 48 s. Limit: 3 minutes.

## 7. Trade-Off Analysis & Scalability Limits

`float64` trades arbitrary decimal exactness for speed over `Decimal`. Schedule regeneration per call is the main bottleneck. For 10x scale: cache schedules per bond terms, vectorize discounting with NumPy, and shard batches across processes with larger chunks to amortize pool overhead. Known limits: `30/360 US` is non-additive across February EOM; `w=0` constant price causes solver rejection; scale-aware `tol_eff` on large faces; no `holidays` CSV column.

## 8. AI Assistance Audit Log

Tools used: Google Antigravity agent (Gemini 4 Hydrogen), plus Claude as a review assistant.
1. M1: agent merged "30/360 Bond Basis" with "30/360 US" (February EOM), conflating two variants; I found it in the assumptions list and removed those aliases.
2. M1: partial edit left duplicate loop and truncated block (`IndentationError`); I found it via `pytest` and repaired it.
3. M2: agent defaulted `end_of_month=True`, moving 30th coupons to 31st; caught in review, I switched default to `False` with a hand-derived test (30 Oct vs 31 Oct).
4. M3: agent's hand-derived accrued (1.5) used 90 days instead of 88 (`30/360 US`, 30 Nov to 28 Feb); code was right, I fixed the test arithmetic.
5. M6/M7: fixed `1e-12` tolerance failed large faces (1 float64 step at `12,042` is `1.8e-12`); I added scale-aware tolerance and updated the stale test assertion.
6. M6: batch caught four exceptions only; I widened to `Exception` with a monkeypatched `KeyError` test.
7. M7: my review prompt demanded `(dirty-accrued)+accrued==dirty` exact equality, holding only on fixed samples; I relaxed it to a few-float-steps tolerance.
