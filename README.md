# High-Precision Bond Pricing Engine

Deterministic fixed-rate and zero-coupon bond pricing, yield-to-maturity root finding, and interest-rate risk CLI engine written in Python 3.12.

## Quickstart

### One-command run (Linux / macOS with `make`)

```sh
make run
```

This builds the Docker image (`python:3.12.9-slim`) and runs the CLI on `data/sample_bonds.csv`, printing the execution summary, the first 5 lines of `out/results.csv`, and all of `out/errors.csv`.

Other Make targets:
- `make test` — build Docker image and run the test suite (`python -m pytest -q`)
- `make bench` — build Docker image and run `scripts/benchmark.py --n 5000`
- `make local-run` — run locally without Docker (`PYTHONPATH=src python3 -m bondengine.cli ...`)
- `make local-test` — run `pytest -q` locally without Docker (`PYTHONPATH=src`)

### Raw Docker commands (Windows PowerShell / systems without `make`)

```powershell
docker build -t bondengine .
docker run --rm bondengine
docker run --rm bondengine python -m pytest -q
```

### Local Python execution (with `.venv`)

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m bondengine.cli --input data\sample_bonds.csv --output out\results.csv --errors out\errors.csv
.venv\Scripts\python.exe -m pytest -v
```

CLI flags: `--input` (required), `--output` (default `out/results.csv`), `--errors` (default `out/errors.csv`), `--workers` (default `1`).

## Architectural Execution Flow

1. **CLI Entry (`bondengine.cli`)**: Parses `--input`, `--output`, `--errors`, and `--workers`, then delegates to `process_file`.
2. **CSV Validation & Parsing (`bondengine.io`)**: `read_raw_csv_rows` validates the 13 required header columns; `parse_bond_row` parses strict `YYYY-MM-DD` dates, finite numeric values, boolean flags, defaults, and constructs a validated immutable `Bond` (`bondengine.bond`).
3. **Row Evaluation (`bondengine.batch`)**: `_evaluate_indexed_row` evaluates sequentially (`workers == 1`) or via ordered `multiprocessing.Pool.map` (`workers > 1`):
   - **Yield row**: Evaluates `risk_measures` (`bondengine.risk`) and `accrued_interest` (`bondengine.pricer`), deriving `dirty_price = rm.dirty_price` and `clean_price = dp - ai`.
   - **Price row**: Solves periodic yield via `yield_from_price` (`bondengine.solver`, Newton with Brent fallback and scale-aware `tol_eff`) before computing risk and accrued metrics.
   - **Fault isolation**: Any `Exception` becomes an `ErrorRow(row_number, bond_id, "<Type>: <msg>")` without stopping remaining rows.
4. **Deterministic Output (`bondengine.io`)**: `write_results_csv` and `write_errors_csv` emit LF-terminated UTF-8 CSVs in exact input order (`input_rows == priced_rows + error_rows`), and the CLI prints row counts, elapsed time, and `bonds/sec`.

## Input CSV Schema

Required header columns (13):

`bond_id,issue,maturity,coupon_rate,frequency,face_value,day_count,business_day_convention,end_of_month,settlement,yield,price,price_type`

| Column | Required | Format / Allowed Values | Default (if empty) |
|---|---|---|---|
| `bond_id` | Yes | Non-empty identifier string | — |
| `issue` | Yes | Strict ISO date `YYYY-MM-DD` (`issue < maturity`) | — |
| `maturity` | Yes | Strict ISO date `YYYY-MM-DD` | — |
| `coupon_rate` | Yes | Annual decimal rate (`0.06` = 6%, finite `>= 0`) | — |
| `frequency` | Yes | Integer payments per year (`1`, `2`, `4`, `12`) | — |
| `face_value` | Optional | Finite positive number (`> 0`) | `100` (`100.0`) |
| `day_count` | Optional | `30/360 US`, `30E/360`, `Actual/360`, `Actual/365 Fixed`, `Actual/Actual ISDA` | `30/360 US` |
| `business_day_convention` | Optional | `Unadjusted`, `Following`, `Modified Following` | `Unadjusted` |
| `end_of_month` | Optional | `true`/`false` (`1`/`0`, `yes`/`no`, case-insensitive) | `false` |
| `settlement` | Yes | Strict ISO date `YYYY-MM-DD` (`issue <= settlement <= maturity`) | — |
| `yield` | Either | Periodic decimal yield (`> -frequency`); leave empty if `price` supplied | — |
| `price` | Either | Positive finite price (`> 0`); leave empty if `yield` supplied | — |
| `price_type` | Optional | `dirty` or `clean` (applied when `price` is given; validated if present) | `dirty` |

Each row must supply **either** `yield` (prices the bond) **or** `price` (solves the yield). Supplying both, neither, or malformed/invalid values logs the row to the errors CSV without halting the batch.

## Output CSV Schemas

**Priced results (`out/results.csv`)**:

`bond_id,settlement,yield,dirty_price,clean_price,accrued_interest,macaulay_duration,modified_duration,convexity,dv01,yield_elasticity,solver_method`

- `solver_method` is `""` when priced from `yield`, or `"newton"` / `"brent"` when solved from `price`.
- Output row order matches input row order and uses LF (`\n`) line endings for byte-identical determinism across runs and `--workers` counts.

**Error log (`out/errors.csv`)**:

`row_number,bond_id,reason`

- `row_number` is the 1-based data row index (first row after the header is `1`).
- `reason` records `<ExceptionType>: <message>` so `input_rows == priced_rows + error_rows`.

## Repository Layout

- `src/bondengine/__init__.py` — Package initialization docstring.
- `src/bondengine/bond.py` — Immutable `Bond` dataclass with field validation and convention normalization.
- `src/bondengine/daycount.py` — Day-count and year-fraction calculations for all five supported conventions.
- `src/bondengine/business_days.py` — Weekend detection, passed-in holiday support, and date adjustment rules.
- `src/bondengine/schedule.py` — Backward coupon date and cash-flow schedule generation (`1, 2, 4, 12`, stubs, EOM, zero-coupon) plus `coupon_period_bounds`.
- `src/bondengine/pricer.py` — Ratio-method `accrued_interest`, periodic-compounding `dirty_price`, and `clean_price`.
- `src/bondengine/solver.py` — `yield_from_price` using Newton's method with Brent fallback and scale-aware tolerance.
- `src/bondengine/risk.py` — Dirty-price `risk_measures` (Macaulay/modified duration, convexity, DV01, yield elasticity) and second-order `estimate_price_change`.
- `src/bondengine/io.py` — Stdlib CSV reader/schema validator, strict row parsers, and deterministic LF writers.
- `src/bondengine/batch.py` — Order-preserving `process_rows` and `process_file` orchestrator with multiprocessing support.
- `src/bondengine/cli.py` — `argparse` CLI (`--input`, `--output`, `--errors`, `--workers`) and summary printer.
- `data/sample_bonds.csv` — 24 sample rows (20 varied valid bonds plus 4 malformed/invalid rows).
- `scripts/benchmark.py` — Deterministic synthetic benchmark, latency percentiles, and `cProfile` runner.
- `tests/` — 8 test modules covering unit tests, hand calculations, Hypothesis properties, fuzzing, determinism, and batch parity.

## Key Financial Conventions

- **`30/360 US`**: SIA/EOM rule (if `start` is the last day of February and `end` is the last day of February, `d2 = 30`; if `start` is the last day of February, `d1 = 30`; if `d2 = 31` and `d1 in {30, 31}`, `d2 = 30`; if `d1 = 31`, `d1 = 30`).
- **`Actual/Actual ISDA`**: Uses exact calendar days for period ratios and splits multi-year `year_fraction` spans across leap (`366`) and non-leap (`365`) years.
- **Compounding**: Periodic compounding at coupon frequency `f` (`1, 2, 4, 12`): `CF / (1 + y/f)^(w + k - 1)`.
- **Accrual and discounting dates**: Always computed from **unadjusted** coupon period bounds; `business_day_convention` adjusts payment dates only.
- **`end_of_month`**: Defaults to `false`; explicit `true` opts into month-end coupon rolling.

## Known Limitations

- Input CSVs do not accept a `holidays` column, so batch CLI runs evaluate with `holidays=frozenset()`.
- `30/360 US` day counts are not strictly additive across February end-of-month boundaries because `end = Feb 28/29` adjusts to `30` only when `start` is also the last day of February.
- When `w = 0` in the final period (e.g., settlement on the 30th before maturity on the 31st under `30/360`), price is constant with respect to yield and `yield_from_price` raises an error rather than returning an unidentifiable yield.
- Solver acceptance uses scale-aware `tol_eff = max(price_tol, 16 * eps * target_dirty)` because `1e-12` is smaller than one IEEE-754 float64 ULP on large face values.
- Multiprocessing (`--workers > 1`) incurs child-process spawn and pickling overhead, limiting speedup on medium batches.