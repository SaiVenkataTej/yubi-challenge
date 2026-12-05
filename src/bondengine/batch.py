"""Batch bond pricing and risk processor with deterministic parallel execution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import time

from bondengine.io import (
    ErrorRow,
    PricedRow,
    parse_bond_row,
    read_raw_csv_rows,
    write_errors_csv,
    write_results_csv,
)
from bondengine.pricer import accrued_interest
from bondengine.risk import risk_measures
from bondengine.solver import yield_from_price


@dataclass(frozen=True)
class BatchResult:
    """In-memory batch valuation outputs split into priced rows and error rows; e.g. BatchResult(total_rows=24, priced_rows=(...), error_rows=(...))."""

    total_rows: int
    priced_rows: tuple[PricedRow, ...]
    error_rows: tuple[ErrorRow, ...]


@dataclass(frozen=True)
class BatchSummary:
    """Summary statistics and output file paths produced by process_file; e.g. BatchSummary(24, 20, 4, 0.05, 480.0, Path('out/results.csv'), Path('out/errors.csv'))."""

    total_rows: int
    priced_count: int
    error_count: int
    elapsed_seconds: float
    bonds_per_second: float
    output_path: Path
    errors_path: Path


def _validate_workers(workers: int) -> None:
    """Validate worker process count is a positive integer; e.g. _validate_workers(1)."""
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(f"workers must be int, got {type(workers).__name__}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")


def _extract_bond_id(raw: Mapping[str | None, str | None]) -> str:
    """Extract best-effort stripped bond_id for error reporting; e.g. _extract_bond_id({'bond_id': ' B1 '}) -> 'B1'."""
    value = raw.get("bond_id")
    if isinstance(value, str):
        return value.strip()
    return ""


def _evaluate_indexed_row(item: tuple[int, Mapping[str | None, str | None]]) -> PricedRow | ErrorRow:
    """Parse, validate, and price or solve yield for one indexed CSV row; e.g. _evaluate_indexed_row((1, row_dict))."""
    row_number, raw = item
    bond_id = _extract_bond_id(raw)
    try:
        parsed = parse_bond_row(row_number, raw)
        bond_id = parsed.bond_id
        if parsed.yield_ is not None:
            y = parsed.yield_
            solver_method = ""
        else:
            if parsed.price is None:
                raise ValueError("Row must supply either yield or price")
            solved = yield_from_price(
                parsed.bond,
                parsed.settlement,
                parsed.price,
                price_type=parsed.price_type,
            )
            y = solved.yield_
            solver_method = solved.method

        rm = risk_measures(parsed.bond, parsed.settlement, y)
        ai = accrued_interest(parsed.bond, parsed.settlement)
        dp = rm.dirty_price
        cp = dp - ai

        return PricedRow(
            bond_id=bond_id,
            settlement=parsed.settlement,
            yield_=y,
            dirty_price=dp,
            clean_price=cp,
            accrued_interest=ai,
            macaulay_duration=rm.macaulay_duration,
            modified_duration=rm.modified_duration,
            convexity=rm.convexity,
            dv01=rm.dv01,
            yield_elasticity=rm.yield_elasticity,
            solver_method=solver_method,
        )
    except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
        return ErrorRow(row_number=row_number, bond_id=bond_id, reason=str(exc))


def process_rows(
    rows: Iterable[Mapping[str | None, str | None]],
    workers: int = 1,
) -> BatchResult:
    """Process an iterable of raw CSV row dicts preserving deterministic input order; e.g. process_rows(raw_rows, workers=1)."""
    _validate_workers(workers)
    indexed_rows: list[tuple[int, dict[str | None, str | None]]] = [
        (idx, dict(row)) for idx, row in enumerate(rows, start=1)
    ]
    if not indexed_rows:
        return BatchResult(total_rows=0, priced_rows=(), error_rows=())

    if workers == 1 or len(indexed_rows) == 1:
        outcomes = [_evaluate_indexed_row(item) for item in indexed_rows]
    else:
        with multiprocessing.Pool(processes=workers) as pool:
            outcomes = pool.map(_evaluate_indexed_row, indexed_rows)

    priced: list[PricedRow] = []
    errors: list[ErrorRow] = []
    for outcome in outcomes:
        if isinstance(outcome, PricedRow):
            priced.append(outcome)
        else:
            errors.append(outcome)

    return BatchResult(
        total_rows=len(indexed_rows),
        priced_rows=tuple(priced),
        error_rows=tuple(errors),
    )


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    errors_path: str | Path,
    workers: int = 1,
) -> BatchSummary:
    """Read input CSV, price all rows, write deterministic results and errors CSVs; e.g. process_file('data/sample_bonds.csv', 'out/results.csv', 'out/errors.csv')."""
    _validate_workers(workers)
    started = time.perf_counter()
    raw_rows = read_raw_csv_rows(input_path)
    result = process_rows(raw_rows, workers=workers)
    out_path = Path(output_path)
    err_path = Path(errors_path)
    write_results_csv(out_path, result.priced_rows)
    write_errors_csv(err_path, result.error_rows)
    elapsed = time.perf_counter() - started
    bonds_per_sec = (result.total_rows / elapsed) if elapsed > 0 and result.total_rows > 0 else 0.0
    return BatchSummary(
        total_rows=result.total_rows,
        priced_count=len(result.priced_rows),
        error_count=len(result.error_rows),
        elapsed_seconds=elapsed,
        bonds_per_second=bonds_per_sec,
        output_path=out_path,
        errors_path=err_path,
    )
