"""CSV input parsing, schema validation, and deterministic CSV output."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import datetime
import math
from pathlib import Path
import re

from bondengine.bond import Bond

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

INPUT_COLUMNS: tuple[str, ...] = (
    "bond_id",
    "issue",
    "maturity",
    "coupon_rate",
    "frequency",
    "face_value",
    "day_count",
    "business_day_convention",
    "end_of_month",
    "settlement",
    "yield",
    "price",
    "price_type",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "bond_id",
    "settlement",
    "yield",
    "dirty_price",
    "clean_price",
    "accrued_interest",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "yield_elasticity",
    "solver_method",
)

ERROR_COLUMNS: tuple[str, ...] = (
    "row_number",
    "bond_id",
    "reason",
)

DEFAULT_FACE_VALUE: float = 100.0
DEFAULT_DAY_COUNT: str = "30/360 US"
DEFAULT_BUSINESS_DAY_CONVENTION: str = "Unadjusted"
DEFAULT_END_OF_MONTH: bool = False
DEFAULT_PRICE_TYPE: str = "dirty"


@dataclass(frozen=True)
class BondInputRow:
    """Validated bond row parsed from CSV input; e.g. BondInputRow(1, 'B1', bond, settlement, yield_=0.06, price=None, price_type='dirty')."""

    row_number: int
    bond_id: str
    bond: Bond
    settlement: datetime.date
    yield_: float | None
    price: float | None
    price_type: str


@dataclass(frozen=True)
class PricedRow:
    """Computed valuation and risk outputs for one valid CSV row; e.g. PricedRow('B1', date(2025, 1, 15), 0.06, 100.0, 100.0, 0.0, ...)."""

    bond_id: str
    settlement: datetime.date
    yield_: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float
    solver_method: str


@dataclass(frozen=True)
class ErrorRow:
    """Recorded failure for an invalid input row; e.g. ErrorRow(21, 'BAD1', 'Unknown day-count convention ...')."""

    row_number: int
    bond_id: str
    reason: str


def _parse_iso_date(raw: str, field_name: str) -> datetime.date:
    """Parse strict YYYY-MM-DD ISO date string; e.g. _parse_iso_date('2025-01-15', 'issue') -> date(2025, 1, 15)."""
    text = raw.strip()
    if not _ISO_DATE_RE.match(text):
        raise ValueError(f"{field_name} must be YYYY-MM-DD ISO date, got {raw!r}")
    try:
        return datetime.date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} date {raw!r}: {exc}") from exc


def _parse_finite_float(raw: str, field_name: str) -> float:
    """Parse a finite floating-point decimal string; e.g. _parse_finite_float('0.06', 'coupon_rate') -> 0.06."""
    text = raw.strip()
    if not text:
        raise ValueError(f"{field_name} is required and cannot be empty")
    if "_" in text:
        raise ValueError(f"Invalid numeric literal for {field_name}: {raw!r}")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {field_name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {raw!r}")
    return value


def _parse_int(raw: str, field_name: str) -> int:
    """Parse an integer string cleanly; e.g. _parse_int('2', 'frequency') -> 2."""
    text = raw.strip()
    if not text:
        raise ValueError(f"{field_name} is required and cannot be empty")
    if "_" in text:
        raise ValueError(f"Invalid integer literal for {field_name}: {raw!r}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {field_name}: {raw!r}") from exc


def _parse_bool_flag(raw: str, field_name: str, default: bool) -> bool:
    """Parse an optional boolean CSV field (empty -> default); e.g. _parse_bool_flag('true', 'end_of_month', False) -> True."""
    text = raw.strip().lower()
    if not text:
        return default
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"{field_name} must be true/false (or 1/0, yes/no), got {raw!r}")


def _parse_price_type(raw: str) -> str:
    """Parse optional price_type ('dirty' or 'clean', empty -> 'dirty'); e.g. _parse_price_type('') -> 'dirty'."""
    text = raw.strip().lower()
    if not text:
        return DEFAULT_PRICE_TYPE
    if text in ("dirty", "clean"):
        return text
    raise ValueError(f"price_type must be 'dirty' or 'clean', got {raw!r}")


def _validate_raw_row_shape(raw: Mapping[str | None, str | None]) -> None:
    """Ensure CSV row contains no missing or extra unaligned columns; e.g. _validate_raw_row_shape({'bond_id': 'B1', ...})."""
    if None in raw:
        raise ValueError("Row has extra columns beyond CSV header")
    for col in INPUT_COLUMNS:
        if col not in raw or raw[col] is None:
            raise ValueError(f"Row is missing column value for {col!r}")


def parse_bond_row(row_number: int, raw: Mapping[str | None, str | None]) -> BondInputRow:
    """Parse and validate one CSV row dictionary into a BondInputRow; e.g. parse_bond_row(1, row_dict)."""
    _validate_raw_row_shape(raw)

    bond_id = (raw["bond_id"] or "").strip()
    if not bond_id:
        raise ValueError("bond_id is required and cannot be empty")

    issue = _parse_iso_date(raw["issue"] or "", "issue")
    maturity = _parse_iso_date(raw["maturity"] or "", "maturity")
    settlement = _parse_iso_date(raw["settlement"] or "", "settlement")
    coupon_rate = _parse_finite_float(raw["coupon_rate"] or "", "coupon_rate")
    frequency = _parse_int(raw["frequency"] or "", "frequency")

    face_raw = (raw["face_value"] or "").strip()
    face_value = DEFAULT_FACE_VALUE if not face_raw else _parse_finite_float(face_raw, "face_value")

    dc_raw = (raw["day_count"] or "").strip()
    day_count_convention = DEFAULT_DAY_COUNT if not dc_raw else dc_raw

    bdc_raw = (raw["business_day_convention"] or "").strip()
    business_day_convention = DEFAULT_BUSINESS_DAY_CONVENTION if not bdc_raw else bdc_raw

    end_of_month = _parse_bool_flag(raw["end_of_month"] or "", "end_of_month", DEFAULT_END_OF_MONTH)
    price_type = _parse_price_type(raw["price_type"] or "")

    yield_raw = (raw["yield"] or "").strip()
    price_raw = (raw["price"] or "").strip()
    has_yield = bool(yield_raw)
    has_price = bool(price_raw)
    if has_yield and has_price:
        raise ValueError("Row must supply either yield or price, not both")
    if not has_yield and not has_price:
        raise ValueError("Row must supply either yield or price")

    yield_val = _parse_finite_float(yield_raw, "yield") if has_yield else None
    price_val = _parse_finite_float(price_raw, "price") if has_price else None

    bond = Bond(
        issue=issue,
        maturity=maturity,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=face_value,
        day_count_convention=day_count_convention,
        end_of_month=end_of_month,
        business_day_convention=business_day_convention,
    )

    return BondInputRow(
        row_number=row_number,
        bond_id=bond_id,
        bond=bond,
        settlement=settlement,
        yield_=yield_val,
        price=price_val,
        price_type=price_type,
    )


def read_raw_csv_rows(input_path: str | Path) -> list[dict[str | None, str | None]]:
    """Read input CSV, validate required header columns, and return raw row dicts; e.g. read_raw_csv_rows('data/sample_bonds.csv')."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV {path} is empty and missing required header row")

        seen: set[str] = set()
        duplicates: list[str] = []
        for col in reader.fieldnames:
            if col in seen:
                duplicates.append(col)
            seen.add(col)
        if duplicates:
            raise ValueError(f"Duplicate CSV header column(s): {', '.join(duplicates)}")

        missing = [col for col in INPUT_COLUMNS if col not in seen]
        if missing:
            raise ValueError(f"Missing required CSV column(s): {', '.join(missing)}")

        return list(reader)


def _format_float(value: float) -> str:
    """Format a finite float deterministically with full IEEE-754 round-trip precision; e.g. _format_float(-0.0) -> '0.0'."""
    normalized = 0.0 if value == 0.0 else float(value)
    return repr(normalized)


def write_results_csv(output_path: str | Path, rows: Sequence[PricedRow]) -> None:
    """Write priced bond rows deterministically to CSV with LF line endings; e.g. write_results_csv('out/results.csv', rows)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for row in rows:
            writer.writerow(
                (
                    row.bond_id,
                    row.settlement.isoformat(),
                    _format_float(row.yield_),
                    _format_float(row.dirty_price),
                    _format_float(row.clean_price),
                    _format_float(row.accrued_interest),
                    _format_float(row.macaulay_duration),
                    _format_float(row.modified_duration),
                    _format_float(row.convexity),
                    _format_float(row.dv01),
                    _format_float(row.yield_elasticity),
                    row.solver_method,
                )
            )


def write_errors_csv(errors_path: str | Path, errors: Sequence[ErrorRow]) -> None:
    """Write row-level error records deterministically to CSV with LF line endings; e.g. write_errors_csv('out/errors.csv', errors)."""
    path = Path(errors_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(ERROR_COLUMNS)
        for err in errors:
            writer.writerow((str(err.row_number), err.bond_id, err.reason))
