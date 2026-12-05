"""Reproducible batch bond pricing benchmark and profiler."""

from __future__ import annotations

import argparse
import calendar
import cProfile
import datetime
import os
from pathlib import Path
import platform
import pstats
import random
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bondengine.batch import _evaluate_indexed_row, process_rows
from bondengine.bond import Bond
from bondengine.io import ErrorRow
from bondengine.pricer import clean_price, dirty_price

DAY_COUNT_CHOICES: tuple[str, ...] = (
    "30/360 US",
    "30E/360",
    "Actual/360",
    "Actual/365 Fixed",
    "Actual/Actual ISDA",
)
FREQUENCY_CHOICES: tuple[int, ...] = (1, 2, 4, 12)
BDC_CHOICES: tuple[str, ...] = ("Unadjusted", "Following", "Modified Following")


def _safe_date(year: int, month: int, day: int) -> datetime.date:
    """Clamp day to valid calendar day in year/month; e.g. _safe_date(2025, 2, 29) -> date(2025, 2, 28)."""
    last_day = calendar.monthrange(year, month)[1]
    return datetime.date(year, month, min(day, last_day))


def generate_valid_rows(n: int, seed: int = 42) -> list[dict[str, str]]:
    """Generate n deterministic valid CSV-shaped bond rows using random.Random(seed); e.g. rows = generate_valid_rows(100, seed=42)."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for idx in range(1, n + 1):
        issue_year = rng.randint(2018, 2025)
        issue_month = rng.randint(1, 12)
        issue_day = rng.choice((1, 10, 15, 20, 28, 30, 31))
        issue = _safe_date(issue_year, issue_month, issue_day)
        tenor_years = rng.randint(1, 6)
        maturity = _safe_date(issue.year + tenor_years, issue.month, issue.day)

        total_days = (maturity - issue).days
        max_offset = max(total_days - 30, 0)
        settle_offset = rng.randint(0, max_offset)
        settlement = issue + datetime.timedelta(days=settle_offset)

        is_zero = rng.random() < 0.1
        coupon_rate = 0.0 if is_zero else round(rng.uniform(0.01, 0.09), 4)
        frequency = rng.choice(FREQUENCY_CHOICES)
        day_count = rng.choice(DAY_COUNT_CHOICES)
        bdc = rng.choice(BDC_CHOICES)
        use_eom = rng.random() < 0.2
        eom = "true" if use_eom else "false"

        if rng.random() < 0.5:
            face_value = rng.choice(("100", "1000"))
            y_val = f"{rng.uniform(-0.005, 0.10):.6f}"
            p_val = ""
            p_type = ""
        else:
            face_value = "100"
            y_target = rng.uniform(0.005, 0.09)
            bond = Bond(
                issue=issue,
                maturity=maturity,
                coupon_rate=coupon_rate,
                frequency=frequency,
                face_value=100.0,
                day_count_convention=day_count,
                end_of_month=use_eom,
                business_day_convention=bdc,
            )
            p_type = rng.choice(("dirty", "clean"))
            quote = clean_price(bond, settlement, y_target) if p_type == "clean" else dirty_price(bond, settlement, y_target)
            y_val = ""
            p_val = f"{round(quote, 4):.4f}"

        rows.append(
            {
                "bond_id": f"BENCH_{idx:06d}",
                "issue": issue.isoformat(),
                "maturity": maturity.isoformat(),
                "coupon_rate": f"{coupon_rate:.4f}",
                "frequency": str(frequency),
                "face_value": face_value,
                "day_count": day_count,
                "business_day_convention": bdc,
                "end_of_month": eom,
                "settlement": settlement.isoformat(),
                "yield": y_val,
                "price": p_val,
                "price_type": p_type,
            }
        )
    return rows


def print_environment() -> None:
    """Print runtime hardware and software environment metadata; e.g. print_environment()."""
    print(f"Python:     {platform.python_version()} ({sys.executable})")
    print(f"NumPy:      {np.__version__}")
    print(f"Platform:   {platform.platform()}")
    print(f"CPU count:  {os.cpu_count()}")
    print(f"Processor:  {platform.processor()}")


def run_benchmark(n: int, seed: int, workers: int, profile: bool) -> int:
    """Execute benchmark on n synthetic valid bonds and print latency/throughput stats; e.g. run_benchmark(5000, 42, 1, False)."""
    print_environment()
    rows = generate_valid_rows(n, seed=seed)

    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        result = process_rows(rows, workers=workers)
        profiler.disable()
        print(f"\nProfiled N={n}, workers={workers}: priced={len(result.priced_rows)}, errors={len(result.error_rows)}")
        print("\n--- cProfile top 15 by tottime ---")
        pstats.Stats(profiler).sort_stats("tottime").print_stats(15)
        print("\n--- cProfile top 15 by cumtime ---")
        pstats.Stats(profiler).sort_stats("cumtime").print_stats(15)
        if result.error_rows:
            return 1
        return 0

    if workers == 1:
        indexed = [(idx, dict(row)) for idx, row in enumerate(rows, start=1)]
        latencies_ns: list[int] = []
        errors: list[ErrorRow] = []
        t0 = time.perf_counter_ns()
        for item in indexed:
            s0 = time.perf_counter_ns()
            outcome = _evaluate_indexed_row(item)
            s1 = time.perf_counter_ns()
            latencies_ns.append(s1 - s0)
            if isinstance(outcome, ErrorRow):
                errors.append(outcome)
        t1 = time.perf_counter_ns()
        total_sec = (t1 - t0) / 1e9
        bonds_per_sec = n / total_sec if total_sec > 0 else 0.0
        p50_ms, p95_ms, p99_ms = np.percentile(np.array(latencies_ns, dtype=np.float64) / 1e6, [50, 95, 99])
        print(f"N={n}, seed={seed}, workers={workers}")
        print(f"Total time: {total_sec:.4f}s")
        print(f"Throughput: {bonds_per_sec:.2f} bonds/sec")
        print(f"Latency p50: {p50_ms:.4f} ms | p95: {p95_ms:.4f} ms | p99: {p99_ms:.4f} ms")
        print(f"Errors:     {len(errors)}")
        return 1 if errors else 0

    t0 = time.perf_counter_ns()
    result = process_rows(rows, workers=workers)
    t1 = time.perf_counter_ns()
    total_sec = (t1 - t0) / 1e9
    bonds_per_sec = n / total_sec if total_sec > 0 else 0.0
    print(f"N={n}, seed={seed}, workers={workers}")
    print(f"Total time: {total_sec:.4f}s")
    print(f"Throughput: {bonds_per_sec:.2f} bonds/sec")
    print(f"Priced:     {len(result.priced_rows)} | Errors: {len(result.error_rows)}")
    return 1 if result.error_rows else 0


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for benchmark CLI; e.g. parser = build_parser()."""
    parser = argparse.ArgumentParser(description="Benchmark batch bond pricing engine.")
    parser.add_argument("--n", type=int, default=5000, help="Number of synthetic valid bonds (default: 5000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--workers", type=int, default=1, help="Worker process count (default: 1).")
    parser.add_argument("--profile", action="store_true", help="Run cProfile on process_rows and print top hotspots.")
    return parser


def main() -> int:
    """Parse arguments and run benchmark; e.g. raise SystemExit(main())."""
    args = build_parser().parse_args()
    return run_benchmark(n=args.n, seed=args.seed, workers=args.workers, profile=args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
