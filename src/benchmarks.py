"""Quantitative throughput, latency percentile, and scalar-vs-batch parity benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np

from src.conventions import DayCountConvention, Frequency
from src.pricing import BatchBondPricer, price_from_yield
from src.schedule import BondTermSheet, CouponType


@dataclass(frozen=True)
class BenchmarkReport:
    """Measured latency and throughput metrics."""

    bond_count: int
    scalar_ms: float
    batch_compile_ms: float
    batch_price_ms: float
    batch_ytm_ms: float
    batch_throughput_bonds_per_sec: float
    speedup_vs_scalar: float
    p50_batch_us_per_bond: float
    p95_batch_us_per_bond: float
    p99_batch_us_per_bond: float
    max_parity_error: float


def generate_synthetic_portfolio(count: int, seed: int = 42) -> tuple[list[BondTermSheet], np.ndarray]:
    """Generate a deterministic heterogeneous portfolio of `count` bonds."""
    rng = np.random.default_rng(seed)
    maturities = [
        date(2028, 6, 15),
        date(2030, 12, 15),
        date(2033, 3, 15),
        date(2036, 9, 15),
        date(2040, 6, 15),
    ]
    day_counts = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
    ]
    freqs = [Frequency.SEMI_ANNUAL, Frequency.ANNUAL, Frequency.QUARTERLY]

    bonds: list[BondTermSheet] = []
    coupons = rng.uniform(0.03, 0.11, size=count)
    yields = rng.uniform(0.025, 0.12, size=count)

    for i in range(count):
        bonds.append(
            BondTermSheet(
                bond_id=f"YUBI-BENCH-{i:06d}",
                issue_date=date(2025, 1, 15),
                maturity_date=maturities[i % len(maturities)],
                notional=Decimal("100.0"),
                coupon_rate=Decimal(f"{coupons[i]:.6f}"),
                coupon_type=CouponType.FIXED,
                frequency=freqs[i % len(freqs)],
                day_count=day_counts[i % len(day_counts)],
            )
        )
    return bonds, yields


def run_benchmark(count: int = 10_000, scalar_sample: int = 200) -> BenchmarkReport:
    """Run deterministic pricing, YTM, and latency percentile benchmarks."""
    settlement = date(2026, 6, 15)
    bonds, yields = generate_synthetic_portfolio(count)

    # 1. Scalar Decimal benchmark on `scalar_sample` bonds
    t0 = time.perf_counter()
    scalar_prices = [
        float(price_from_yield(bonds[i], settlement, Decimal(f"{yields[i]:.10f}")).clean_price)
        for i in range(min(scalar_sample, count))
    ]
    t1 = time.perf_counter()
    scalar_per_bond_ms = ((t1 - t0) * 1000.0) / max(1, min(scalar_sample, count))
    est_scalar_total_ms = scalar_per_bond_ms * count

    # 2. Batch compile
    t2 = time.perf_counter()
    pricer = BatchBondPricer.from_term_sheets(bonds, settlement)
    t3 = time.perf_counter()
    compile_ms = (t3 - t2) * 1000.0

    # 3. Repeated batch pricing runs for p50/p95/p99 latency
    run_times_ms: list[float] = []
    out = None
    for _ in range(15):
        ts = time.perf_counter()
        out = pricer.price_from_yields(yields)
        te = time.perf_counter()
        run_times_ms.append((te - ts) * 1000.0)

    assert out is not None
    p50_ms = float(np.percentile(run_times_ms, 50))
    p95_ms = float(np.percentile(run_times_ms, 95))
    p99_ms = float(np.percentile(run_times_ms, 99))

    # 4. Batch YTM solver
    t4 = time.perf_counter()
    _ = pricer.yield_to_maturity(out.clean_prices)
    t5 = time.perf_counter()
    ytm_ms = (t5 - t4) * 1000.0

    # 5. Scalar vs Batch parity
    max_err = max(
        abs(scalar_prices[i] - float(out.clean_prices[i]))
        for i in range(len(scalar_prices))
    )

    throughput = (count / (p50_ms / 1000.0)) if p50_ms > 0 else float("inf")
    speedup = (est_scalar_total_ms / p50_ms) if p50_ms > 0 else float("inf")

    return BenchmarkReport(
        bond_count=count,
        scalar_ms=est_scalar_total_ms,
        batch_compile_ms=compile_ms,
        batch_price_ms=p50_ms,
        batch_ytm_ms=ytm_ms,
        batch_throughput_bonds_per_sec=throughput,
        speedup_vs_scalar=speedup,
        p50_batch_us_per_bond=(p50_ms * 1000.0) / count,
        p95_batch_us_per_bond=(p95_ms * 1000.0) / count,
        p99_batch_us_per_bond=(p99_ms * 1000.0) / count,
        max_parity_error=max_err,
    )
