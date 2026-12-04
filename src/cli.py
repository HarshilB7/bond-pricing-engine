"""One-command CLI runner for end-to-end bond pricing, elasticity, and benchmarking."""

from __future__ import annotations

import argparse
from datetime import date
from decimal import Decimal

from rich.console import Console
from rich.table import Table

from src.benchmarks import run_benchmark
from src.conventions import BusinessDayConvention, DayCountConvention, Frequency
from src.elasticity import DemandCurve, DemandModelType
from src.market_data import YieldCurve
from src.pricing import price_from_curve, price_from_yield, yield_to_maturity, z_spread
from src.schedule import AmortizationType, BondTermSheet, CouponType, StubType


def build_sample_portfolio() -> list[tuple[BondTermSheet, Decimal]]:
    """Construct a diverse 6-bond evaluation portfolio covering complex conventions."""
    return [
        (
            BondTermSheet(
                bond_id="CORP-FIXED-2031",
                issue_date=date(2024, 1, 15),
                maturity_date=date(2031, 1, 15),
                coupon_rate=Decimal("0.075"),
                coupon_type=CouponType.FIXED,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
            ),
            Decimal("0.0785"),
        ),
        (
            BondTermSheet(
                bond_id="GSEC-ZERO-2030",
                issue_date=date(2025, 3, 1),
                maturity_date=date(2030, 3, 1),
                coupon_type=CouponType.ZERO,
                frequency=Frequency.ZERO,
                day_count=DayCountConvention.ACT_365F,
            ),
            Decimal("0.0680"),
        ),
        (
            BondTermSheet(
                bond_id="NBFC-STEPUP-2029",
                issue_date=date(2024, 6, 15),
                maturity_date=date(2029, 6, 15),
                coupon_rate=Decimal("0.070"),
                coupon_type=CouponType.STEP_UP,
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.THIRTY_360_US,
                step_schedule={date(2027, 6, 15): Decimal("0.085")},
            ),
            Decimal("0.0810"),
        ),
        (
            BondTermSheet(
                bond_id="INFRA-AMORT-2029",
                issue_date=date(2025, 1, 1),
                maturity_date=date(2029, 1, 1),
                coupon_rate=Decimal("0.082"),
                coupon_type=CouponType.FIXED,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_360,
                amortization_type=AmortizationType.LINEAR,
            ),
            Decimal("0.0840"),
        ),
        (
            BondTermSheet(
                bond_id="BANK-FRN-2028",
                issue_date=date(2025, 4, 10),
                maturity_date=date(2028, 4, 10),
                coupon_rate=Decimal("0.0"),
                coupon_type=CouponType.FLOATING,
                frequency=Frequency.QUARTERLY,
                day_count=DayCountConvention.ACT_360,
                floating_spread=Decimal("0.0175"),
                floating_floor=Decimal("0.050"),
                floating_cap=Decimal("0.110"),
            ),
            Decimal("0.0640"),
        ),
        (
            BondTermSheet(
                bond_id="SHORT-STUB-2028",
                issue_date=date(2025, 2, 10),
                maturity_date=date(2028, 6, 15),
                coupon_rate=Decimal("0.0725"),
                coupon_type=CouponType.FIXED,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.THIRTY_E_360,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                stub_type=StubType.SHORT_FRONT,
            ),
            Decimal("0.0740"),
        ),
    ]


def run_end_to_end(bench_count: int = 10_000) -> None:
    """Execute end-to-end pricing, invariant checks, elasticity, and benchmarks."""
    console = Console()
    settlement = date(2026, 6, 15)
    ref_rate = Decimal("0.048")

    console.rule("[bold cyan]Yubi High-Precision Bond Pricing Engine[/bold cyan]")

    # 1. Portfolio Valuation & YTM Round-Trip Invariant
    table = Table(title=f"Sample Portfolio Valuation (Settlement: {settlement})")
    table.add_column("Bond ID", style="bold")
    table.add_column("Type")
    table.add_column("Day Count")
    table.add_column("Clean", justify="right")
    table.add_column("Accrued", justify="right")
    table.add_column("Dirty", justify="right")
    table.add_column("ModDur", justify="right")
    table.add_column("Conv", justify="right")
    table.add_column("DV01", justify="right")
    table.add_column("YTM Err", justify="right")

    for ts, ytm in build_sample_portfolio():
        res = price_from_yield(ts, settlement, ytm, reference_rate=ref_rate)
        solved_ytm = yield_to_maturity(ts, settlement, res.clean_price, reference_rate=ref_rate)
        ytm_err = abs(float(solved_ytm - ytm))
        table.add_row(
            ts.bond_id,
            ts.coupon_type.value,
            ts.day_count.value,
            f"{res.clean_price:.6f}",
            f"{res.accrued_interest:.6f}",
            f"{res.dirty_price:.6f}",
            f"{res.modified_duration:.4f}",
            f"{res.convexity:.4f}",
            f"{res.dv01:.6f}",
            f"{ytm_err:.2e}",
        )
    console.print(table)

    # 2. Curve Pricing & Z-Spread
    curve = YieldCurve(
        valuation_date=settlement,
        tenors_years=[0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0],
        zero_rates=[0.061, 0.063, 0.065, 0.067, 0.069, 0.071, 0.073],
    )
    corp_ts, _ = build_sample_portfolio()[0]
    curve_res = price_from_curve(corp_ts, settlement, curve, credit_spread_bps=95.0)
    solved_z = z_spread(corp_ts, settlement, curve, curve_res.clean_price)
    console.print(
        f"\n[bold]Curve Valuation ({corp_ts.bond_id} @ +95.0 bps):[/bold] "
        f"Clean={curve_res.clean_price:.6f}, EffDur={curve_res.modified_duration:.4f}, "
        f"Solved Z-Spread={solved_z:.4f} bps"
    )

    # 3. Price Elasticity of Demand Clearing Analysis
    demand = DemandCurve(
        model_type=DemandModelType.CONSTANT_ELASTICITY,
        scale=1.0e8,
        elasticity=-2.35,
    )
    clearing = demand.clearing_analysis(corp_ts, settlement, target_quantity=2_000.0)
    console.print(
        f"[bold]Primary Issuance Clearing ({corp_ts.bond_id}, Target Qty=2,000):[/bold] "
        f"Clearing Price={clearing.clearing_clean_price:.4f}, "
        f"Clearing YTM={clearing.clearing_ytm * 100:.4f}%, "
        f"Point Elasticity={clearing.point_elasticity:.3f} ({clearing.regime.value}), "
        f"Yield Semi-Elasticity={clearing.yield_semi_elasticity:.3f}"
    )

    # 4. Vectorized Throughput Benchmark
    console.print(f"\n[bold]Running {bench_count:,}-Bond Vectorized Benchmark...[/bold]")
    report = run_benchmark(count=bench_count)
    b_table = Table(title="Empirical Performance & Parity Benchmark")
    b_table.add_column("Metric", style="bold")
    b_table.add_column("Value", justify="right")
    b_table.add_row("Portfolio Size", f"{report.bond_count:,} bonds")
    b_table.add_row("Batch Compile Time", f"{report.batch_compile_ms:.2f} ms")
    b_table.add_row("Batch Price Time (p50)", f"{report.batch_price_ms:.2f} ms")
    b_table.add_row("Batch YTM Solve Time", f"{report.batch_ytm_ms:.2f} ms")
    b_table.add_row("Throughput", f"{report.batch_throughput_bonds_per_sec:,.0f} bonds/sec")
    b_table.add_row("Speedup vs Scalar Decimal", f"{report.speedup_vs_scalar:,.1f}x")
    b_table.add_row(
        "Latency per Bond (p50 / p95 / p99)",
        f"{report.p50_batch_us_per_bond:.3f} / {report.p95_batch_us_per_bond:.3f} / {report.p99_batch_us_per_bond:.3f} us",
    )
    b_table.add_row("Max Scalar-vs-Batch Parity Error", f"{report.max_parity_error:.2e}")
    console.print(b_table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Bond Pricing Engine CLI")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run end-to-end evaluation & benchmark")
    run_p.add_argument("--count", type=int, default=10_000, help="Benchmark portfolio size")

    bench_p = sub.add_parser("bench", help="Run throughput benchmark only")
    bench_p.add_argument("--count", type=int, default=50_000, help="Benchmark portfolio size")

    args = parser.parse_args()
    if args.command == "bench":
        report = run_benchmark(count=args.count)
        print(
            f"Count={report.bond_count} | p50={report.batch_price_ms:.2f}ms | "
            f"Throughput={report.batch_throughput_bonds_per_sec:,.0f} bonds/s | "
            f"ParityErr={report.max_parity_error:.2e}"
        )
    else:
        count = getattr(args, "count", 10_000)
        run_end_to_end(bench_count=count)


if __name__ == "__main__":
    main()
