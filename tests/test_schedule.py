"""Unit and edge-case tests for term-sheet validation and cash-flow schedule generation."""

from datetime import date
from decimal import Decimal
import unittest

from src.conventions import DayCountConvention, Frequency
from src.schedule import (
    AmortizationType,
    BondTermSheet,
    CouponType,
    StubType,
    generate_cash_flows,
)


class TestScheduleGeneration(unittest.TestCase):
    def test_principal_conservation_across_amortization_types(self) -> None:
        for amort_type in (AmortizationType.BULLET, AmortizationType.LINEAR):
            ts = BondTermSheet(
                bond_id=f"AMORT-{amort_type.value}",
                issue_date=date(2025, 1, 15),
                maturity_date=date(2028, 1, 15),
                notional=Decimal("1000.0"),
                coupon_rate=Decimal("0.08"),
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.THIRTY_360_US,
                amortization_type=amort_type,
            )
            flows = generate_cash_flows(ts)
            total_principal = sum(cf.principal_amount for cf in flows)
            self.assertEqual(total_principal, ts.notional)
            self.assertEqual(flows[-1].remaining_notional, Decimal("0"))

    def test_step_up_coupon_schedule(self) -> None:
        ts = BondTermSheet(
            bond_id="STEP-UP-TEST",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2028, 1, 1),
            coupon_rate=Decimal("0.06"),
            coupon_type=CouponType.STEP_UP,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            step_schedule={date(2027, 1, 1): Decimal("0.09")},
        )
        flows = generate_cash_flows(ts)
        self.assertEqual(len(flows), 3)
        self.assertEqual(flows[0].coupon_rate, Decimal("0.06"))
        self.assertEqual(flows[1].coupon_rate, Decimal("0.06"))
        self.assertEqual(flows[2].coupon_rate, Decimal("0.09"))

    def test_floating_rate_floor_and_cap(self) -> None:
        ts = BondTermSheet(
            bond_id="FRN-FLOOR-CAP",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_type=CouponType.FLOATING,
            frequency=Frequency.ANNUAL,
            floating_spread=Decimal("0.02"),
            floating_floor=Decimal("0.05"),
            floating_cap=Decimal("0.09"),
        )
        flows_low = generate_cash_flows(ts, reference_rate=Decimal("0.01"))
        self.assertEqual(flows_low[0].coupon_rate, Decimal("0.05"))  # floored

        flows_high = generate_cash_flows(ts, reference_rate=Decimal("0.10"))
        self.assertEqual(flows_high[0].coupon_rate, Decimal("0.09"))  # capped

    def test_short_vs_long_front_stub(self) -> None:
        short_ts = BondTermSheet(
            bond_id="SHORT-FRONT",
            issue_date=date(2025, 3, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.SEMI_ANNUAL,
            stub_type=StubType.SHORT_FRONT,
        )
        long_ts = short_ts.model_copy(update={"stub_type": StubType.LONG_FRONT})
        self.assertEqual(len(generate_cash_flows(short_ts)), 4)
        self.assertEqual(len(generate_cash_flows(long_ts)), 3)

    def test_invalid_term_sheet_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BondTermSheet(
                bond_id="BAD-DATES",
                issue_date=date(2026, 1, 1),
                maturity_date=date(2025, 1, 1),
            )
        with self.assertRaises(ValueError):
            BondTermSheet(
                bond_id="BAD-FLOOR-CAP",
                issue_date=date(2025, 1, 1),
                maturity_date=date(2027, 1, 1),
                coupon_type=CouponType.FLOATING,
                floating_floor=Decimal("0.10"),
                floating_cap=Decimal("0.05"),
            )


if __name__ == "__main__":
    unittest.main()
