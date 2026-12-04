"""Mathematical, financial, and numerical invariant verification suite."""

from datetime import date
from decimal import Decimal
import unittest

import numpy as np

from src.conventions import DayCountConvention, Frequency
from src.elasticity import DemandCurve, DemandModelType, ElasticityRegime
from src.market_data import YieldCurve
from src.pricing import (
    BatchBondPricer,
    price_from_curve,
    price_from_yield,
    yield_to_maturity,
    z_spread,
)
from src.schedule import AmortizationType, BondTermSheet, CouponType


class TestPricingAndElasticityInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.settlement = date(2026, 6, 15)
        self.fixed_bond = BondTermSheet(
            bond_id="INV-FIXED",
            issue_date=date(2024, 6, 15),
            maturity_date=date(2031, 6, 15),
            notional=Decimal("100.0"),
            coupon_rate=Decimal("0.08"),
            coupon_type=CouponType.FIXED,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        self.zero_bond = BondTermSheet(
            bond_id="INV-ZERO",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            notional=Decimal("100.0"),
            coupon_type=CouponType.ZERO,
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_365F,
        )
        self.amort_bond = BondTermSheet(
            bond_id="INV-AMORT",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2029, 6, 15),
            notional=Decimal("100.0"),
            coupon_rate=Decimal("0.075"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            amortization_type=AmortizationType.LINEAR,
        )

    def test_clean_dirty_accrued_parity(self) -> None:
        mid_settlement = date(2026, 9, 10)
        res = price_from_yield(self.fixed_bond, mid_settlement, Decimal("0.072"))
        self.assertGreater(res.accrued_interest, Decimal("0"))
        self.assertEqual(res.dirty_price, res.clean_price + res.accrued_interest)

    def test_par_bond_invariant_on_coupon_date(self) -> None:
        # On coupon date 2026-06-15, YTM == coupon_rate => clean == dirty == notional
        res = price_from_yield(self.fixed_bond, self.settlement, Decimal("0.08"))
        self.assertEqual(res.accrued_interest, Decimal("0"))
        self.assertAlmostEqual(float(res.clean_price), 100.0, places=10)

    def test_strict_price_yield_monotonicity_and_convexity(self) -> None:
        yields = [Decimal(str(y)) for y in np.linspace(-0.04, 0.50, 30)]
        prices = [price_from_yield(self.fixed_bond, self.settlement, y).dirty_price for y in yields]
        for i in range(len(prices) - 1):
            self.assertGreater(prices[i], prices[i + 1])

        # Second-order Taylor bound check for +-25 bps
        y0 = Decimal("0.075")
        dy = Decimal("0.0025")
        p0 = price_from_yield(self.fixed_bond, self.settlement, y0)
        p_up = price_from_yield(self.fixed_bond, self.settlement, y0 + dy)
        approx_dp = p0.dirty_price * (-p0.modified_duration * dy + Decimal("0.5") * p0.convexity * dy * dy)
        actual_dp = p_up.dirty_price - p0.dirty_price
        self.assertLess(abs(float(actual_dp - approx_dp)), 1e-4)

    def test_ytm_round_trip_including_negative_yields(self) -> None:
        for bond in (self.fixed_bond, self.zero_bond, self.amort_bond):
            for target_y in (Decimal("-0.015"), Decimal("0.0"), Decimal("0.085"), Decimal("0.35")):
                p = price_from_yield(bond, date(2026, 8, 1), target_y)
                solved = yield_to_maturity(bond, date(2026, 8, 1), p.clean_price)
                self.assertLess(abs(float(solved - target_y)), 1e-10)

    def test_z_spread_round_trip(self) -> None:
        curve = YieldCurve(
            valuation_date=self.settlement,
            tenors_years=[0.5, 1.0, 2.0, 5.0, 10.0],
            zero_rates=[0.05, 0.055, 0.06, 0.065, 0.07],
        )
        res = price_from_curve(self.fixed_bond, self.settlement, curve, credit_spread_bps=125.0)
        solved_z = z_spread(self.fixed_bond, self.settlement, curve, res.clean_price)
        self.assertAlmostEqual(solved_z, 125.0, places=5)

    def test_scalar_vs_batch_numpy_parity_and_determinism(self) -> None:
        bonds = [self.fixed_bond, self.zero_bond, self.amort_bond]
        yields = np.array([0.071, 0.064, 0.089], dtype=np.float64)

        pricer = BatchBondPricer.from_term_sheets(bonds, date(2026, 8, 1))
        batch_out_1 = pricer.price_from_yields(yields)
        batch_out_2 = pricer.price_from_yields(yields)

        # Bit-for-bit determinism
        np.testing.assert_array_equal(batch_out_1.clean_prices, batch_out_2.clean_prices)

        for i, bond in enumerate(bonds):
            scalar = price_from_yield(bond, date(2026, 8, 1), Decimal(str(yields[i])))
            self.assertLess(abs(float(scalar.clean_price) - batch_out_1.clean_prices[i]), 1e-10)
            self.assertLess(abs(float(scalar.modified_duration) - batch_out_1.modified_duration[i]), 1e-10)
            self.assertLess(abs(float(scalar.convexity) - batch_out_1.convexity[i]), 1e-9)

        solved_ytms = pricer.yield_to_maturity(batch_out_1.clean_prices)
        np.testing.assert_allclose(solved_ytms, yields, atol=1e-9)

    def test_price_elasticity_of_demand_invariants(self) -> None:
        const_curve = DemandCurve(
            model_type=DemandModelType.CONSTANT_ELASTICITY,
            scale=1e8,
            elasticity=-2.2,
        )
        for p in (80.0, 100.0, 120.0):
            self.assertAlmostEqual(const_curve.point_elasticity(p), -2.2, places=10)
            self.assertEqual(const_curve.classify_regime(p), ElasticityRegime.ELASTIC)

        logistic = DemandCurve(
            model_type=DemandModelType.LOGISTIC,
            max_demand=5_000.0,
            steepness=0.2,
            midpoint_price=100.0,
        )
        clearing = logistic.clearing_analysis(self.fixed_bond, self.settlement, target_quantity=2_500.0)
        self.assertAlmostEqual(clearing.clearing_clean_price, 100.0, places=6)
        self.assertLess(clearing.point_elasticity, 0.0)
        self.assertGreater(clearing.yield_semi_elasticity, 0.0)  # higher yield => lower price => higher demand


if __name__ == "__main__":
    unittest.main()
