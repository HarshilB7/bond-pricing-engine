"""Unit and edge-case tests for day-count conventions and holiday calendars."""

from datetime import date
from decimal import Decimal
import unittest

from src.conventions import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    year_fraction,
)


class TestDayCountAndCalendar(unittest.TestCase):
    def test_act_360_and_act_365f(self) -> None:
        d1, d2 = date(2025, 1, 1), date(2025, 7, 1)  # 181 days
        self.assertEqual(year_fraction(d1, d2, DayCountConvention.ACT_360), Decimal("181") / Decimal("360"))
        self.assertEqual(year_fraction(d1, d2, DayCountConvention.ACT_365F), Decimal("181") / Decimal("365"))

    def test_act_act_isda_leap_year_split(self) -> None:
        # 2024 is leap (366), 2025 is non-leap (365)
        d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
        expected = Decimal("184") / Decimal("366") + Decimal("181") / Decimal("365")
        self.assertEqual(year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA), expected)

    def test_act_act_isda_additivity_invariant(self) -> None:
        d1, d2, d3 = date(2024, 2, 15), date(2024, 12, 31), date(2025, 6, 15)
        total = year_fraction(d1, d3, DayCountConvention.ACT_ACT_ISDA)
        part1 = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
        part2 = year_fraction(d2, d3, DayCountConvention.ACT_ACT_ISDA)
        self.assertAlmostEqual(float(total), float(part1 + part2), places=15)

    def test_thirty_360_us_end_of_february(self) -> None:
        # 2024-02-29 (leap EOM Feb) to 2024-03-31 -> d1 becomes 30, d2 becomes 30 => 30/360
        yf = year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US)
        self.assertEqual(yf, Decimal("30") / Decimal("360"))

    def test_thirty_e_360_vs_us(self) -> None:
        # 2025-01-15 to 2025-01-31: d1=15, d2=31 -> US keeps d2=31 (16 days), E-30/360 clamps d2=30 (15 days)
        yf_us = year_fraction(date(2025, 1, 15), date(2025, 1, 31), DayCountConvention.THIRTY_360_US)
        yf_eu = year_fraction(date(2025, 1, 15), date(2025, 1, 31), DayCountConvention.THIRTY_E_360)
        self.assertEqual(yf_us, Decimal("16") / Decimal("360"))
        self.assertEqual(yf_eu, Decimal("15") / Decimal("360"))

    def test_zero_interval_and_invalid_order(self) -> None:
        d = date(2026, 5, 10)
        self.assertEqual(year_fraction(d, d, DayCountConvention.ACT_365F), Decimal("0"))
        with self.assertRaises(ValueError):
            year_fraction(date(2026, 5, 11), d, DayCountConvention.ACT_365F)

    def test_modified_following_month_boundary(self) -> None:
        # 2026-01-31 is Saturday; Following is Feb 2, Modified Following rolls back to Jan 30 (Friday)
        cal = HolidayCalendar(holidays=frozenset({date(2026, 1, 30)}))
        adj = cal.adjust_date(date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
        self.assertEqual(adj, date(2026, 1, 29))


if __name__ == "__main__":
    unittest.main()
