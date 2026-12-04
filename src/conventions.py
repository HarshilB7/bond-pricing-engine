"""Day-count conventions, business-day adjustments, and holiday calendars."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    """Business-day roll conventions for coupon and maturity dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months(self) -> int:
        if self.value == 0:
            return 0
        return 12 // self.value


@dataclass(frozen=True)
class HolidayCalendar:
    """Deterministic business-day calendar with weekend and holiday rules."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is neither a weekend nor a registered holiday."""
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust_date(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a date according to the specified business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported business day convention: {convention}")


DEFAULT_CALENDAR = HolidayCalendar()


def is_end_of_february(d: date) -> bool:
    """Return True if `d` is the last calendar day of February."""
    if d.month != 2:
        return False
    last_day = 29 if calendar.isleap(d.year) else 28
    return d.day == last_day


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    _, last_day = calendar.monthrange(d.year, d.month)
    return d.day == last_day


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> Decimal:
    """Compute exact year fraction between `start` and `end` as a `Decimal`.

    Guarantees `year_fraction(d, d, ...) == Decimal("0")` and raises `ValueError`
    if `end < start`.
    """
    if end < start:
        raise ValueError(f"end date ({end}) must not precede start date ({start})")
    if start == end:
        return Decimal("0")

    actual_days = Decimal((end - start).days)

    if convention == DayCountConvention.ACT_360:
        return actual_days / Decimal("360")

    if convention == DayCountConvention.ACT_365F:
        return actual_days / Decimal("365")

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start.year == end.year:
            denom = Decimal("366" if calendar.isleap(start.year) else "365")
            return actual_days / denom

        first_year_end = date(start.year + 1, 1, 1)
        first_days = Decimal((first_year_end - start).days)
        first_denom = Decimal("366" if calendar.isleap(start.year) else "365")

        last_year_start = date(end.year, 1, 1)
        last_days = Decimal((end - last_year_start).days)
        last_denom = Decimal("366" if calendar.isleap(end.year) else "365")

        whole_years = Decimal(end.year - start.year - 1)
        return (first_days / first_denom) + whole_years + (last_days / last_denom)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        if ref_start is not None and ref_end is not None and ref_end > ref_start:
            freq = Decimal(frequency.value if frequency.value > 0 else 1)
            period_days = Decimal((ref_end - ref_start).days)
            return actual_days / (freq * period_days)
        # Fallback when reference period is not supplied
        return actual_days / Decimal("365")

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year

        if is_end_of_february(start) and is_end_of_february(end):
            d2 = 30
        if is_end_of_february(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30

        days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(days_360) / Decimal("360")

    if convention == DayCountConvention.THIRTY_E_360:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year

        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30

        days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(days_360) / Decimal("360")

    raise ValueError(f"Unsupported day-count convention: {convention}")
