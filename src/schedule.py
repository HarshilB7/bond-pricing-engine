"""Complex term-sheet models and deterministic cash-flow schedule generation."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from dateutil.relativedelta import relativedelta
from pydantic import BaseModel, Field, model_validator

from src.conventions import (
    DEFAULT_CALENDAR,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    is_end_of_month,
    year_fraction,
)


class CouponType(str, Enum):
    """Bond coupon structure."""

    FIXED = "FIXED"
    ZERO = "ZERO"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"


class StubType(str, Enum):
    """Coupon schedule stub-period generation rule."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class AmortizationType(str, Enum):
    """Principal repayment structure."""

    BULLET = "BULLET"
    LINEAR = "LINEAR"
    CUSTOM = "CUSTOM"


class BondTermSheet(BaseModel):
    """Validated fixed-income instrument term sheet."""

    bond_id: str = Field(..., min_length=1, description="Unique instrument identifier")
    issue_date: date
    maturity_date: date
    notional: Decimal = Field(default=Decimal("100.0"), gt=Decimal("0"))
    coupon_rate: Decimal = Field(default=Decimal("0.0"), ge=Decimal("0"))
    coupon_type: CouponType = CouponType.FIXED
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = False
    amortization_type: AmortizationType = AmortizationType.BULLET

    # Optional complex term-sheet features
    step_schedule: dict[date, Decimal] = Field(default_factory=dict)
    amortization_schedule: dict[date, Decimal] = Field(default_factory=dict)
    floating_spread: Decimal = Decimal("0.0")
    floating_floor: Decimal | None = None
    floating_cap: Decimal | None = None
    call_schedule: dict[date, Decimal] = Field(default_factory=dict)
    put_schedule: dict[date, Decimal] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_dates_and_schedules(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )
        if self.coupon_type == CouponType.ZERO and self.frequency != Frequency.ZERO:
            object.__setattr__(self, "frequency", Frequency.ZERO)
            object.__setattr__(self, "coupon_rate", Decimal("0"))
        if self.coupon_type != CouponType.ZERO and self.frequency == Frequency.ZERO:
            raise ValueError("Non-zero-coupon bond cannot have Frequency.ZERO")
        if (
            self.floating_floor is not None
            and self.floating_cap is not None
            and self.floating_floor > self.floating_cap
        ):
            raise ValueError("floating_floor cannot exceed floating_cap")
        if self.amortization_type == AmortizationType.CUSTOM:
            total_amort = sum(self.amortization_schedule.values(), Decimal("0"))
            if total_amort != self.notional:
                raise ValueError(
                    f"Custom amortization_schedule sum ({total_amort}) must equal notional ({self.notional})"
                )
        return self


@dataclass(frozen=True)
class CashFlow:
    """Single deterministic bond cash-flow period."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_rate: Decimal
    year_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    remaining_notional: Decimal


def _add_months_eom(d: date, months: int, preserve_eom: bool) -> date:
    """Shift `d` by `months` (positive or negative), preserving end-of-month if enabled."""
    target = d + relativedelta(months=months)
    if preserve_eom:
        _, last_day = calendar.monthrange(target.year, target.month)
        return date(target.year, target.month, last_day)
    return target


def generate_accrual_periods(term_sheet: BondTermSheet) -> list[tuple[date, date]]:
    """Generate unadjusted `(accrual_start, accrual_end)` pairs from issue to maturity."""
    if term_sheet.coupon_type == CouponType.ZERO or term_sheet.frequency == Frequency.ZERO:
        return [(term_sheet.issue_date, term_sheet.maturity_date)]

    months_step = term_sheet.frequency.months
    preserve_eom = term_sheet.end_of_month or is_end_of_month(term_sheet.maturity_date)

    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date

    # Backward generation (for SHORT_FRONT / LONG_FRONT / NONE)
    if term_sheet.stub_type in (StubType.NONE, StubType.SHORT_FRONT, StubType.LONG_FRONT):
        dates: list[date] = [maturity]
        idx = 1
        while True:
            prev_d = _add_months_eom(maturity, -months_step * idx, preserve_eom)
            if prev_d <= issue:
                break
            dates.append(prev_d)
            idx += 1
        dates.append(issue)
        dates.reverse()

        # Merge first two periods if LONG_FRONT and front stub is strictly shorter than regular
        if term_sheet.stub_type == StubType.LONG_FRONT and len(dates) >= 3:
            expected_first = _add_months_eom(dates[1], -months_step, preserve_eom)
            if dates[0] > expected_first:
                dates = [dates[0]] + dates[2:]

        return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]

    # Forward generation (for SHORT_BACK / LONG_BACK)
    dates = [issue]
    idx = 1
    while True:
        next_d = _add_months_eom(issue, months_step * idx, preserve_eom)
        if next_d >= maturity:
            break
        dates.append(next_d)
        idx += 1
    dates.append(maturity)

    if term_sheet.stub_type == StubType.LONG_BACK and len(dates) >= 3:
        expected_last = _add_months_eom(dates[-2], months_step, preserve_eom)
        if dates[-1] < expected_last:
            dates = dates[:-2] + [dates[-1]]

    return [(dates[i], dates[i + 1]) for i in range(len(dates) - 1)]


def _effective_coupon_rate(
    term_sheet: BondTermSheet,
    accrual_start: date,
    reference_rate: Decimal,
) -> Decimal:
    """Resolve the annualized coupon rate for a given period."""
    if term_sheet.coupon_type == CouponType.ZERO:
        return Decimal("0")

    if term_sheet.coupon_type == CouponType.FIXED:
        return term_sheet.coupon_rate

    if term_sheet.coupon_type == CouponType.STEP_UP:
        rate = term_sheet.coupon_rate
        for step_date in sorted(term_sheet.step_schedule):
            if accrual_start >= step_date:
                rate = term_sheet.step_schedule[step_date]
        return rate

    if term_sheet.coupon_type == CouponType.FLOATING:
        rate = reference_rate + term_sheet.floating_spread
        if term_sheet.floating_floor is not None:
            rate = max(rate, term_sheet.floating_floor)
        if term_sheet.floating_cap is not None:
            rate = min(rate, term_sheet.floating_cap)
        return rate

    raise ValueError(f"Unsupported coupon type: {term_sheet.coupon_type}")


def generate_cash_flows(
    term_sheet: BondTermSheet,
    *,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
) -> list[CashFlow]:
    """Generate the complete deterministic cash-flow schedule for a bond."""
    periods = generate_accrual_periods(term_sheet)
    n_periods = len(periods)
    remaining = term_sheet.notional
    flows: list[CashFlow] = []

    for i, (start, end) in enumerate(periods):
        pay_date = calendar_obj.adjust_date(end, term_sheet.business_day_convention)
        yf = year_fraction(
            start,
            end,
            term_sheet.day_count,
            ref_start=start,
            ref_end=end,
            frequency=term_sheet.frequency,
        )
        rate = _effective_coupon_rate(term_sheet, start, reference_rate)
        coupon_amt = remaining * rate * yf

        if term_sheet.amortization_type == AmortizationType.BULLET:
            principal_amt = remaining if i == n_periods - 1 else Decimal("0")
        elif term_sheet.amortization_type == AmortizationType.LINEAR:
            if i == n_periods - 1:
                principal_amt = remaining
            else:
                principal_amt = (term_sheet.notional / Decimal(n_periods)).quantize(
                    Decimal("0.0000000001")
                )
        elif term_sheet.amortization_type == AmortizationType.CUSTOM:
            principal_amt = term_sheet.amortization_schedule.get(end, Decimal("0"))
            if i == n_periods - 1 and remaining != principal_amt:
                principal_amt = remaining
        else:
            raise ValueError(f"Unsupported amortization type: {term_sheet.amortization_type}")

        new_remaining = remaining - principal_amt
        flows.append(
            CashFlow(
                period_index=i + 1,
                accrual_start=start,
                accrual_end=end,
                payment_date=pay_date,
                coupon_rate=rate,
                year_fraction=yf,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=coupon_amt + principal_amt,
                remaining_notional=new_remaining,
            )
        )
        remaining = new_remaining

    return flows
