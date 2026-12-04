"""Deterministic scalar (Decimal) and high-throughput vectorized (NumPy) bond pricing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext

import numpy as np

from src.conventions import (
    DEFAULT_CALENDAR,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    year_fraction,
)
from src.market_data import YieldCurve
from src.schedule import BondTermSheet, CashFlow, CouponType, generate_cash_flows

# 28-digit deterministic decimal precision
getcontext().prec = 28


@dataclass(frozen=True)
class PricingResult:
    """Complete deterministic valuation and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal | None
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    cash_flows: tuple[CashFlow, ...]


def _compute_accrued_and_times(
    term_sheet: BondTermSheet,
    settlement_date: date,
    *,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
) -> tuple[Decimal, list[CashFlow], list[Decimal]]:
    """Compute accrued interest, future cash flows, and year-fractions from settlement."""
    if settlement_date >= term_sheet.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must be before maturity_date ({term_sheet.maturity_date})"
        )

    all_flows = generate_cash_flows(
        term_sheet, calendar_obj=calendar_obj, reference_rate=reference_rate
    )

    accrued = Decimal("0")
    future_flows: list[CashFlow] = []
    times: list[Decimal] = []

    freq_val = term_sheet.frequency.value if term_sheet.frequency.value > 0 else 1

    for cf in all_flows:
        if cf.accrual_end <= settlement_date:
            continue

        # Settlement falls inside this accrual period -> compute accrued interest
        if cf.accrual_start < settlement_date < cf.accrual_end and term_sheet.coupon_type != CouponType.ZERO:
            accrued_yf = year_fraction(
                cf.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=term_sheet.frequency,
            )
            # Remaining notional during this period is remaining_notional + principal_amount
            period_notional = cf.remaining_notional + cf.principal_amount
            accrued = period_notional * cf.coupon_rate * accrued_yf

        future_flows.append(cf)

        # Time in years from settlement_date to accrual_end
        if term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA and term_sheet.frequency != Frequency.ZERO:
            # Exact periodic fraction for ICMA
            if settlement_date > cf.accrual_start:
                rem_days = Decimal((cf.accrual_end - settlement_date).days)
                per_days = Decimal((cf.accrual_end - cf.accrual_start).days)
                t_val = (rem_days / per_days) / Decimal(freq_val)
            else:
                # Count periods from current settlement period
                if not times:
                    t_val = Decimal("1") / Decimal(freq_val)
                else:
                    t_val = times[-1] + (Decimal("1") / Decimal(freq_val))
        else:
            t_val = year_fraction(
                settlement_date,
                cf.accrual_end,
                term_sheet.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=term_sheet.frequency,
            )
        times.append(t_val)

    return accrued, future_flows, times


def accrued_interest(
    term_sheet: BondTermSheet,
    settlement_date: date,
    *,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
) -> Decimal:
    """Compute exact accrued interest as of `settlement_date`."""
    accrued, _, _ = _compute_accrued_and_times(
        term_sheet,
        settlement_date,
        calendar_obj=calendar_obj,
        reference_rate=reference_rate,
    )
    return accrued


def _pow_decimal(base: Decimal, exp: Decimal) -> Decimal:
    """Compute `base ** exp` with high precision using Decimal ln/exp."""
    if exp == 0:
        return Decimal("1")
    if base <= 0:
        raise ValueError("Yield compounding base (1 + y/m) must be strictly positive")
    return (exp * base.ln()).exp()


def price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    ytm: Decimal | float | str,
    *,
    compounding_freq: Frequency | None = None,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
) -> PricingResult:
    """Price a bond deterministically from a given yield-to-maturity."""
    y = ytm if isinstance(ytm, Decimal) else Decimal(str(ytm))
    freq = compounding_freq or (
        term_sheet.frequency if term_sheet.frequency != Frequency.ZERO else Frequency.ANNUAL
    )
    m = Decimal(freq.value if freq.value > 0 else 1)

    if Decimal("1") + y / m <= Decimal("0"):
        raise ValueError(f"Invalid yield {y}: (1 + y/m) must be > 0")

    accrued, future_flows, times = _compute_accrued_and_times(
        term_sheet,
        settlement_date,
        calendar_obj=calendar_obj,
        reference_rate=reference_rate,
    )

    base = Decimal("1") + y / m
    dirty = Decimal("0")
    weighted_t = Decimal("0")
    weighted_conv = Decimal("0")

    for cf, t in zip(future_flows, times):
        df = _pow_decimal(base, -m * t)
        pv = cf.total_amount * df
        dirty += pv
        weighted_t += t * pv
        weighted_conv += t * (t + Decimal("1") / m) * pv

    clean = dirty - accrued
    mac_dur = weighted_t / dirty if dirty > 0 else Decimal("0")
    mod_dur = mac_dur / base
    conv = weighted_conv / (dirty * base * base) if dirty > 0 else Decimal("0")
    dv01 = dirty * mod_dur * Decimal("0.0001")

    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=y,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01=dv01,
        cash_flows=tuple(future_flows),
    )


def yield_to_maturity(
    term_sheet: BondTermSheet,
    settlement_date: date,
    target_clean_price: Decimal | float | str,
    *,
    compounding_freq: Frequency | None = None,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for exact YTM using safeguarded Newton-Raphson with bisection fallback."""
    target_clean = (
        target_clean_price
        if isinstance(target_clean_price, Decimal)
        else Decimal(str(target_clean_price))
    )
    if target_clean <= Decimal("0"):
        raise ValueError("target_clean_price must be strictly positive")

    freq = compounding_freq or (
        term_sheet.frequency if term_sheet.frequency != Frequency.ZERO else Frequency.ANNUAL
    )
    m = Decimal(freq.value if freq.value > 0 else 1)

    accrued, future_flows, times = _compute_accrued_and_times(
        term_sheet,
        settlement_date,
        calendar_obj=calendar_obj,
        reference_rate=reference_rate,
    )
    target_dirty = target_clean + accrued

    def _f_and_df(y_val: Decimal) -> tuple[Decimal, Decimal]:
        base = Decimal("1") + y_val / m
        pv_sum = Decimal("0")
        dpv_dy = Decimal("0")
        for cf, t in zip(future_flows, times):
            df = _pow_decimal(base, -m * t)
            pv = cf.total_amount * df
            pv_sum += pv
            dpv_dy -= t * pv / base
        return pv_sum - target_dirty, dpv_dy

    # Safe bracket: (-0.95 * m, 5.0)
    lo = Decimal("-0.95") * m
    hi = Decimal("5.0")
    f_lo, _ = _f_and_df(lo)
    f_hi, _ = _f_and_df(hi)
    if f_lo * f_hi > Decimal("0"):
        raise ValueError("Target price is outside solvable yield bracket [-95%*m, 500%]")

    y_cur = term_sheet.coupon_rate if term_sheet.coupon_rate > Decimal("0") else Decimal("0.05")
    if not (lo < y_cur < hi):
        y_cur = (lo + hi) / Decimal("2")

    for _ in range(max_iter):
        f_val, df_val = _f_and_df(y_cur)
        if abs(f_val) <= tol:
            return y_cur

        # Maintain bracket
        if f_val > Decimal("0"):
            lo = y_cur
        else:
            hi = y_cur

        # Newton step if derivative is valid and step stays strictly inside bracket
        if df_val != Decimal("0"):
            y_next = y_cur - f_val / df_val
            if lo < y_next < hi:
                if abs(y_next - y_cur) <= tol:
                    return y_next
                y_cur = y_next
                continue

        # Bisection fallback
        y_cur = (lo + hi) / Decimal("2")
        if abs(hi - lo) <= tol:
            return y_cur

    return y_cur


def price_from_curve(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    credit_spread_bps: float = 0.0,
    shock_bps: float = 1.0,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
) -> PricingResult:
    """Price a bond against a zero-coupon YieldCurve with effective duration & convexity."""
    accrued, future_flows, times = _compute_accrued_and_times(
        term_sheet,
        settlement_date,
        calendar_obj=calendar_obj,
        reference_rate=reference_rate,
    )
    spread_dec = credit_spread_bps / 10_000.0

    def _dirty_on_curve(c: YieldCurve) -> Decimal:
        total = Decimal("0")
        for cf, t in zip(future_flows, times):
            df = Decimal(str(c.discount_factor(float(t), spread_decimal=spread_dec)))
            total += cf.total_amount * df
        return total

    p0 = _dirty_on_curve(curve)
    p_up = _dirty_on_curve(curve.shock(shock_bps))
    p_dn = _dirty_on_curve(curve.shock(-shock_bps))

    dy = Decimal(str(shock_bps / 10_000.0))
    eff_dur = (p_dn - p_up) / (Decimal("2") * p0 * dy) if p0 > 0 else Decimal("0")
    eff_conv = (p_dn + p_up - Decimal("2") * p0) / (p0 * dy * dy) if p0 > 0 else Decimal("0")
    dv01 = p0 * eff_dur * Decimal("0.0001")
    clean = p0 - accrued

    try:
        implied_ytm: Decimal | None = yield_to_maturity(
            term_sheet,
            settlement_date,
            clean,
            calendar_obj=calendar_obj,
            reference_rate=reference_rate,
        )
    except ValueError:
        implied_ytm = None

    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=p0,
        accrued_interest=accrued,
        ytm=implied_ytm,
        macaulay_duration=eff_dur,
        modified_duration=eff_dur,
        convexity=eff_conv,
        dv01=dv01,
        cash_flows=tuple(future_flows),
    )


def z_spread(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    target_clean_price: Decimal | float | str,
    *,
    calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
    reference_rate: Decimal = Decimal("0.0"),
    tol: float = 1e-10,
) -> float:
    """Solve for constant Z-spread (in basis points) over `curve` matching `target_clean_price`."""
    target_clean = float(target_clean_price)
    accrued, future_flows, times = _compute_accrued_and_times(
        term_sheet,
        settlement_date,
        calendar_obj=calendar_obj,
        reference_rate=reference_rate,
    )
    target_dirty = target_clean + float(accrued)
    cf_amts = [float(cf.total_amount) for cf in future_flows]
    t_vals = [float(t) for t in times]

    def _err(s_dec: float) -> float:
        pv = sum(amt * curve.discount_factor(t, spread_decimal=s_dec) for amt, t in zip(cf_amts, t_vals))
        return pv - target_dirty

    lo, hi = -0.20, 1.00
    f_lo, f_hi = _err(lo), _err(hi)
    if f_lo * f_hi > 0:
        raise ValueError("Target price outside Z-spread bracket [-2000 bps, +10000 bps]")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f_mid = _err(mid)
        if abs(f_mid) < tol or abs(hi - lo) < tol:
            return mid * 10_000.0
        if f_mid > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * 10_000.0


@dataclass(frozen=True)
class BatchPricingOutput:
    """Vectorized NumPy pricing & risk output for N bonds."""

    clean_prices: np.ndarray
    dirty_prices: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


class BatchBondPricer:
    """High-throughput vectorized NumPy engine for heterogeneous bond portfolios."""

    def __init__(
        self,
        cash_flows: np.ndarray,
        times_years: np.ndarray,
        accrued: np.ndarray,
        frequencies: np.ndarray,
    ) -> None:
        """Initialize with padded 2D arrays of shape `(N, max_cf)` and 1D arrays `(N,)`."""
        self.cash_flows = np.asarray(cash_flows, dtype=np.float64)
        self.times_years = np.asarray(times_years, dtype=np.float64)
        self.accrued = np.asarray(accrued, dtype=np.float64)
        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        self.mask = self.cash_flows != 0.0

    @classmethod
    def from_term_sheets(
        cls,
        term_sheets: list[BondTermSheet],
        settlement_date: date,
        *,
        calendar_obj: HolidayCalendar = DEFAULT_CALENDAR,
        reference_rate: Decimal = Decimal("0.0"),
    ) -> BatchBondPricer:
        """Compile a list of BondTermSheets into contiguous padded NumPy arrays."""
        n = len(term_sheets)
        parsed = [
            _compute_accrued_and_times(
                ts,
                settlement_date,
                calendar_obj=calendar_obj,
                reference_rate=reference_rate,
            )
            for ts in term_sheets
        ]
        max_cf = max((len(p[1]) for p in parsed), default=1)

        cf_arr = np.zeros((n, max_cf), dtype=np.float64)
        t_arr = np.zeros((n, max_cf), dtype=np.float64)
        acc_arr = np.zeros(n, dtype=np.float64)
        freq_arr = np.ones(n, dtype=np.float64)

        for i, (ts, (acc, flows, times)) in enumerate(zip(term_sheets, parsed)):
            acc_arr[i] = float(acc)
            freq_arr[i] = float(ts.frequency.value if ts.frequency.value > 0 else 1)
            for j, (cf, t) in enumerate(zip(flows, times)):
                cf_arr[i, j] = float(cf.total_amount)
                t_arr[i, j] = float(t)

        return cls(cf_arr, t_arr, acc_arr, freq_arr)

    def price_from_yields(self, yields: np.ndarray) -> BatchPricingOutput:
        """Vectorized pricing, duration, convexity, and DV01 across N bonds."""
        y = np.asarray(yields, dtype=np.float64)
        base = (1.0 + y / self.frequencies)[:, None]
        if np.any(base <= 0.0):
            raise ValueError("All yields must satisfy 1 + y/m > 0")

        m_col = self.frequencies[:, None]
        df = np.where(self.mask, np.power(base, -m_col * self.times_years), 0.0)
        pv = self.cash_flows * df

        dirty = np.sum(pv, axis=1)
        clean = dirty - self.accrued
        weighted_t = np.sum(self.times_years * pv, axis=1)
        mac_dur = np.where(dirty > 0.0, weighted_t / dirty, 0.0)
        mod_dur = mac_dur / base[:, 0]

        conv_num = np.sum(self.times_years * (self.times_years + 1.0 / m_col) * pv, axis=1)
        conv = np.where(dirty > 0.0, conv_num / (dirty * base[:, 0] ** 2), 0.0)
        dv01 = dirty * mod_dur * 1e-4

        return BatchPricingOutput(
            clean_prices=clean,
            dirty_prices=dirty,
            accrued_interest=self.accrued,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=conv,
            dv01=dv01,
        )

    def yield_to_maturity(
        self,
        target_clean_prices: np.ndarray,
        initial_guess: float = 0.05,
        tol: float = 1e-10,
        max_iter: int = 40,
    ) -> np.ndarray:
        """Vectorized Newton-Raphson YTM solver across N bonds simultaneously."""
        target_dirty = np.asarray(target_clean_prices, dtype=np.float64) + self.accrued
        y = np.full(target_dirty.shape, initial_guess, dtype=np.float64)
        m_col = self.frequencies[:, None]

        for _ in range(max_iter):
            base = (1.0 + y / self.frequencies)[:, None]
            df = np.where(self.mask, np.power(base, -m_col * self.times_years), 0.0)
            pv = self.cash_flows * df
            f_val = np.sum(pv, axis=1) - target_dirty
            if np.max(np.abs(f_val)) < tol:
                break
            dpv_dy = -np.sum(self.times_years * pv, axis=1) / base[:, 0]
            step = np.where(dpv_dy != 0.0, f_val / dpv_dy, 0.0)
            y = np.clip(y - step, -0.90 * self.frequencies, 5.0)

        return y
