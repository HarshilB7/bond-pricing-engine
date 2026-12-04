"""Market data primitives: deterministic zero-coupon yield curves and snapshots."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator


class YieldCurve(BaseModel):
    """Continuous-compounding zero-rate yield curve with log-linear DF interpolation."""

    valuation_date: date
    tenors_years: list[float] = Field(..., min_length=1)
    zero_rates: list[float] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_curve(self) -> YieldCurve:
        if len(self.tenors_years) != len(self.zero_rates):
            raise ValueError("tenors_years and zero_rates must have equal length")
        if any(t <= 0.0 for t in self.tenors_years):
            raise ValueError("All tenors_years must be strictly positive")
        if any(self.tenors_years[i] >= self.tenors_years[i + 1] for i in range(len(self.tenors_years) - 1)):
            raise ValueError("tenors_years must be strictly increasing")
        return self

    def zero_rate(self, t: float) -> float:
        """Interpolate continuously compounded zero rate at maturity `t` (in years)."""
        if t <= 0.0:
            return self.zero_rates[0]
        if t <= self.tenors_years[0]:
            return self.zero_rates[0]
        if t >= self.tenors_years[-1]:
            return self.zero_rates[-1]

        # Log-linear interpolation on discount factors: ln(DF(t)) = -r(t)*t
        for i in range(len(self.tenors_years) - 1):
            t0, t1 = self.tenors_years[i], self.tenors_years[i + 1]
            if t0 <= t <= t1:
                r0, r1 = self.zero_rates[i], self.zero_rates[i + 1]
                w = (t - t0) / (t1 - t0)
                ln_df = (1.0 - w) * (-r0 * t0) + w * (-r1 * t1)
                return -ln_df / t
        return self.zero_rates[-1]

    def discount_factor(self, t: float, spread_decimal: float = 0.0) -> float:
        """Compute discount factor exp(-(r(t) + spread) * t)."""
        if t <= 0.0:
            return 1.0
        r = self.zero_rate(t) + spread_decimal
        return math.exp(-r * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Compute continuously compounded forward rate between `t1` and `t2`."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return math.log(df1 / df2) / (t2 - t1)

    def shock(self, bps: float) -> YieldCurve:
        """Return a new YieldCurve shifted in parallel by `bps` basis points."""
        shift = bps / 10_000.0
        return YieldCurve(
            valuation_date=self.valuation_date,
            tenors_years=list(self.tenors_years),
            zero_rates=[r + shift for r in self.zero_rates],
        )


@dataclass(frozen=True)
class MarketSnapshot:
    """Point-in-time market state for deterministic bond pricing."""

    settlement_date: date
    yield_curve: YieldCurve
    reference_rate: Decimal = field(default_factory=lambda: Decimal("0.045"))
    credit_spread_bps: float = 0.0
