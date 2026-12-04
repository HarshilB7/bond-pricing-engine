"""Price elasticity of demand & primary issuance book-building clearing engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from src.pricing import price_from_yield, yield_to_maturity
from src.schedule import BondTermSheet


class DemandModelType(str, Enum):
    """Supported institutional bond demand curve parameterizations."""

    CONSTANT_ELASTICITY = "CONSTANT_ELASTICITY"
    LINEAR = "LINEAR"
    LOGISTIC = "LOGISTIC"


class ElasticityRegime(str, Enum):
    """Classification of demand sensitivity at a given price."""

    INELASTIC = "INELASTIC"        # |eps| < 1
    UNIT_ELASTIC = "UNIT_ELASTIC"  # |eps| == 1
    ELASTIC = "ELASTIC"            # |eps| > 1


@dataclass(frozen=True)
class ClearingResult:
    """Market-clearing primary issuance price, yield, and elasticity diagnostics."""

    bond_id: str
    target_quantity: float
    clearing_clean_price: float
    clearing_ytm: float
    point_elasticity: float
    yield_semi_elasticity: float
    regime: ElasticityRegime
    total_proceeds: float


class DemandCurve(BaseModel):
    """Downward-sloping institutional demand curve Q(P) for fixed-income securities."""

    model_type: DemandModelType
    # CONSTANT_ELASTICITY: Q(P) = scale * P ** elasticity (elasticity < 0)
    scale: float = Field(default=1e9, gt=0.0)
    elasticity: float = Field(default=-2.5, lt=0.0)

    # LINEAR: Q(P) = max(0, intercept - slope * P)
    intercept: float = Field(default=10_000.0, gt=0.0)
    slope: float = Field(default=80.0, gt=0.0)

    # LOGISTIC: Q(P) = max_demand / (1 + exp(steepness * (P - midpoint_price)))
    max_demand: float = Field(default=5_000.0, gt=0.0)
    steepness: float = Field(default=0.25, gt=0.0)
    midpoint_price: float = Field(default=100.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_params(self) -> DemandCurve:
        if self.model_type == DemandModelType.CONSTANT_ELASTICITY and self.elasticity >= 0.0:
            raise ValueError("CONSTANT_ELASTICITY requires strictly negative elasticity")
        return self

    def quantity_at_price(self, price: float) -> float:
        """Evaluate demanded quantity Q(P) at clean price `price`."""
        if price <= 0.0:
            raise ValueError("price must be strictly positive")

        if self.model_type == DemandModelType.CONSTANT_ELASTICITY:
            return self.scale * (price ** self.elasticity)

        if self.model_type == DemandModelType.LINEAR:
            return max(0.0, self.intercept - self.slope * price)

        if self.model_type == DemandModelType.LOGISTIC:
            exponent = max(-500.0, min(500.0, self.steepness * (price - self.midpoint_price)))
            return self.max_demand / (1.0 + math.exp(exponent))

        raise ValueError(f"Unsupported demand model: {self.model_type}")

    def dQ_dP(self, price: float) -> float:
        """Exact analytical derivative dQ/dP at `price`."""
        if price <= 0.0:
            raise ValueError("price must be strictly positive")

        if self.model_type == DemandModelType.CONSTANT_ELASTICITY:
            return self.scale * self.elasticity * (price ** (self.elasticity - 1.0))

        if self.model_type == DemandModelType.LINEAR:
            return -self.slope if (self.intercept - self.slope * price) > 0.0 else 0.0

        if self.model_type == DemandModelType.LOGISTIC:
            q = self.quantity_at_price(price)
            return -self.steepness * q * (1.0 - q / self.max_demand)

        raise ValueError(f"Unsupported demand model: {self.model_type}")

    def point_elasticity(self, price: float) -> float:
        """Compute point price elasticity of demand: (P / Q) * (dQ / dP)."""
        q = self.quantity_at_price(price)
        if q <= 0.0:
            return 0.0
        return (price / q) * self.dQ_dP(price)

    def arc_elasticity(self, p1: float, p2: float) -> float:
        """Compute midpoint arc price elasticity of demand between `p1` and `p2`."""
        if p1 <= 0.0 or p2 <= 0.0 or p1 == p2:
            raise ValueError("p1 and p2 must be distinct positive prices")
        q1 = self.quantity_at_price(p1)
        q2 = self.quantity_at_price(p2)
        q_mid = 0.5 * (q1 + q2)
        p_mid = 0.5 * (p1 + p2)
        if q_mid == 0.0:
            return 0.0
        return ((q2 - q1) / q_mid) / ((p2 - p1) / p_mid)

    def classify_regime(self, price: float, tol: float = 1e-4) -> ElasticityRegime:
        """Classify demand elasticity regime at `price`."""
        abs_eps = abs(self.point_elasticity(price))
        if abs(abs_eps - 1.0) <= tol:
            return ElasticityRegime.UNIT_ELASTIC
        return ElasticityRegime.ELASTIC if abs_eps > 1.0 else ElasticityRegime.INELASTIC

    def clearing_price(
        self,
        target_quantity: float,
        p_low: float = 1.0,
        p_high: float = 300.0,
        tol: float = 1e-10,
    ) -> float:
        """Solve Q(P) = target_quantity using exact inversion or bisection."""
        if target_quantity <= 0.0:
            raise ValueError("target_quantity must be strictly positive")

        if self.model_type == DemandModelType.CONSTANT_ELASTICITY:
            return (target_quantity / self.scale) ** (1.0 / self.elasticity)

        if self.model_type == DemandModelType.LINEAR:
            if target_quantity >= self.intercept:
                raise ValueError("target_quantity exceeds maximum linear demand intercept")
            return (self.intercept - target_quantity) / self.slope

        # Bisection for LOGISTIC (strictly decreasing on (0, inf))
        q_lo = self.quantity_at_price(p_low)
        q_hi = self.quantity_at_price(p_high)
        if target_quantity > q_lo or target_quantity < q_hi:
            raise ValueError(
                f"target_quantity ({target_quantity}) outside achievable demand [{q_hi:.2f}, {q_lo:.2f}]"
            )

        lo, hi = p_low, p_high
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            q_mid = self.quantity_at_price(mid)
            if abs(q_mid - target_quantity) <= tol or abs(hi - lo) <= tol:
                return mid
            if q_mid > target_quantity:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def clearing_analysis(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        target_quantity: float,
        *,
        reference_rate: Decimal = Decimal("0.0"),
    ) -> ClearingResult:
        """Compute primary market-clearing price, YTM, and yield semi-elasticity."""
        p_clear = self.clearing_price(target_quantity)
        ytm_dec = yield_to_maturity(
            term_sheet,
            settlement_date,
            Decimal(str(p_clear)),
            reference_rate=reference_rate,
        )
        pricing = price_from_yield(
            term_sheet,
            settlement_date,
            ytm_dec,
            reference_rate=reference_rate,
        )
        eps = self.point_elasticity(p_clear)
        # Chain rule: (1/Q) dQ/dy = (P/Q)(dQ/dP) * (1/P)(dP/dy) = eps * (-ModDur)
        # Note: dP/dy = -DirtyPrice * ModDur, so yield semi-elasticity w.r.t. clean price:
        dirty_f = float(pricing.dirty_price)
        mod_dur_f = float(pricing.modified_duration)
        yield_semi_eps = eps * (-dirty_f * mod_dur_f / p_clear)

        return ClearingResult(
            bond_id=term_sheet.bond_id,
            target_quantity=target_quantity,
            clearing_clean_price=p_clear,
            clearing_ytm=float(ytm_dec),
            point_elasticity=eps,
            yield_semi_elasticity=yield_semi_eps,
            regime=self.classify_regime(p_clear),
            total_proceeds=p_clear * target_quantity,
        )
