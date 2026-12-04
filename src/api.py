"""FastAPI REST microservice for bond pricing, YTM solving, and demand elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.elasticity import DemandCurve
from src.pricing import BatchBondPricer, price_from_yield, yield_to_maturity
from src.schedule import BondTermSheet

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Deterministic fixed-income valuation, risk analytics, and elasticity API.",
)


class PriceRequest(BaseModel):
    term_sheet: BondTermSheet
    settlement_date: date
    ytm: Decimal
    reference_rate: Decimal = Decimal("0.0")


class YtmRequest(BaseModel):
    term_sheet: BondTermSheet
    settlement_date: date
    target_clean_price: Decimal = Field(..., gt=Decimal("0"))
    reference_rate: Decimal = Decimal("0.0")


class BatchPriceRequest(BaseModel):
    term_sheets: list[BondTermSheet] = Field(..., min_length=1)
    settlement_date: date
    yields: list[float] = Field(..., min_length=1)
    reference_rate: Decimal = Decimal("0.0")


class ElasticityRequest(BaseModel):
    term_sheet: BondTermSheet
    settlement_date: date
    demand_curve: DemandCurve
    target_quantity: float = Field(..., gt=0.0)
    reference_rate: Decimal = Decimal("0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "yubi-bond-pricing-engine"}


@app.post("/price")
def price_endpoint(req: PriceRequest) -> dict:
    try:
        res = price_from_yield(
            req.term_sheet,
            req.settlement_date,
            req.ytm,
            reference_rate=req.reference_rate,
        )
        return {
            "bond_id": res.bond_id,
            "clean_price": str(res.clean_price),
            "dirty_price": str(res.dirty_price),
            "accrued_interest": str(res.accrued_interest),
            "macaulay_duration": str(res.macaulay_duration),
            "modified_duration": str(res.modified_duration),
            "convexity": str(res.convexity),
            "dv01": str(res.dv01),
            "cash_flow_count": len(res.cash_flows),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/ytm")
def ytm_endpoint(req: YtmRequest) -> dict:
    try:
        solved = yield_to_maturity(
            req.term_sheet,
            req.settlement_date,
            req.target_clean_price,
            reference_rate=req.reference_rate,
        )
        return {"bond_id": req.term_sheet.bond_id, "ytm": str(solved)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/batch-price")
def batch_price_endpoint(req: BatchPriceRequest) -> dict:
    if len(req.term_sheets) != len(req.yields):
        raise HTTPException(
            status_code=422, detail="term_sheets and yields must have identical length"
        )
    try:
        pricer = BatchBondPricer.from_term_sheets(
            req.term_sheets,
            req.settlement_date,
            reference_rate=req.reference_rate,
        )
        out = pricer.price_from_yields(np.asarray(req.yields, dtype=np.float64))
        return {
            "count": len(req.term_sheets),
            "clean_prices": out.clean_prices.tolist(),
            "dirty_prices": out.dirty_prices.tolist(),
            "modified_duration": out.modified_duration.tolist(),
            "convexity": out.convexity.tolist(),
            "dv01": out.dv01.tolist(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/elasticity")
def elasticity_endpoint(req: ElasticityRequest) -> dict:
    try:
        res = req.demand_curve.clearing_analysis(
            req.term_sheet,
            req.settlement_date,
            req.target_quantity,
            reference_rate=req.reference_rate,
        )
        return {
            "bond_id": res.bond_id,
            "target_quantity": res.target_quantity,
            "clearing_clean_price": res.clearing_clean_price,
            "clearing_ytm": res.clearing_ytm,
            "point_elasticity": res.point_elasticity,
            "yield_semi_elasticity": res.yield_semi_elasticity,
            "regime": res.regime.value,
            "total_proceeds": res.total_proceeds,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
