# Yubi High-Precision Bond Pricing Engine

**Problem Statement 1 — High-Precision Bond Pricing Engine**

A deterministic, high-throughput fixed-income valuation, risk analytics, and primary-issuance demand elasticity engine built in Python (`Decimal` 28-digit scalar core + `NumPy` vectorized batch engine + `FastAPI` REST service).

## Architectural Execution Flow

1. **Term-Sheet & Schedule (`src/conventions.py`, `src/schedule.py`)**: Validates instrument term sheets via Pydantic v2 and generates deterministic cash-flow schedules supporting `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, and `30E/360`, business-day roll conventions (`FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`), front/back short & long stubs, EOM preservation, step-up coupons, capped/floored floating-rate notes, and bullet/linear/custom amortization.
2. **Market Data & Pricing (`src/market_data.py`, `src/pricing.py`)**:
   - **Exact Scalar Engine (`Decimal`)**: Computes accrued interest, clean/dirty prices, Macaulay & Modified duration, convexity, DV01, safeguarded Newton-Raphson + bisection YTM, curve discounting with log-linear DF interpolation, effective duration/convexity, and Z-spread.
   - **Vectorized Batch Engine (`BatchBondPricer`)**: Packs heterogeneous portfolios into contiguous `(N, max_cf)` `float64` NumPy arrays for SIMD-vectorized pricing and batch YTM solving (>600,000 bonds/sec).
3. **Price Elasticity of Demand (`src/elasticity.py`)**: Models institutional demand curves (`CONSTANT_ELASTICITY`, `LINEAR`, `LOGISTIC`), computes point/arc price elasticity and yield semi-elasticity via duration chain rule, and solves primary-issuance market-clearing price and yield.
4. **Interfaces (`src/cli.py`, `src/api.py`, `src/benchmarks.py`)**: One-command CLI runner, REST microservice, and latency/throughput benchmark harness.

## One-Command Execution

```bash
# Local Python (executes end-to-end portfolio valuation, elasticity clearing & 10k-bond benchmark)
python -m src.cli run

# Or via Makefile
make run
```

## Docker Execution (Reproducible Pinned Build)

```bash
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine
```

## Automated Test & Invariant Suite

```bash
python -m unittest discover -s tests -v
```

## REST API Service

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Endpoints: `GET /health`, `POST /price`, `POST /ytm`, `POST /batch-price`, `POST /elasticity`.
