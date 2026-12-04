**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Harshil Bisarya
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai 23BCE1014
**GitHub Repository Link:** https://github.com/HarshilB7/bond-pricing-engine
**Target Commit Hash:** 3c61f7f466164ab4ddae1dadc7230e08ecf7f847  

## 1. Problem Definition
Institutional fixed-income platforms require deterministic, auditable bond valuation across heterogeneous term-sheet conventions, zero-coupon curves, and primary-issuance demand dynamics. Small discrepancies in day-count fractions, stub periods, or floating-point rounding violate financial parity and risk limits, while naive scalar loops fail portfolio-scale latency SLAs. The objective is a unified engine delivering both 28-digit `Decimal` exactness and high-throughput batch analytics, alongside primary-market price elasticity of demand clearing.

## 2. Solution Approach with Use Case
1. **Term-Sheet Ingestion**: Users submit structured `BondTermSheet` definitions (fixed, zero-coupon, step-up, capped/floored FRNs, amortizing, stub rules) via CLI or FastAPI.
2. **Schedule & Accrued Generation**: The engine deterministically resolves unadjusted accrual periods, applies business-day roll conventions, and computes exact period day-count fractions.
3. **Valuation & Risk**: Users price against yield (`price_from_yield`), solve YTM (`yield_to_maturity`), price against a zero-coupon curve with Z-spread (`price_from_curve`, `z_spread`), or price 10,000+ bonds simultaneously (`BatchBondPricer`).
4. **Primary Issuance Clearing**: Issuers supply a `DemandCurve` and target issuance quantity; the engine solves the market-clearing clean price, implied YTM, point elasticity, and yield semi-elasticity.

**Decision Trade-Off**: Splitting into a `Decimal` scalar core and a `NumPy` `float64` batch engine avoids sacrificing numerical auditability for speed; both share the exact same schedule/time compilation step.

## 3. User Interface Design
A `rich`-formatted CLI (`python -m src.cli run`) renders portfolio valuation tables, curve/Z-spread diagnostics, elasticity clearing summaries, and benchmark percentiles. A FastAPI REST service (`src/api.py`) exposes typed JSON endpoints (`/price`, `/ytm`, `/batch-price`, `/elasticity`, `/health`) with Pydantic v2 schema validation.

## 4. System Architecture & Technical Approach
- **Day-Count & Schedule (`src/conventions.py`, `src/schedule.py`)**: Implements `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA` (year-boundary leap split), `ACT/ACT_ICMA`, `30/360_US` (Feb EOM rules), and `30E/360`. Cash flows are generated deterministically with `dateutil.relativedelta` and EOM preservation.
- **Pricing & Solvers (`src/pricing.py`)**:
  $$P_{\text{dirty}} = \sum_{i=1}^{N} CF_i \left(1 + \frac{y}{m}\right)^{-m t_i}, \quad P_{\text{clean}} = P_{\text{dirty}} - AI$$
  Analytical Macaulay/Modified duration and convexity provide exact derivatives $\frac{\partial P}{\partial y} = -P_{\text{dirty}} D_{\text{mod}}$ for safeguarded Newton-Raphson YTM solving with bisection fallback. `BatchBondPricer` packs heterogeneous schedules into contiguous `(N, max_cf)` `float64` NumPy arrays for vectorized SIMD evaluation.
- **Elasticity (`src/elasticity.py`)**: Supports constant-elasticity, linear, and logistic demand curves, linking point elasticity $\varepsilon_D = \frac{P}{Q}\frac{dQ}{dP}$ to yield semi-elasticity via modified duration.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants verified in `tests/`:
1. **Clean/Dirty Parity**: $P_{\text{dirty}} = P_{\text{clean}} + AI$ across all conventions.
2. **Par Bond Parity**: On coupon dates, $y = c \implies P_{\text{clean}} = \text{Notional}$.
3. **Monotonicity & Convexity**: $\frac{\partial P}{\partial y} < 0$ and $\frac{\partial^2 P}{\partial y^2} > 0$ for positive cash flows, with second-order Taylor bound verification.
4. **Principal Conservation**: $\sum \text{principal}_i = \text{Notional}$ and final remaining notional $= 0$.
5. **Round-Trip Exactness**: YTM and Z-spread solvers invert pricing to $< 10^{-10}$ (including negative yields down to $-1.5\%$).
6. **Scalar-vs-Batch Parity & Determinism**: Identical outputs across runs; scalar-vs-batch difference $< 10^{-7}$.

Edge cases tested: leap-year `Feb 29` 30/360 rules, month-boundary Modified Following rollbacks, short/long front stubs, FRN floor/cap clamping, and invalid term-sheet rejection.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows (Python 3.13.2, NumPy 2.2.4, 10,000 heterogeneous bonds, 15 repeated batch runs):
- **Batch Compile Time**: `3,144.02 ms`
- **Batch Price Latency (p50)**: `16.32 ms` (`1.632 us/bond` p50, `2.001 us` p95, `2.067 us` p99)
- **Batch YTM Solve (10,000 bonds)**: `69.08 ms`
- **Throughput & Speedup**: `612,584 bonds/sec` (`387.5x` speedup vs. scalar `Decimal`)
- **Max Scalar-vs-Batch Parity Error**: `6.10e-08`
- **Automated Tests**: `22/22` unit, edge-case, API, and invariant tests passing in `0.318s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off**: Padded `(N, max_cf)` dense arrays waste memory when one 30-year monthly bond (`360` CFs) is batched with 2-year annual bonds (`2` CFs).
- **10x Bottleneck (100k+ bonds)**: Schedule compilation in pure Python (`3.14s` per 10k bonds) dominates end-to-end latency.
- **Remediation**: Cache compiled cash-flow tensors by term-sheet hash, bucket bonds by maturity/frequency to eliminate padding waste, and offload schedule generation to Cython/Rust or multiprocessing workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Antigravity AI coding assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaw & Fix**: During initial design of `ACT/ACT_ICMA` time-to-maturity inside `_compute_accrued_and_times`, computing `year_fraction(settlement_date, cf.accrual_end, ACT_ACT_ICMA)` directly with a single-period reference caused multi-year cash flows to scale linearly against a single coupon period's day count rather than exact semi-annual/annual periods, breaking par-bond parity ($P_{\text{clean}} \neq 100$ when $y = c$). We diagnosed this and added explicit periodic counting `(rem_days / per_days + k) / freq` for `ACT/ACT_ICMA`, restoring par-bond parity to `< 1e-10`.
