# FactorLibrary: Production-Grade Quantitative Futures Factor Mining & Backtesting Platform

> The [v3.1 plan](quantenv_factorlibrary_fusion_blueprint.md) describes proposed changes. Use the current Python package and six-domain CLI. The [audit](docs/quantenv_fusion_blueprint_audit.md) documents limitations in the default stock benchmark, portfolio grouping and position feedback.

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![PyO3](https://img.shields.io/badge/PyO3-0.22+-blue)](https://pyo3.rs/)
[![Polars](https://img.shields.io/badge/Polars-1.0+-CD792C?logo=polars&logoColor=white)](https://pola.rs/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-008080)](https://lightgbm.readthedocs.io/)
![License](https://img.shields.io/badge/License-MIT-green.svg)

<h3>Blazing-Fast Rust Native Core × Modern Python Scientific Computing Ecosystem</h3>
<p><b>High-Frequency Microstructure Features → DSL Symbolic Expressions → Strongly-Typed Genetic Programming (STGP) Mining → SQLite Factor Asset Lifecycle Registry → Purged Walk-Forward ML Synthesis → Zero Look-Ahead Bias & Discrete Futures Execution Backtesting</b></p>

[中文主手册 (README.md)](README.md) | [中文镜像 (README.zh-CN.md)](README.zh-CN.md)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Architecture & Data Flow](#architecture--data-flow)
- [Key Features](#key-features)
- [Quickstart & Installation](#quickstart--installation)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Pre-Commit Quality Verification](#2-pre-commit-quality-verification)
- [Data Pipeline & Panel Construction](#data-pipeline--panel-construction)
  - [1. Raw Data Assets](#1-raw-data-assets)
  - [2. Data Auditing](#2-data-auditing)
  - [3. Building Standard Research Panels](#3-building-standard-research-panels)
- [End-to-End One-Click Pipeline (CLI)](#end-to-end-one-click-pipeline-cli)
  - [Scenario A: Quick Single-Factor Backtest](#scenario-a-quick-single-factor-backtest)
  - [Scenario B: Factor Library Synthesis Backtest](#scenario-b-factor-library-synthesis-backtest)
  - [Scenario C: STGP Mining + ML Synthesis Pipeline](#scenario-c-stgp-mining--ml-synthesis-pipeline)
  - [Interpreting Experiment Artifacts](#interpreting-experiment-artifacts)
- [Six-Domain CLI](#six-domain-cli)
- [Python SDK Core API & Programming Paradigm](#python-sdk-core-api--programming-paradigm)
  - [1. Panel Memory Container (`factorlib.core.panel`)](#1-panel-memory-container-factorlibcorepanel)
  - [2. DSL Syntax Sugar & Static Checking (`factorlib.core.dsl`)](#2-dsl-syntax-sugar--static-checking-factorlibcoredsl)
  - [3. Rust Native Engine (`factorlib_core.Engine`)](#3-rust-native-engine-factorlib_coreengine)
  - [4. SQLite Factor Registry (`factorlib.core.registry`)](#4-sqlite-factor-registry-factorlibcoreregistry)
  - [5. Portfolio Optimization & Futures Backtesting](#5-portfolio-optimization--futures-backtesting)
- [High-Performance Operators Cheat Sheet](#high-performance-operators-cheat-sheet)
- [Strict Anti-Lookahead Guarantee & Trading Semantics](#strict-anti-lookahead-guarantee--trading-semantics)
- [Repository Structure](#repository-structure)
- [Phase 2 Stock Market Adapter & Cross-Platform Backtesting](#phase-2-stock-market-adapter--cross-platform-backtesting)

---

## Overview

**FactorLibrary** is an industrial-grade factor mining, evaluation, and backtesting platform engineered specifically for Chinese commodity and index futures markets. It strictly follows the decoupling design principle of a **Market-Agnostic Calculation Kernel (`Core`)** and a **Market Adapter Layer (`MarketAdapter`)**. The computational hot-paths are implemented in native Rust and exposed to Python via PyO3, while the high-level research workflows are built in modern Python.

From microstructure feature extraction and execution price modeling (VWAP) to algebraic AST normalization, Strongly-Typed Genetic Programming (STGP) automated mining, five-step admission filtering, Purged Walk-Forward machine learning synthesis, and realistic discrete contract backtesting, the entire system guarantees **zero look-ahead bias** and delivers high-throughput evaluation of millions of expressions.

---

## Architecture & Data Flow

```mermaid
flowchart TD
    subgraph DataLayer["1. Data Pipeline & Adapter (factorlib.markets.futures.etl)"]
        Raw["Raw Ricequant Parquet (exports/ Read-Only)"]
        ETL["Polars Streaming ETL & Microstructure Features"]
        Derived["Standardized Research Panel (data/derived/futures/v1)"]
        Raw --> ETL --> Derived
    end

    subgraph RustCore["2. Rust Native Kernel (factorlib_core)"]
        PanelMem["T x N Fortran-Order Continuous Matrix"]
        AST["AST Parsing / Static Typecheck / Algebraic Canonicalization"]
        LRU["Global Subexpression ahash LRU Cache"]
        RayonEval["Rayon Multithreaded Batch Evaluation"]
        Ops["Vectorized, Incremental & Cross-Sectional Ops"]
        Metrics["RankIC / Quantile Returns / Turnover / Correlation"]
        Derived --> PanelMem
        PanelMem --> RayonEval
        AST --> LRU --> RayonEval --> Ops --> Metrics
    end

    subgraph ResearchFlow["3. Factor Mining & ML Synthesis (factorlib)"]
        STGP["Strongly-Typed Genetic Programming (STGP Multi-Island Topology)"]
        Admission["5-Step Admission Pipeline (ICIR / Turnover / Orthogonal Decorrelation)"]
        Registry[("SQLite Factor Lifecycle Asset Registry (factors.sqlite)")]
        ML["Purged Walk-Forward ML Synthesis (LightGBM/Ridge)"]
        Portfolio["Risk Parity / Ledoit-Wolf Covariance Shrinkage / Rebalance Buffer"]
        STGP <-->|"Batch Eval / Fitness"| RustCore
        STGP --> Admission --> Registry
        Registry --> ML --> Portfolio
    end

    subgraph BacktestEngine["4. Realistic Futures State Machine (factorlib_core::backtest)"]
        TargetW["Target Continuous Weight Matrix W (T x N)"]
        DiscreteLots["Contract Multiplier & Opening 30m VWAP Lot Discretization"]
        Limits["Price Limit Lock & One-Way Circuit Breaker Blocking"]
        RollOver["Contract Rollover Engine (Close Old / Open New / Bilateral Fees)"]
        MTM["Mark-to-Market Accounting & Dynamic Margin Risk Control"]
        Portfolio --> TargetW --> DiscreteLots --> Limits --> RollOver --> MTM
    end

    subgraph Reporting["5. Interactive Diagnostics (runs/)"]
        HTML["Interactive Plotly HTML Diagnostic Report (report.html)"]
        Summary["Financial Performance Metrics Summary (summary.json)"]
        Flow["Daily Mark-to-Market Ledger (equity.csv)"]
        MTM --> HTML
        MTM --> Summary
        MTM --> Flow
    end
```

---

## Key Features

1. **Native Rust Computational Kernel**:
   - Fortran-order $(T, N)$ contiguous memory layout maximizing CPU cache locality and SIMD vectorization;
   - Vectorized operators (including $O(1)$ dual-stack Welford variance/skewness/kurtosis, monotonic deque extrema, cross-sectional ranking);
   - Multi-expression batch evaluation parallelized via Rayon, with global subexpression ahash LRU caching.
2. **Strongly-Typed Genetic Programming (STGP)**:
   - Type-safe node system (`Series`, `Window`, `Constant`, `Bool`), completely preventing invalid syntax and evaluation panics;
   - Supports subtree crossover, point mutation, hoist mutation (bloat control), and ring island migration.
3. **Five-Step Admission Funnel**:
   - Top-$K$ hall-of-fame screening $\to$ validation sign consistency & significance $\to$ turnover constraint $\to$ greedy orthogonal decorrelation ($\max |\rho| < 0.60$) $\to$ atomic registration into SQLite.
4. **SQLite Factor Lifecycle State Machine**:
   - De-duplicated via algebraic canonical fingerprint `canon_hash`;
   - State transition: `candidate` $\to$ `accepted` $\to$ `active` $\to$ `deprecated`;
   - Tracks cross-split (Train/Valid/Test) and multi-horizon ($h \in [1, 3, 5, 10, 20]$) performance metrics.
5. **Purged Walk-Forward ML Synthesis**:
   - Annual expanding and rolling windows with purge and embargo intervals.
   - Cross-sectional MAD winsorization and Rank-Gauss normal transformation;
   - Supports Equal Weight, Rolling ICIR, Ridge regression, and LightGBM ranking models.
6. **Realistic Futures Execution Semantics**:
   - Day $T$ signal generates target weights; execution takes place at Day $T+1$ opening 30-minute volume-weighted average price ($\text{VWAP} = \sum (\text{close} \times \text{volume}) / \sum \text{volume}$);
   - Contract multiplier and lot integer rounding; price limit locks and rollover bilateral fees;
   - Strict Mark-to-Market accounting conservation: $\text{Cash}_d + \sum (\text{lots}_{i,d} \times \text{settle}_{i,d} \times \text{Multiplier}_i) == \text{Equity}_d$.
7. **Comprehensive Pre-Commit Verification Gates**:
   - `bash scripts/verify.sh --all` checks staging data leakage, `uv lock --check`, YAML/TOML syntaxes, Rust `rust-analyzer` / Clippy (zero warnings) / `cargo test` (31 unit & proptests), Python Ruff / Pytest (139 tests), anti-lookahead perturbation audits (2 tests), and 12 CLI `--help` entrypoints.
8. **A-Share Stock Adapter & Unified Zero-Leak Postprocessing**:
   - `StockMarketAdapter` and `StockPanelLoader` reshape `data/raw/stocks/` (5,323 A-shares) into Fortran-order matrices with unified `apply_postprocess_pipeline` enforcement and directional limit-up/limit-down execution simulation (`can_buy_mask` / `can_sell_mask` with forward exit deferral).

---

## Quickstart & Installation

### 1. Environment Setup

Prerequisites: Python 3.12+, Rust toolchain (`rustc >= 1.80`, `cargo`), `uv` or `pip`.

```bash
# 1. Verify Rust toolchain
rustc --version
cargo --version

# 2. Create and activate virtual environment
# Option A (Recommended using uv):
uv venv --python 3.12 .venv
source .venv/bin/activate

# Option B (Using standard python3.12):
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies (including PyTorch DL Alpha extras)
pip install -e ".[dev,dl]"

# 4. Compile and install the Rust extension in release mode
maturin develop --release --manifest-path rust/factorlib_core/Cargo.toml
```

### 2. Pre-Commit Quality Verification

```bash
# Fast sanity check (Format, Linters, Configs)
bash scripts/verify.sh --fast

# Full quality gate verification (Rust Clippy, Python Pytest, Proptests, Anti-Lookahead Audit)
bash scripts/verify.sh --all
```

---

## Data Pipeline & Panel Construction

### 1. Raw Data Assets

The platform reads Ricequant historical futures parquet datasets stored in `exports/` (read-only, ~12.7 GB), including daily bars (`bar_1d/`), 1-minute bars (`bar_1m/`), dominant mapping dictionaries (`dominant_mapping/`), roll yield tables (`roll_yield/`), warehouse stocks (`warehouse_stocks/`), and exchange member rank holdings (`member_rank/`).

### 2. Data Auditing

```bash
# Quick audit
uv run factorlib data audit --quick

# Full audit with generated markdown report
uv run factorlib data audit --output data/derived/futures/audit_report.md
```

### 3. Building Standard Research Panels

```bash
# Quick demo mode (builds 2024-02-01 ~ 2024-03-31)
uv run factorlib data build-futures --quick

# Full historical panel construction (2018-01-01 to 2026-08-31)
uv run factorlib data build-futures --start-date 2018-01-01 --end-date 2026-08-31 --version v1
```

The processed panel is stored under `data/derived/futures/v1/` (`panel_daily.parquet`, `labels.parquet`, `rolls.parquet`, `fields.json`, `meta.json`).

---

## End-to-End One-Click Pipeline (CLI)

`uv run factorlib train pipeline` provides a unified entrypoint for the complete research workflow:

### Scenario A: Quick Single-Factor Backtest

```bash
# Backtest 20-day momentum factor
uv run factorlib train pipeline --factor "pct_change(close, 20)"

# Backtest 20-day time-series Z-Score factor
uv run factorlib train pipeline --factor "ts_zscore(close, 20)"

# Backtest microstructure composite factor
uv run factorlib train pipeline --factor "cs_rank(ts_mean(sub(close, open), 20))"
```

### Scenario B: Factor Library Synthesis Backtest

When `--factor` is omitted, the pipeline queries the SQLite factor registry for all `accepted` factors, applies ML synthesis, and executes realistic backtesting:

```bash
# Equal-weight multi-factor synthesis
uv run factorlib train pipeline --ml-model equal_weight

# Ridge regression walk-forward synthesis
uv run factorlib train pipeline --ml-model ridge

# LightGBM tree-based ranking synthesis
uv run factorlib train pipeline --ml-model lgbm
```

### Scenario C: STGP Mining + ML Synthesis Pipeline

```bash
uv run factorlib train pipeline \
  --run-gp \
  --gp-population 200 \
  --gp-generations 10 \
  --ml-model equal_weight \
  --output-dir runs/my_gp_experiment
```

### Interpreting Experiment Artifacts

Artifacts are automatically stored in `runs/pipeline_YYYYMMDD_HHMMSS/`:
- `report.html`: Interactive Plotly dashboard with equity curve, underwater drawdown chart, monthly returns heatmap, and turnover bars;
- `summary.json`: Comprehensive metrics: `annual_return`, `sharpe`, `max_drawdown`, `calmar`, `daily_turnover_mean`;
- `equity.csv`: Daily mark-to-market accounting ledger;
- `pipeline_summary.json`: Complete execution metadata, timing, and parameters.

---

## Six-Domain CLI

Run `uv run factorlib --help` to list domains. Append `--help` to a subcommand to inspect its options.

| Command | Purpose & Example Usage |
|---|---|
| `scripts/verify.sh` | Pre-commit quality verification gate: `bash scripts/verify.sh --all` |
| `uv run factorlib data audit` | Raw data health check: `uv run factorlib data audit --quick` |
| `uv run factorlib data build-futures` | ETL panel builder: `uv run factorlib data build-futures --quick` |
| `uv run factorlib data download-rq` | Downloads Ricequant A-share daily bars and metadata into `data/raw/stocks/rq/` |
| `uv run factorlib data validate` | Validate panel fields, dates and configuration fingerprints. |
| `uv run factorlib data build-stocks-rq` | Build the Ricequant A-share feature panel. |
| `uv run factorlib data build-stocks-barra` | Build the Barra execution panel and risk store. |
| `uv run factorlib data build-member-ext` | Build futures member position features. |
| `uv run factorlib factor init-seeds` | Registers 4 canonical academic seed factors: `uv run factorlib factor init-seeds` |
| `uv run factorlib factor probe --fixture Volume_Price_2_H5_2` | Run a static probe on the reference factor. |
| `uv run factorlib factor catalog` | Inspect the catalog and registered factors with `--action stats`. |
| `uv run factorlib factor register-pool` | Register the A-share factor pool or check it first with `--probe-only`. |
| `uv run factorlib train gp` | Standalone STGP multi-island mining (supports `--recipe <id>`): `uv run factorlib train gp --market futures --population 500 --generations 30` |
| `uv run factorlib train dl` | PyTorch 1d DL Alpha Purged Walk-Forward trainer (`GRU`/`ST-Attention`/`Gated-MLP`/`TCN`, supports `--recipe <id>`): `uv run factorlib train dl --market futures --arch gru` |
| `uv run factorlib train ml` | Purged Walk-Forward ML synthesis (supports `--recipe <id>`): `uv run factorlib train ml --start-year 2018 --end-year 2026` |
| `uv run factorlib train pipeline` | Unified end-to-end research pipeline: `uv run factorlib train pipeline` |
| `uv run factorlib backtest futures` | Realistic futures backtesting: `uv run factorlib backtest futures --factor "ts_zscore(close, 20)"` |
| `uv run factorlib backtest stocks --fixture Volume_Price_2_H5_2` | Backtest the same reference factor on A-shares. |
| `uv run factorlib audit overfitting` | Run DSR and CSCV/PBO checks with `--returns-csv`, `--returns-parquet` or `--runs`. |
| `uv run factorlib research stocks` | Run the A-share research suite. |
| `uv run factorlib research futures` | Run the futures CTA research suite. |
| `uv run factorlib data build-anon400` | Build the read-only `(F, T, N)` float32 `anon400` memmap cube aligned by date and symbol keys. |
| `uv run factorlib factor xray` | Run Barra CNE5 WLS style/industry XRay, lag decay, and spanning diagnostics on `anon400`. |
| `uv run factorlib factor decode` | Match `anon400` factors against a pure-`rq` Level-1 whitebox dictionary (BH-FDR). |
| `uv run factorlib train ridge-highdim` | Run chunked float64 `X^T X` high-dimensional Ridge training. |
| `uv run factorlib research anon400` | Run Phase 5B empirical suite (`--exp 1|2|3|4`; `R-Exp3b/3c` paused for missing daily weights / 30m volume). |

---

## Python SDK Core API & Programming Paradigm

### 1. Panel Memory Container (`factorlib.core.panel`)

```python
from factorlib.core.panel import Panel

panel = Panel.load("data/derived/futures/v1")
print(f"Shape: {panel.T} days x {panel.N} symbols")
close_matrix = panel.get_field("close")  # (T, N) Fortran-order float64
mask = panel.mask  # (T, N) bool tradable universe mask
```

### 2. DSL Syntax Sugar & Static Checking (`factorlib.core.dsl`)

```python
from factorlib.core.dsl import F, validate_expr

# Object-oriented operator chaining with operator overloading
alpha = (F("close") - F("open")).ts_mean(20).cs_rank()

# Static typechecking & anti-lookahead verification
res = validate_expr(str(alpha), available_fields=list(panel.fields.keys()))
assert res["valid"], "Expression is type-safe and lookahead-free!"
```

### 3. Rust Native Engine (`factorlib_core.Engine`)

```python
# Direct conversion into Rust Engine without memory copying
engine = panel.to_rust_engine(cache_mb=128, n_threads=4)

# Sub-millisecond single expression evaluation
scores = engine.eval("ts_zscore(close, 20)")

# Multi-expression batch evaluation parallelized across all CPU cores
batch_results = engine.eval_batch(["ts_mean(close, 5)", "ts_std(close, 20)"])
```

### 4. SQLite Factor Registry (`factorlib.core.registry`)

```python
from factorlib.core.registry import FactorRegistry

registry = FactorRegistry("data/registry/factors.sqlite")
accepted = registry.list_factors(status="accepted")
for f in accepted:
    print(f"ID {f.id}: {f.canon_expr} (sign={f.sign}, source={f.source})")
```

### 5. Portfolio Optimization & Futures Backtesting

```python
import yaml
from factorlib.core.backtest import run_backtest
from factorlib.core.portfolio import build_portfolio_weights
from factorlib.core.report import generate_html_report
from factorlib.markets.futures.adapter import FuturesMarketAdapter

with open("configs/futures/backtest.yaml", encoding="utf-8") as f:
    bt_cfg = yaml.safe_load(f)
adapter = FuturesMarketAdapter(fees_path="configs/futures/fees.yaml")

weights = build_portfolio_weights(
    scores=scores, returns=panel.fields["close"], mask=panel.mask, config=bt_cfg["portfolio"]
)
result = run_backtest(panel=panel, weights=weights, config=bt_cfg, adapter=adapter)

print(
    f"Sharpe: {result.metrics['sharpe']:.2f}, Max Drawdown: {result.metrics['max_drawdown']:.2%}"
)
generate_html_report(result, output_path="runs/report.html")
```

---

## High-Performance Operators Cheat Sheet

| Category | Count | Operators & Signatures |
|---|:---:|---|
| **Elementwise Unary** | 12 | `neg(x)`, `abs(x)`, `sign(x)`, `inv(x)`, `slog(x)`, `ssqrt(x)`, `square(x)`, `cube(x)`, `sigmoid(x)`, `tanh(x)`, `relu(x)`, `atan(x)` |
| **Elementwise Binary** | 8 | `add(x, y)`, `sub(x, y)`, `mul(x, y)`, `div(x, y)`, `max2(x, y)`, `min2(x, y)`, `hypot(x, y)`, `copysign(x, y)` |
| **Scalar Constant** | 6 | `addc(x, c)`, `subc(x, c)`, `mulc(x, c)`, `divc(x, c)`, `spow(x, c)`, `clip(x, c)` |
| **Time-Series Rolling** | 25 | `delay(x, d)`, `delta(x, d)`, `pct_change(x, d)`, `log_return(x, d)` ($O(1)$ ring buffer)<br>`ts_mean`, `ts_sum`, `ts_var`, `ts_std` ($O(1)$ dual-stack Welford)<br>`ts_skew`, `ts_kurt` (incremental moments)<br>`ts_min`, `ts_max`, `ts_argmax`, `ts_argmin` ($O(1)$ monotonic deque)<br>`ts_rank`, `ts_zscore`, `ts_mad`, `ts_decay_linear`, `ts_ema`<br>`ts_corr`, `ts_cov`, `ts_beta` ($O(1)$ bivariate Welford)<br>`ts_wmean`, `ts_sharpe` |
| **Cross-Sectional** | 9 | `cs_rank(x)`, `cs_zscore(x)`, `cs_scale(x)`, `cs_demean(x)`, `cs_winsorize(x)`, `cs_mad(x)`, `cs_quantile(x, q)`, `cs_neutralize(x, g)` |
| **Grouping/Sector** | 3 | `group_rank(x, g)`, `group_demean(x, g)`, `group_zscore(x, g)` |
| **Logical/Conditional** | 5 | `gt(x, y)`, `lt(x, y)`, `gt_const(x, c)`, `lt_const(x, c)`, `if_else(cond, x, y)` |

---

## Strict Anti-Lookahead Guarantee & Trading Semantics

1. **Temporal Causality**: Day $T$ signals only consume data known up to 15:00 close on Day $T$. Static typechecker forbids negative shifts (`delay(x, -1)`) and future target labels.
2. **Execution Price**: Execution strictly uses the opening 30-minute volume-weighted average price at Day $T+1$:
   $$\text{VWAP}_{T+1} = \frac{\sum_{t=1}^{30} (\text{close}_t \times \text{volume}_t)}{\sum_{t=1}^{30} \text{volume}_t}$$
3. **Contract Rollover**: Follows `rule=3` (excluding delivery month illiquidity). Closing old contract and opening new contract are processed independently with bilateral commission and slippage.
4. **Purged Walk-Forward ML** — Allow at least h trading days and verify that every training target has matured before the next model freeze.
5. **Mark-to-Market Accounting Identity**:
   $$\text{Cash}_d + \sum_{i=1}^N (\text{lots}_{i,d} \times \text{settle}_{i,d} \times \text{Multiplier}_i) == \text{Equity}_d$$

---

## Repository Structure

```text
FactorLibrary/
├── python/factorlib/             # Main Python scientific algorithm package
│   ├── cli/                      # Six-domain CLI
│   ├── research/                 # Cross-market research workflows
│   ├── core/                     # Panel, DSL, evaluation, portfolio, backtesting, registry
│   ├── gp/                       # Strongly-Typed Genetic Programming (STGP) engine
│   ├── ml/                       # Purged Walk-Forward machine learning synthesis
│   └── markets/                  # Market adapters (futures ETL, stocks adapter & StockPanelLoader)
├── rust/factorlib_core/          # Native Rust calculation engine
│   ├── src/ops/                  # Vectorized and incremental operators
│   ├── src/expr/                 # AST parser, static typecheck, canonicalization, LRU cache
│   ├── src/metrics/              # Fast metrics (RankIC, quantile returns, turnover, correlation)
│   └── src/backtest/             # Futures realistic discrete execution state machine
├── configs/futures/              # Production YAML configurations
├── scripts/                      # verify.sh only
├── tests/python/                 # Automated pytest suite (139 tests + 2 perturbation tests)
├── docs/                         # Technical documentation, code audit report & API reference
└── pyproject.toml                # Project metadata and dependencies
```

---

## Phase 2 & Phase 3 Dual-Market Profile, DL Alpha & Cross-Platform Backtesting

Chinese A-share stock evaluation, PyTorch 1d DL Alpha, and cross-platform FactorLab MCP reconciliation are fully integrated under the unified `MarketProfile` architecture:
- **A-Share Profile & Rust Execution Kernel (`StocksProfile`, `rust/factorlib_core/src/backtest/stocks.rs`)**: 1 lot = 100 shares, multiplier 1.0, zero leverage, asymmetric stamp duty on sells, T+1 settlement lock, and `can_buy_mask` / `can_sell_mask` limit-up/limit-down blocking;
- **A-share data** — The `stocks/rq` research panel and `stocks/barra` execution panel use separate clocks. Signals cross the two grids through `SignalBridge`.
- **PyTorch 1d DL Alpha & 3-Gate Admission (`factorlib.dl`, `rust/factorlib_core/src/metrics/spanning.rs`)**: Supports `Gated-MLP`, `GRU`, `1D-TCN`, and `Spatio-Temporal Attention` ($O(N \cdot M)$ Market-Guided Routing for A-shares) with Purged Walk-Forward seed bagging, `.npz` OOS materialization, and 3-gate admission auditing (Corr < 0.60, Rust MGS2 Spanning orthogonal residual $t$-stat, and Layer-2 Walk-Forward synthesis ablation $\Delta\text{Sharpe}$);
- **FactorLab reference** — Use `Volume_Price_2_H5_2` to check operator and postprocessing parity. Historical performance figures use different price clocks.
- **Phase 5A/5B (`anon400` Empirical Fusion Study)** — Added standalone `markets/stocks/anon400/{cube,xray,decoder,models}.py` and `research/anon400_suite.py` with the 5 CLI commands above. See [stocks_anon400_fusion_report.md](docs/research/stocks_anon400_fusion_report.md) for verified receipts: `R-Exp1` (including `14/400` total and `7/400` idio half-lives marked unestimable), `R-Exp2` (signal + `quantile_top20_ex_ante` net IR), `R-Exp3a`, and `R-Exp4` (`wrote_formal_registry=false`, `2025–2026` historical holdout) are completed; `R-Exp3b` (plus Barra QP constituent-weight enhancement) and `R-Exp3c` (morning 30m capacity) are paused due to insufficient data.

---

## License & Contribution

- Licensed under the MIT License.
- Pre-commit verification gate: `bash scripts/verify.sh --all`.
- Git commit message format: `<type>(<scope>): <subject>` (e.g. `feat(factor): add cross-sectional RankIC operator`).
