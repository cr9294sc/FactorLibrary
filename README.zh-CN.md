# FactorLibrary: 双市场量化因子挖掘、深度学习 (DL Alpha) 与实盘回测平台

> 本文档为中文主手册精简镜像。最新完整版请参阅 [README.md](README.md)。

> [QuantENV × FactorLibrary v3.1 执行计划](quantenv_factorlibrary_fusion_blueprint.md) 记录待实施的重构。当前使用 Python 包和六域 CLI。A 股自动基准、分组掩码与持仓反馈有已知限制，见[审计记录](docs/quantenv_fusion_blueprint_audit.md)。

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![PyO3](https://img.shields.io/badge/PyO3-0.22+-blue)](https://pyo3.rs/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Polars](https://img.shields.io/badge/Polars-1.0+-CD792C?logo=polars&logoColor=white)](https://pola.rs/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-008080)](https://lightgbm.readthedocs.io/)
![License](https://img.shields.io/badge/License-MIT-green.svg)

<h3>极速 Rust 原生计算内核 × 现代 Python 科学计算与 PyTorch 生态</h3>
<p><b>双市场数据 → 因子研究与合成 → 组合优化 → Rust 撮合与报告</b></p>

</div>

---

## 目录 (Table of Contents)

- [平台简介](#平台简介)
- [核心架构与数据流](#核心架构与数据流)
- [八大核心特性](#八大核心特性)
- [快速上手](#快速上手)
  - [1. 环境安装与构建](#1-环境安装与构建)
  - [2. 提交前门禁快速验证](#2-提交前门禁快速验证)
- [数据管理与面板构建](#数据管理与面板构建)
- [端到端一键流水线 (CLI)](#端到端一键流水线-cli)
- [六域 CLI 使用指南](#六域-cli-使用指南)
- [Python SDK 核心编程范式](#python-sdk-核心编程范式)
- [68 项高性能算子速查表](#68-项高性能算子速查表)
- [严密防未来函数与交易语义规范](#严密防未来函数与交易语义规范)
- [配置文件索引与规范](#配置文件索引与规范)
- [代码库目录导航](#代码库目录导航)
- [A 股股票市场适配与全市场回测对账 (Phase 2 已可用)](#a-股股票市场适配与全市场回测对账-phase-2-已可用)

---

## 平台简介

**FactorLibrary** 是一个专为中国商品与股指期货市场打造的工业级量化因子挖掘与实盘回测平台。平台严格遵循「**市场无关计算内核（Core）**」与「**市场适配层（MarketAdapter）**」的绝对解耦设计原则，核心热路径采用 Rust 原生实现并通过 PyO3 导出为极速扩展库，上层采用 Python 构建灵活强大的量化研究全生命周期工作流。

系统全流程实现**严密防未来函数**因果对齐机制，从原始微观高频行情流式清洗、VWAP 撮合价提取，到 AST 代数化简、强类型遗传规划（STGP）批量挖掘、五步准入漏斗、Purged Walk-Forward 机器学习多因子合成，直至手数离散化实盘语义回测与交互式 Plotly HTML 报告产出，支持百代万级表达式高并发快速评估。同时预留了完整的 A 股股票市场扩展适配接口规范。

---

## 核心架构与数据流

```mermaid
flowchart TD
    subgraph DataLayer["1. 数据管道与市场适配 (factorlib.markets.futures.etl)"]
        Raw["米筐原始 Parquet (exports/ 只读)"]
        ETL["Polars 流式清洗与微结构特征提取"]
        Derived["标准化研究面板 (data/derived/futures/v1)"]
        Raw --> ETL --> Derived
    end

    subgraph RustCore["2. Rust 极速计算内核 (factorlib_core)"]
        PanelMem["T x N Fortran 列优先连续内存矩阵"]
        AST["AST 词法语法解析 / 静态类型检查 / 代数化简"]
        LRU["全局子表达式 ahash LRU 缓存"]
        RayonEval["Rayon 多核批并行求值引擎"]
        Ops["68 项向量化、增量时序与截面算子"]
        Metrics["RankIC / 分位收益 / 换手率 / 相关性矩阵"]
        Derived --> PanelMem
        PanelMem --> RayonEval
        AST --> LRU --> RayonEval --> Ops --> Metrics
    end

    subgraph ResearchFlow["3. 因子挖掘与机器学习流 (factorlib)"]
        STGP["强类型遗传规划 (STGP 环形多岛拓扑迁移)"]
        Admission["五步准入漏斗 (ICIR / 换手率 / 贪心正交去相关)"]
        Registry[("SQLite 因子资产全生命周期注册库 (factors.sqlite)")]
        ML["Purged Walk-Forward 机器学习多因子合成 (LightGBM/Ridge)"]
        Portfolio["风险平价 / Ledoit-Wolf 协方差收缩 / 调仓缓冲带"]
        STGP <-->|"批求值 / 适应度"| RustCore
        STGP --> Admission --> Registry
        Registry --> ML --> Portfolio
    end

    subgraph BacktestEngine["4. 期货实盘语义向量化回测 (factorlib_core::backtest)"]
        TargetW["目标连续权重矩阵 W (T x N)"]
        DiscreteLots["合约乘数与开盘真实 VWAP 离散化为整数手"]
        Limits["涨跌停锁死与单边市禁止开平仓"]
        RollOver["换月展期状态机 (平旧开新 / 双边交易费与滑点)"]
        MTM["逐日盯市 (Mark-to-Market) 记账与动态保证金风控"]
        Portfolio --> TargetW --> DiscreteLots --> Limits --> RollOver --> MTM
    end

    subgraph Reporting["5. 可视化诊断与资产追踪 (runs/)"]
        HTML["交互式 Plotly HTML 诊断报告 (report.html)"]
        Summary["财务绩效指标汇总 (summary.json)"]
        Flow["每日逐日记账流水 (equity.csv)"]
        MTM --> HTML
        MTM --> Summary
        MTM --> Flow
    end
```

---

## 八大核心特性

1. **Rust 原生极速计算内核**：
   - 基于连续内存的 $(T, N)$ Fortran-order 列优先宽矩阵，极致发挥 CPU L1/L2 缓存与 SIMD 向量化性能；
   - 68 项算子（包含时序增量 Welford $O(1)$ 均值/方差、单调队列极值、横截面百分比排名与板块中性化）；
   - 多表达式通过 Rayon 释放全部多核并发，全局子表达式 LRU 缓存避免重复求值。
2. **强类型遗传规划（STGP）批量因子挖掘**：
   - 强类型节点系统（`Series`, `Window`, `Constant`, `Bool`），从语法树生成期杜绝类型畸变与无效求值；
   - 支持交叉、子树变异、点变异、提升突变（Hoist Mutation 强力抑制代码膨胀）与环形多岛拓扑迁移。
3. **五步自动化准入漏斗管线**：
   - Top-K 名人堂初筛 $\to$ 验证集同向显著性约束 $\to$ 截面换手率软门槛 $\to$ 贪心正交去相关（$\max |\rho| < 0.60$） $\to$ 原子化入库。
4. **SQLite 因子资产全生命周期状态机**：
   - 基于唯一代数指纹 `canon_hash` 精确去重，四阶段生命周期流转：`candidate` $\to$ `accepted` $\to$ `active` $\to$ `deprecated`；
   - 完备记录实验批次轨迹（`run_tracker`）与跨样本段（Train/Valid/Test）多预测期数（1, 3, 5, 10, 20）评估指标。
5. **Purged Walk-Forward 机器学习多因子合成**：
   - 支持按年扩展与滚动重训。隔离至少 h 个交易日，研究时还需核对目标收益的实际成熟时刻。
   - 截面中位数极值截断（MAD Winsorization）与排序高斯化（Rank Gauss）；
   - 支持 Equal Weight、Rolling ICIR、Ridge 与 LightGBM 截面排序回归。
6. **期货实盘交易语义向量化回测**：
   - 统一遵循米筐 `trading_date`，信号基于 $T$ 日收盘生成，执行于 $T+1$ 开盘后首 30 分钟真实成交价 $\text{VWAP} = \sum(\text{close} \times \text{volume}) / \sum \text{volume}$；
   - 目标连续权重动态转为品种整数手数；
   - 涨跌停锁死阻断、换月平旧开新双边手续费与滑点、动态保证金超限强平阻断；
   - 严格满足每日盯市记账恒等式：$\text{Cash}_d + \sum (\text{lots}_{i,d} \times \text{settle}_{i,d} \times \text{Multiplier}_i) == \text{Equity}_d$。
7. **全资产交付与质量认证门禁体系**：
   - 内置 `bash scripts/verify.sh --all`，涵盖暂存区数据安全审计、`uv lock --check`、YAML/TOML 配置校验、Rust 零警告 Clippy / `cargo test`（31 项）、Python Ruff / Pytest（139 项）与因果摄动防未来函数审计（2 项）。
8. **双市场 `MarketProfile`、PyTorch `1d` DL Alpha 与三关准入**：
   - `FuturesProfile` 与 `StocksProfile` 分别接入期货和 A 股。股票研究使用独立的 `stocks/rq` 和 `stocks/barra` 面板。
   - 提供 `factorlib.dl` PyTorch 滚动样本外训练管线（`GRU` / `Spatio-Temporal Attention` / `Gated-MLP` / `1D-TCN`）与 Rust MGS2 `spanning_test` 正交残差三关准入审计。

---

## 快速上手

### 1. 环境安装与构建

推荐使用现代 Python 包管理器 `uv`（或原生 `python3.12 -m venv`）配合 Rust 工具链（`rustup` / `cargo`）：

```bash
# 1. 确保 Rust 工具链就绪 (rustc >= 1.80)
rustc --version
cargo --version

# 2. 创建并激活 Python 3.12 虚拟环境
uv venv --python 3.12 .venv
source .venv/bin/activate

# 3. 安装 Python 核心依赖、开发套件与 PyTorch DL Alpha 扩展
pip install -e ".[dev,dl]"

# 4. 编译并挂载 Rust 核心扩展库 (release 极速模式)
maturin develop --release --manifest-path rust/factorlib_core/Cargo.toml
```

### 2. 提交前门禁快速验证

安装完成后，可立即执行门禁脚本快速检验环境与依赖完整性：

```bash
# 快速静态校验 (格式、Lint 与配置检查)
bash scripts/verify.sh --fast

# 全量门禁认证 (含 uv lock、Rust 测试、Python 单元测试、因果摄动审计与 CLI 体检)
bash scripts/verify.sh --all
```

---

## 六域 CLI 使用指南

[六域 CLI](python/factorlib/cli/) 提供统一入口，[研究模块](python/factorlib/research/) 负责跨市场研究编排。`scripts/` 仅保留 `verify.sh`。完整命令见 [API 手册](docs/api_reference.md#4-六域-cli)。

```bash
# 期货原始数据审计、构建与校验
uv run factorlib data audit --quick
uv run factorlib data build-futures --quick
uv run factorlib data validate --market futures

# 查看过拟合审计与分市场研究参数
uv run factorlib audit overfitting --help
uv run factorlib research stocks --help
uv run factorlib research futures --help
```

```bash
# 1. 种子因子评估入库
uv run factorlib factor init-seeds --panel data/derived/futures/v1 --db data/registry/factors.sqlite

# 2. 强类型遗传规划独立挖掘 (支持 --recipe <id>)
uv run factorlib train gp --market futures --population 500 --generations 30 --islands 4 --seed 42

# 3. PyTorch 1d 深度学习因子滚动训练 (支持 --recipe <id>)
uv run factorlib train dl --market futures --arch gru --seq-len 20 --epochs 12 --n-seeds 3

# 4. Purged Walk-Forward 机器学习独立合成 (支持 --recipe <id>)
uv run factorlib train ml --market futures --start-year 2018 --end-year 2026 --purge-window 5

# 5. 期货实盘向量化回测
uv run factorlib backtest futures --factor "ts_zscore(close, 20)"

# 6. 代码质量认证门禁
bash scripts/verify.sh --all

# 7. A 股黄金因子静态探针与回测
uv run factorlib factor probe --fixture Volume_Price_2_H5_2
uv run factorlib backtest stocks --fixture Volume_Price_2_H5_2

# 8. Phase 5 匿名因子库 (anon400) 工程管线与实证研究入口
uv run factorlib data build-anon400 --help
uv run factorlib factor xray --help
uv run factorlib factor decode --help
uv run factorlib train ridge-highdim --help
uv run factorlib research anon400 --help  # 支持 --exp 1|2|3|4
```

---

## Python SDK 核心编程范式

```python
from factorlib.core.backtest import run_backtest
from factorlib.core.dsl import F, validate_expr
from factorlib.core.panel import Panel
from factorlib.core.portfolio import build_portfolio_weights
from factorlib.core.registry import FactorRegistry
from factorlib.core.report import generate_html_report
from factorlib.markets.futures.adapter import FuturesMarketAdapter

# 1. 加载标准化面板
panel = Panel.load("data/derived/futures/v1")

# 2. DSL 语法糖与静态检查
alpha = (F("close") - F("open")).ts_mean(20).cs_rank()
assert validate_expr(str(alpha), available_fields=list(panel.fields.keys()))["valid"]

# 3. 极速 Rust 计算内核求值
engine = panel.to_rust_engine(cache_mb=128, n_threads=4)
scores = engine.eval(str(alpha))

# 4. 组合优化与实盘回测
adapter = FuturesMarketAdapter(fees_path="configs/futures/fees.yaml")
weights = build_portfolio_weights(scores=scores, returns=panel.fields["close"], mask=panel.mask)
result = run_backtest(panel=panel, weights=weights, adapter=adapter)

print(
    f"夏普比率: {result.metrics['sharpe']:.2f}, 最大回撤: {result.metrics['max_drawdown']:.2%}"
)
generate_html_report(result, output_path="runs/my_report.html", title="量化因子回测报告")
```

---

## 更多参考文档

- [主手册 (README.md)](README.md)
- [English Documentation (README.en.md)](README.en.md)
- [期货量化平台技术白皮书 (docs/futures_platform_plan.md)](docs/futures_platform_plan.md)
- [QuantENV × FactorLibrary v3.1 执行计划](quantenv_factorlibrary_fusion_blueprint.md)
- [A 股匿名因子实证研究报告 (docs/research/stocks_anon400_fusion_report.md)](docs/research/stocks_anon400_fusion_report.md)（`R-Exp1/3a/4` 与 `R-Exp2` 信号及 `quantile_top20_ex_ante` 组合已完成；`R-Exp3b/3c` 数据不足暂停）
- [平台全模块 API 参考手册 (docs/api_reference.md)](docs/api_reference.md)
- [米筐数据资产字典与规范 (DATA_DOCUMENTATION.md)](DATA_DOCUMENTATION.md)
