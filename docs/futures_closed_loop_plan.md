# FactorLibrary 期货六阶闭环投研平台与双市场统一工作台架构规划

> **文档状态**：M1–M5 全部实施并验收交付（全量自动化门禁与双市场浏览器 E2E 实测通过，详见 [`futures_frontend_testing_report.md`](file:///home/cr9294/repos/FactorLibrary/futures_frontend_testing_report.md)）  
> **编制日期**：2026-11-24  
> **对标基线**：A 股六阶闭环工作台全功能实测（[`frontend_testing_report.md`](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md)）、米筐期货数据规范（[`Ricequant.md`](file:///home/cr9294/repos/FactorLibrary/Ricequant.md)、[`DATA_DOCUMENTATION.md`](file:///home/cr9294/repos/FactorLibrary/DATA_DOCUMENTATION.md)）与 [`AGENTS.md`](file:///home/cr9294/repos/FactorLibrary/AGENTS.md) 六阶闭环契约。

---

## 1. 规划背景与六项核心决策总览

A 股市场已经率先打通「**投资研究（1. Data → 2. Factors → 3. Predictions → 4. Positions）→ 交易执行（5. Orders）→ 绩效监控与反馈调优（6. Returns & Adjustment）**」六阶闭环，并通过了浏览器端到端三大流派实测验收。相比之下，期货模块虽已具备 12.7 GB 米筐原始 Parquet 底座（[`exports/`](file:///home/cr9294/repos/FactorLibrary/DATA_DOCUMENTATION.md)）、v1 ETL 管道（[`python/factorlib/markets/futures/etl/`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/build.py)）以及 Rust 离散手数回测状态机（[`rust/factorlib_core/src/backtest/futures.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs)），但尚未接入六阶闭环工作台，且在合约规格完整性、执行时钟一致性、换月阻断结算与风险归因上仍存在影响回测准确性的关键隐患。

围绕「**回测准确性优先、兼顾最大合理代码复用、严格遵循六阶闭环范式并对齐 A 股前端交互体系**」的目标，经需求深度梳理，确立以下 **6 项核心架构决策**：

| 决策维度 | 最终选定方案 | 核心设计准则与工程约束 |
| :--- | :--- | :--- |
| **1. 数据底座与精度原料** | **纯离线深度增强方案** | 不引入 `rqdatac` 在线增量拉取；充分盘活本地 `exports/`（12.7 GB、2010–2026.08）与 `instruments_info.parquet`（11,265 合约逐合约乘数/保证金），补全全部 97 品种 [`configs/futures/fees.yaml`](file:///home/cr9294/repos/FactorLibrary/configs/futures/fees.yaml) 费率与最小变动价位，并保留保证金安全垫与保守费率兜底。 |
| **2. 撮合时钟与面板口径** | **双执行时钟并存 + 全历史全品种面板** | 在面板内同步预计算两套执行价及对应换月旧合约平仓价：① **交易日首 30m VWAP**（夜盘 21:00–21:30 / 无夜盘 09:00–09:30 / 金融 09:30–10:00）；② **统一日盘开盘 30m VWAP**（商品 09:00–09:30 / 金融 09:30–10:00）。Stage 5 可显式切换（横截面 CS 默认日盘同步，时序 CTA 可选首开盘）；面板补齐至 `2010-01-04 ~ 2026-08-31` 全历史全品种，Stage 1 支持按资产大类与 7 大一级板块动态过滤。 |
| **3. 股期计算模块共用边界** | **业内主流分层复用（共享核心 + 市场插件 + 双独立撮合内核）** | Stage 2（Rust 算子/DSL/Probe/STGP/Registry）与 Stage 3（ML/DL/SignalBridge）完全共用；Stage 4 抽离共享的信号塑形与 CVXPY 凸优化引擎（MOSEK/CLARABEL/OSQP + `StrategyBase` 沙箱），期货以插件形式支持多空杠杆/保证金/6 风格/7 板块约束并保留经典「波动率倒数 + Ledoit-Wolf 目标波动率」规则模式；Stage 5 严格保持 Rust 双独立状态机（[`stocks.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/stocks.rs) vs 升级版 [`futures.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs)）确保逐日盯市与换月会计零误差，共用 [`backtest/common.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/common.rs) 绩效指标与统一 [`BacktestResult`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/backtest.py#L24-L43)。 |
| **4. 策略范式与风控归因体系** | **CS（截面多空）+ TS（时序 CTA）双流派全支持** | 构建严格因果的「期货因子风险模型（市场 + [`compute_futures_styles`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/styles.py#L16-L80) 6 大风格 + 7 大一级板块）」，Stage 3 支持总收益与特质收益双轨标签（`y_h` / `y_idio_h`）；Stage 6 以绝对收益指标（Sharpe/Sortino/Calmar/保证金利用率/杠杆）为主，叠加自建无未来函数「在池等权商品链式指数」对照，完整拆解 14 因子收益归因 + 手续费 + 滑点 + 换月成本 + 特质 Alpha。 |
| **5. 前端页面架构与缺陷修复** | **双市场统一六阶工作台 + 零构建 ES 模块拆分 + 修复 4 项已知问题** | 顶部 Header 新增 `[A 股 | 期货]` 市场切换器；后端新增对称 `/api/futures/closed-loop/*` 接口与 [`FuturesClosedLoopController`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/workbench_server.py)；将 4,926 行单文件 [`index.html`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/index.html) 拆分为零构建原生 ES 模块，同步修复 [`frontend_testing_report.md`](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L84-L96) 记录的 4 项交互与导出问题。 |
| **6. 回测准确性验收标准** | **全套严谨数值、因果与浏览器 E2E 门禁** | 独立 Python Oracle 逐日盯市全账本对账（相对/绝对误差 `< 1e-8`）+ 换月单边市阻断/乘数变更/复权零告警专项测试 + 双时钟因果摄动回归测试 + `scripts/verify.sh --all` + 对标 A 股的期货三大流派端到端浏览器验收矩阵。 |

---

## 2. 现存期货数据与回测引擎精度隐患审计

在制定方案前，已对 `exports/` 原始 Parquet、[`data/derived/futures/v1/`](file:///home/cr9294/repos/FactorLibrary/data/derived/futures/v1/meta.json)、[`configs/futures/fees.yaml`](file:///home/cr9294/repos/FactorLibrary/configs/futures/fees.yaml) 与现有 Rust/Python 回测源码完成实测盘点，共确认 **8 项直接影响回测准确性的关键隐患**：

1. **`configs/futures/fees.yaml` 严重缺口，74/97 品种静默回退错误乘数与保证金**  
   - **实测证据**：`industry_mapping.parquet` 覆盖 97 个期货品种，而 `configs/futures/fees.yaml` 的 `products` 仅配置了 **23 个品种**（`AG, AL, AU, CF, CU, HC, I, IC, IF, IH, IM, J, JM, M, MA, P, PP, RB, RU, SR, TA, Y, ZN`），缺失 **74 个品种**（包含国债 `T, TF, TL, TS`、原油 `SC`、镍 `NI`、锡 `SN`、碳酸锂 `LC`、欧线集运 `EC`、生猪 `LH`、烧碱 `SH`、菜油 `OI`、菜粕 `RM`、纯碱 `SA`、玻璃 `FG`、纸浆 `SP`、燃料油 `FU`、铅 `PB`、纤维板 `FB` 等）。  
   - **危害**：[`FuturesMarketAdapter.contract_spec`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/adapter.py#L48-L62) 仅读取 `fees.yaml` 而完全忽略面板中的逐日 `multiplier` 与 `margin_rate`，导致上述 74 个品种静默回退到 `default`（`multiplier=10.0, margin_rate=0.10, tick_size=1.0`）。例如国债期货实际乘数为 `10,000` / `20,000`、原油 `SC` 为 `1,000`，名义本金、手数与滑点会失真 **100 倍至 2,000 倍**。

2. **忽略逐合约历史乘数变更与跨合约保证金率差异**  
   - **实测证据**：对 `exports/instruments_info/instruments_info.parquet`（11,265 份合约、98 品种）统计显示：
     - **4 个品种发生过历史合约乘数变更**：`FB`（`[10.0, 500.0]`）、`RU`（`[5.0, 10.0]`）、`PB`（`[5.0, 25.0]`）、`FU`（`[10.0, 50.0]`）；
     - **91 个品种存在跨合约保证金率差异**：例如 `ZC`（`0.05 ~ 0.60`）、`J`（`0.05 ~ 0.30`）、`RB`（`0.05 ~ 0.20`）、`T`（`0.02 ~ 0.04`）。
   - **危害**：虽然 [`etl/daily.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/daily.py#L80-L106) 已把逐合约 `multiplier` 与 `margin_rate` 写入面板辅助列，但 [`futures/backtest.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/backtest.py#L80-L96) 与 [`futures.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs#L44-L54) 的 `specs: &[SymbolSpec]` 仍是按品种静态的 1D 标量，换月跨越乘数调整时旧仓与新仓会混用同一乘数，导致资金盈亏计算错误。

3. **换月日单边市/涨跌停阻断导致的跨合约虚假 PnL 漏洞**  
   - **代码定位**：[`rust/factorlib_core/src/backtest/futures.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs#L244-L276) Step 1 在 `is_roll[[d, i]] && current_lots[i] != 0 && !is_unilateral[[d, i]]` 时才平掉旧合约；若换月当日遇单边市（`is_unilateral[[d, i]] == true`）未平仓，Step 6（第 444–471 行）会将仍持有的**旧合约手数**直接用当日**新合约**的 `settle_price[[d, i]]` 计算盯市盈亏，把两个不同到期月合约间的价差跳空错误计入账户净值。

4. **夜盘与纯日盘/金融品种存在 12 小时执行时钟错位**  
   - **代码定位**：[`etl/exec_price.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/exec_price.py#L59-L64) 按品种当日最早分钟时间戳起算 30 分钟窗口。在全品种横截面策略中，带夜盘商品在 $T$ 日晚 21:00–21:30 成交，而无夜盘商品（如 `LH, EC, AP` 等）与金融期货（`IF, IH, IC, IM, T, TF, TL, TS`）在 $T+1$ 日早 09:00–10:00 成交，同一截面的多空腿暴露于截然不同的隔夜外盘风险窗口。

5. **现存 `v1` 面板时间跨度不全且复权对账存在失败告警**  
   - **实测证据**：[`data/derived/futures/v1/meta.json`](file:///home/cr9294/repos/FactorLibrary/data/derived/futures/v1/meta.json#L9-L79) 显示当前 `v1` 仅构建了 `2020-01-02 ~ 2026-08-31`（1,615 交易日、91 品种），未覆盖 `exports/` 中 2010–2019 的训练集与验证集；且 `adjust_verification` 报告 `pass_tolerance: false`（`failures_count: 1`, `max_rel_err: 0.0957`, `fallback_rolls_count: 1`），查实为 `LR`（晚籼稻）在 `2020-07-15` 由 `LR2007` 换月 `LR2011` 时新合约前一日未成交缺 `close`，触发 `k_fallback = true` 令 `k = 1.0`。

6. **郑商所历史特殊数据规则须全链路防呆**  
   - 根据 [`Ricequant.md`](file:///home/cr9294/repos/FactorLibrary/Ricequant.md#L10-L25) 与 [`audit_report.md`](file:///home/cr9294/repos/FactorLibrary/data/derived/futures/audit_report.md#L52-L58)：① `dominant_bar_1m` 存在 5,833,921 根 `volume > 0` 但 `total_turnover == 0` 的分钟 bar，所有 VWAP 与执行价必须严格锁定为 $\sum(\text{close}_m \cdot \text{volume}_m) / \sum \text{volume}_m$，严禁使用 `total_turnover / volume`；② 6 组历史更名品种（`WS→WH`、`WT→PM`、`RO→OI`、`ER→RI`、`ME→MA`、`TC→ZC`）因修改前后合约乘数变动，遵循米筐“作为独立品种处理”约定并依赖流动性筛选自然衔接，严禁跨代码强行裸拼接。

7. **期货撮合内核可观测性与对账模式对比 A 股存在断层**  
   - 对比 [`stocks.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/stocks.rs#L61-L108)，`futures.rs` 缺少逐日细分阻断统计（涨停买阻断 / 跌停卖阻断 / 单边市阻断 / 无成交阻断 / 换月延迟平仓阻断）、`trade_count`、`roll_count`、强平去杠杆触发统计、多空名义暴露拆分，以及「统一单边平费率（`flat_fee_rate`）」对账模式。

8. **前端无期货六阶闭环且存在 4 项已确认交互缺陷**  
   - [`python/factorlib/frontend/index.html`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/index.html)（4,926 行单文件）所有路由与表单字段均硬编码 `/api/stocks/closed-loop/*`，且 [`frontend_testing_report.md`](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L84-L96) 明确暴露了 4 项问题（导出弹窗 `reserve_cash` 语义歧义、Stage 2 Probe 卡片 AST 依赖绑定偏差、GP 后台轮询丢失 PID、Stage 4 纯 LP 模式缺少市场感知单标的权重上限推荐）。

---

## 3. 股期双市场总体架构与计算模块共用边界

### 3.1 总体分层架构图

```mermaid
flowchart TD
    UI["双市场统一六阶前端 (零构建原生 ES 模块 + Top 市场切换)"]
    API["FastAPI 统一服务端 (/api/stocks/closed-loop/* 与 /api/futures/closed-loop/*)"]

    subgraph Core["股期共享核心计算层 (Core Shared Engine)"]
        C2["Stage 2: Rust 算子/DSL/AST 规范化 + 12 步后处理 + Probe + STGP + SQLite Registry"]
        C3["Stage 3: Purged Walk-Forward ML/DL 合成 + SignalBridge 外部信号对齐"]
        C4["Stage 4 共享骨架: optimizer_base (BaseSignalShaper / CvxpySolverRunner / CustomStrategyRunner)"]
        C6["Stage 6 共享评价: common.rs 指标 + evaluate_factor_v4_stats + HTML/3-Tab 导出"]
    end

    subgraph Market["市场插件与风控策略层 (Market Profiles)"]
        S_M["Stocks 插件: rq+Barra 桥接 / Barra 42 因子模型 / BarraPortfolioOptimizer"]
        F_M["Futures 插件: 双执行时钟 ETL / 14 因子期货风险模型 / FuturesPortfolioOptimizer (CS+TS)"]
    end

    subgraph Exec["Stage 5 独立 Rust 高精度撮合状态机"]
        S_R["stocks.rs: T+1 锁仓 / 100 股整手 / 涨跌停停牌阻断 / 非对称与平费率"]
        F_R["futures.rs v2: 动态乘数与保证金矩阵 / 延迟换月旧仓结转 / 单边市阻断 / 逐日盯市"]
    end

    UI --> API
    API --> S_M
    API --> F_M
    S_M --> Core
    F_M --> Core
    S_M --> S_R
    F_M --> F_R
    S_R --> C6
    F_R --> C6
```

### 3.2 业内主流共用边界与接口契约对照

为何不在 Stage 5 强行合并股票与期货回测状态机？在量化工程实践中，股票是**全额现金交付 + 仅多头（或融券）+ 送转除权 + T+1 交收**，而期货是**保证金杠杆交易 + 双向持仓 + 逐日盯市（Mark-to-Market）+ 到期换月平旧开新 + 平今/平昨差异化费率**。强行合并状态机只会堆砌条件分支、破坏会计恒等式的可读性与可审计性。因此采用业内最稳健的「**上游投研共享、组合骨架抽象、底层撮合独立、输出契约统一**」方案：

| 闭环阶段 | 共用策略 | 股期共享资产（Core） | 期货专属扩展（Futures） | 统一契约边界 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data** | 各自独立数据集 + 共享容器 | `core/panel.py` (`Panel`)、`core/extensions.py` | 双时钟 ETL、`instruments_info` 逐合约规格、7 板块/资产大类过滤 | `PanelSpec` 与只读 Fortran 内存矩阵 `(T, N)` |
| **2. Factors** | **完全共用** | `rust/factorlib_core`（算子/AST/缓存）、`core/probe.py`、`gp/`、`core/registry.py` | 期货 DSL 字段（期限结构/仓单/龙虎榜/微观结构）、`compute_futures_styles` 6 风格与 `sector` 7 板块 | `FactorDefinition`、`evaluate_factor_definition` |
| **3. Predictions** | **共用合成引擎 + 市场风险模型** | `ml/`（LightGBM/Ridge/ICIR）、`dl/`、`SignalBridge` | 新增 `markets/futures/risk_model.py`（14 因子期货风险与纯特质标签 `y_idio_h`） | 标准化预测信号矩阵 `(T, N)` + `y_h` / `y_idio_h` |
| **4. Positions** | **共享优化骨架 + 市场约束插件** | 新增 `core/optimizer_base.py`（信号塑形、MOSEK/CLARABEL/OSQP 求解器封装、自定义 `StrategyBase` 沙箱、漂移基类） | 新增 `markets/futures/optimizer.py`（规则波动率平价、Horizon LP、14 因子+保证金 QP/SOCP、CS/TS 模式） | 每日目标权重矩阵 `weights (T, N)` 与单日 `solve-day` 诊断字典 |
| **5. Orders** | **双独立 Rust 状态机** | `rust/factorlib_core/src/backtest/common.rs`、`core/backtest.py` (`BacktestResult`) | 升级 `backtest/futures.rs` 与 `markets/futures/backtest.py`（动态 2D 乘数/保证金、换月阻断延迟结转、双费率模式） | 统一 `BacktestResult`（含 `extras` 扩展字段） |
| **6. Returns & Adjustment** | **共享评价 + 市场归因适配器** | `core/evaluate.py`、`core/report.py`、异步任务追踪基类 | `FuturesClosedLoopController`、在池等权商品基准指数、14 因子+成本归因、YAML/CLI/`futures_strategy.py` 导出 | 统一 KPI、分年度表与 3-Tab 导出结构 |

---

## 4. 六阶闭环详细设计方案

### 4.1 Stage 1 — Data（全历史双执行时钟离线底座）

#### （1）面板跨度与版本规划
- 在 [`configs/futures/data.yaml`](file:///home/cr9294/repos/FactorLibrary/configs/futures/data.yaml) 新增规范配置，支持构建全历史全品种标准面板 `data/derived/futures/v2`（同时兼容 `v1`）：
  - **时间跨度**：`2010-01-04 ~ 2026-08-31`（覆盖 `exports/` 全部 4,045 交易日与 97 个活跃品种，彻底解锁 2011–2018 训练集与 2019–2021 验证集）。
  - **样本隔离红线**：工作台与 GP/ML 管道强制沿用 `2010` 预热、`2011–2018` Train、`2019–2021` Valid、`2022–2026.08` Test 严格切分；跨样本选择需在 UI 明确标示 OOS/IS 区间状态。

#### （2）双执行时钟与旧合约结转字段设计（[`etl/exec_price.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/exec_price.py) & [`etl/fields.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/fields.py)）
在单次按月流式遍历 `bar_1m`（控制常驻内存 `< 1.5 GB`）中，同步计算两套执行价：
1. **交易日首 30 分钟时钟（`session_open_30m`）**：沿用 `[min_dt, min_dt + 30min)` 窗口（夜盘品种为 21:00–21:30，日盘品种为 09:00–09:30 / 09:30–10:00）。产出 `exec_vwap_session_open`、`exec_vwap_old_session_open`、`exec_volume_session_open`。
2. **统一日盘开盘 30 分钟时钟（`day_open_30m`）**：仅保留 `datetime` 落在日盘开盘窗口内的 1 分钟 bar（通过 `~is_night` 筛选日盘段，在日盘集合取 `[day_min_dt, day_min_dt + 30min)`，对应商品 09:00–09:30、金融 09:30–10:00）。产出 `exec_vwap_day_open`、`exec_vwap_old_day_open`、`exec_volume_day_open`。
3. **严格 VWAP 公式与别名兼容**：两套时钟一律采用 $\frac{\sum \text{close}_m \cdot \text{volume}_m}{\sum \text{volume}_m}$，杜绝除以 `total_turnover`；`exec_vwap` / `exec_vwap_old` 作为默认别名保留向后兼容（默认指向 `day_open` 或按 `data.yaml` 默认时钟）。

#### （3）动态合约规格与换月旧合约辅助矩阵（[`etl/daily.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/daily.py)）
针对实测发现的 4 品种乘数变更与 91 品种保证金率差异及换月阻断问题，面板辅助列（`aux`）新增如下全量列：
- `multiplier` / `prev_multiplier`：当日主力合约乘数与换月前旧合约乘数（精确处理 `FB` 500→10、`RU`/`PB`/`FU` 等历史变更）。
- `margin_rate`：由 `instruments_info.parquet` 逐合约抽取，并允许运行期与 `configs/futures/fees.yaml` 按 `max(contract_margin, cfg_margin)` 或显式配置优先级合并。
- `settle_raw_old`、`limit_up_old`、`limit_down_old`、`is_unilateral_old`、`open_raw_old`：在换月日（以及旧合约未退市前延续窗口）直接从 `bar_1d` 关联旧合约 `prev_contract` 在 $T$ 日的真实行情状态，供 Rust 状态机在换月被单边市/涨跌停阻断时**继续以旧合约价格与旧合约乘数完成盯市**。

#### （4）复权回退修复与 97 品种 `fees.yaml` 补全
- **修复 [`etl/adjust.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/adjust.py)**：`compute_roll_ratios` 在新/旧合约前收盘价 `close` 缺失时（如 `LR` 2020-07-15 案例），依次按同合约历史最近 `settlement`、`prev_settlement` 兜底，仅当全部缺失时才回退 `k = 1.0`；同时 `verify_against_official` 区分「在池可交易品种（`in_universe == true`，要求 `failures_count == 0`）」与「非活跃退市品种」。
- **补全 `configs/futures/fees.yaml`**：按六大交易所（SHFE、INE、DCE、CZCE、CFFEX、GFEX）完整补齐全部 97 个品种的 `tick_size`、`fee_type`（`rate` / `fixed`）、`open`、`close`、`close_today`、`slip_ticks` 与默认 `multiplier`/`margin_rate` 兜底值；同时声明运行期**优先使用面板逐合约 `multiplier` 与 `margin_rate` 矩阵**。
- **双时钟标签与资产大类筛选**：[`etl/labels.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/etl/labels.py) 为两套执行时钟分别生成前向链式收益标签 `y_{1,3,5,10,20}`（默认日盘时钟）与 `y_session_{1,3,5,10,20}`（首开盘时钟）；Stage 1 前端支持按 **资产大类**（全品种 / 商品期货 / 金融股指 / 国债）与 **7 大一级板块**（农产品 33、能源化工 29、有色金属 12、黑色金属 11、国债 4、金融 4、贵金属 4）及 **在池过滤参数**（`min_adv20_turnover`、`min_listed_days`、`min_days_to_expiry`）实时预览与过滤有效截面数量。

---

### 4.2 Stage 2 — Factors（复用核心引擎 + 期货风格与语义适配）

Stage 2 完全复用现有 [`rust/factorlib_core`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/ops/mod.rs)、[`core/probe.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/probe.py)、[`gp/`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/gp/) 与 [`core/registry.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/registry.py)（通过 `market="futures"` 逻辑隔离因子库记录）：
- **期货专属 DSL 字段目录分组**：前端 Catalog 按期货语义分类呈现：
  - 基础复权量价：`open, high, low, close, settle, vwap, volume, turnover, open_interest, oi_chg`；
  - 分钟微观结构（11 项）：`rv, rv_up, rv_down, ret_last30, ret_first30, spread_night_day, vol_conc, amp, skew_intra, kurt_intra, vwap_dev`；
  - 期限结构与基本面资金流：`ry_main_sub, ry_ann, ry_near_main, wh_chg5, wh_z60, mr_net_ratio, mr_cr20, mr_net_ratio_chg5`。
- **后处理链适配**：保持与 A 股一致的空白初始态与按需追加，其中 `indNeut` 绑定期货一级板块 `sector`，`riskNeut` / `riskNeutMulti` 绑定 [`compute_futures_styles`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/styles.py#L16-L80) 提供的 6 大因果风格因子（`SIZE, VOLATILITY, MOMENTUM, CARRY, INVENTORY, POSITIONING`），且取消无意义的 `dropNewStock` 强制推荐（在期货端保留 `listed_days` 兼容性或温和提示）。
- **双模式 GP 挖掘**：支持 `mode = "cs"`（截面 RankIC/ICIR）与 `mode = "ts"`（时序方向胜率/Sharpe/IC）两种 STGP 适应度评估模式，后台子进程通过 `/api/futures/runs` 异步派发并展示真实 `PID`。

---

### 4.3 Stage 3 — Predictions（双流派收益预测与 14 因子期货风险模型）

#### （1）期货因子风险模型（新增 `python/factorlib/markets/futures/risk_model.py`）
对标 A 股 `BarraRiskModelStore` 的数学定位，但严格采用**全因果纯离线滚动估计**，杜绝任何未来函数：
- **因子暴露矩阵 $X_t \in \mathbb{R}^{N_t \times 14}$**：
  - 1 个市场截距因子 $\mathbf{1}$；
  - 6 个期货标准风格因子（$t$ 日收盘已知截面 Z-Score）：`SIZE, VOLATILITY, MOMENTUM, CARRY, INVENTORY, POSITIONING`；
  - 7 个一级板块哑变量（`农产品, 能源化工, 有色金属, 黑色金属, 国债, 金融, 贵金属`）。
- **截面回归与特质收益剥离**：在每个交易日 $t$，对滞后收益 $r_t$（基于已实现执行收益 $r_{t-1 \to t}$）执行带板块流动性加权零和约束（$\sum_{s \in \text{Sectors}} w_s f_{t,s} = 0$，保证矩阵满秩）的加权最小二乘（权重可取 $\sqrt{\text{adv20\_turnover}}$ 或等权）：
  $$r_t = X_{t-1} f_t + u_t$$
  - 产出当日因子收益 $f_t \in \mathbb{R}^{14}$ 与特质残差 $u_t$；
  - 对未来多期标签 $y_{t,h}$ 进行严格因果剥离（仅使用截至 $t$ 日估计的截面回归映射或前向复利残差序列），产出纯特质收益标签 `y_idio_{1,3,5,10,20}`（严格区分 CS 截面特质收益与 TS 绝对总收益）。
- **滚动结构化协方差预测 $\Sigma_t$**：仅使用 $[t-W+1, t]$ 历史因子收益序列与特质残差，通过指数加权 + Ledoit-Wolf 收缩构造因子协方差 $F_t \in \mathbb{R}^{14 \times 14}$ 与对角特质方差矩阵 $\Delta_t = \text{diag}(\sigma_{i,t}^2)$：
  $$\Sigma_t = X_t F_t X_t^\top + \Delta_t$$
  供 Stage 4 优化器与 Stage 6 风险归因直接使用。

#### （2）多流派预测合成器
- **多因子合成方式**：直连复用现有 `equal_weight`、`rolling_icir`、Purged Walk-Forward `ridge` / `lightgbm`（强制 `purge_window == h`）、`dl` 以及 `SignalBridge` 外部 Parquet 预测文件导入（支持长表与宽表）。
- **双流派语义适配**：
  - **CS（截面多空）**：输出逐日截面 RankIC、特质 RankIC、ICIR、多空 5 分位单调性与分位年化收益；
  - **TS（时序 CTA）**：支持直接保留信号符号与强度（如滚动时序 Z-Score + `tanh` 饱和映射，不做截面去均值），诊断面板额外展示「多空方向胜率、信号自相关与平均单品种持有期」。

---

### 4.4 Stage 4 — Positions（共享优化骨架 + 期货四模式组合构建）

#### （1）共享核心抽象：`python/factorlib/core/optimizer_base.py`
从现有 [`python/factorlib/markets/stocks/optimizer.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/optimizer.py) 与 [`custom_strategy.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/custom_strategy.py) 中无损抽离市场无关组件：
- `BaseSignalShaper`：截面排序/时序平滑、低波倾斜、幂次放大、EMA 慢速记忆；
- `CvxpySolverRunner`：`MOSEK -> CLARABEL -> OSQP` 自动探测 + Level 1 硬约束 → Level 2 L1 松弛 → Level 3 合法历史持仓保底三级容错；
- `CustomStrategyRunner`：严格因果的 `StrategyBase` + `DataLoader` 兼容垫片（单步只暴露 `<= t` 历史截面切片）；
- `PositionDriftBase`：通用价格漂移持仓追踪器，A 股继续封装 `BarraPortfolioOptimizer` 保持 100% 向后兼容。

#### （2）期货组合优化器：`python/factorlib/markets/futures/optimizer.py`
支持四种构建模式与单日 `solve-day` 实时诊断，同时兼容 **CS（市场中性多空）** 与 **TS（无方向限制 CTA）**：

1. **规则模式（Rule — 业内 CTA 默认推荐）**：增强 [`build_futures_portfolio_weights`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/portfolio.py#L73-L156)：
   - 可选板块内中性化（Sector-Neutral CS）或全市场截面去均值（CS）或原始时序信号（TS）；
   - 个体波动率倒数平价（Inverse-Volatility）+ Ledoit-Wolf 收缩协方差组合目标波动率定标（`target_volatility`）；
   - 单品种绝对权重上限 `max_single_weight`（推荐 `0.10 ~ 0.15`）、总杠杆上限 `max_gross_leverage`（如 `2.0 ~ 3.0`）与调仓缓冲带 `rebalance_buffer`。
2. **纯线性规划模式（Horizon LP）**：
   - 有符号权重变量 $w \in \mathbb{R}^N$，分解为买卖/加减仓正变量处理非对称换手惩罚，支持双期跨期 Horizon 目标；
   - **强制防集中提示**：由于无二阶风险项，前端勾选 LP 时主动弹出推荐上限引导（期货建议 `0.10 ~ 0.15`）。
3. **风险约束二次规划模式（Futures QP / SOCP）**：
   $$\max_{w \in \mathbb{R}^N} \; \alpha_t^\top w - \frac{\gamma}{2} \left( w^\top X_t F_t X_t^\top w + \sum_{i} \delta_{i,t}^2 w_i^2 \right) - \lambda_{\text{tc}} \| w - w_{t-1}^{\text{drift}} \|_1$$
   满足约束：
   - 单品种多空上下限：$|w_i| \le w_{\max}$；
   - 总名义杠杆上限：$\sum_i |w_i| \le L_{\text{gross}}$（通过辅助分解 $w = w^+ - w^-, \; w^+, w^- \ge 0$ 线性化）；
   - 净敞口范围（CS 设为 $[-\epsilon, +\epsilon]$，TS 可放宽至 $[-L_{\text{net}}, +L_{\text{net}}]$）：$L_{\text{net}} \le \mathbf{1}^\top w \le U_{\text{net}}$；
   - 保证金占用预算上限：$\sum_i |w_i| \cdot m_{i,t} \cdot s_{\text{margin}} \le M_{\max}$；
   - 可选 7 板块净暴露上限 $|X_{\text{sector}}^\top w| \le b_{\text{sec}}$ 与 6 风格净暴露上限 $|X_{\text{style}}^\top w| \le b_{\text{style}}$（初始空白、按需添加）。
4. **自定义 `StrategyBase` 脚本模式**：
   - 前端可直接编辑/加载本地 `.py` 策略（上下文暴露只读属性：`alpha, prev_weights, settle_returns, styles, sectors, vol, cov, margin_rates, multipliers, tradable_mask`），供复杂 CTA/期限结构套利逻辑使用。

---

### 4.5 Stage 5 — Orders（Rust `futures.rs` 高精度动态撮合状态机）

为彻底消除第 2 节查证的 2D 规格缺失与换月阻断虚假 PnL 漏洞，在 [`rust/factorlib_core/src/backtest/futures.rs`](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs) 升级高精度动态状态机（保留旧接口向后兼容，新增 `run_futures_backtest_v2`）：

1. **全动态 2D `(T, N)` 合约规格与双合约行情输入**：
   - 接收 `multiplier (T, N)`、`prev_multiplier (T, N)`、`margin_rate (T, N)`（优先逐日合约真实值，缺失时由配置兜底）；
   - 接收经 Stage 5 时钟切换选定的 `exec_price`、`exec_price_old` 与盯市行情 `settle_price`、`settle_price_old`、`limit_up`、`limit_down`、`is_unilateral`、`is_unilateral_old`、`is_roll`。
2. **双费率与滑点对账模式（对齐 `stocks.rs`）**：
   - `fee_mode = "realistic"`：使用按品种 `fee_type`（`rate` / `fixed`）+ 开/平/平今非对称费率 + `slip_ticks * tick_size * multiplier`；
   - `fee_mode = "flat"`：忽略品种差异，统一按成交名义价值单边费率 `flat_fee_rate`（如 `0.0003`）+ 可选滑点计费，便于与第三方回测器或教学基准严格对账。
3. **换月日阻断「延迟平旧仓」会计状态机（核心精度修复）**：
   - 维护两个独立的真实手数账本：**当前主力合约持仓 `current_lots[i]`** 与 **换月阻断待平旧合约持仓 `pending_roll_lots[i]`**（并记录其旧合约前结算价 `pending_old_settle[i]` 与旧合约乘数 `pending_old_mult[i]`）。
   - **换月日 $d$（`is_roll[[d, i]] == true`）**：
     - 若旧合约可成交（`!is_unilateral_old[[d, i]]`、执行价有效且未受旧合约涨跌停阻断）：按 `exec_price_old[[d, i]]` 与 `prev_multiplier[[d, i]]` 平旧仓，盯市盈亏计入 `gross_pnl`，费用计入 `roll_cost`；
     - 若旧合约发生单边市或涨跌停阻断平仓：**严禁**用新合约结算价结算旧仓！将旧仓转入 `pending_roll_lots[i]`，当日用 `settle_price_old[[d, i]]`（回退至 `pending_old_settle[i]`）与 `pending_old_mult[i]` 单独结算旧合约盯市盈亏，并将旧仓占用保证金计入总保证金；
     - 在随后首个非阻断交易日 $d' > d$，在 Step 1 优先清空 `pending_roll_lots[i]`，彻底杜绝跨合约虚假 PnL。
   - **乘数变更隔离**：当发生如 `FB`（500→10）跨乘数换月时，旧仓按 `prev_multiplier[[d, i]]` 平仓结转，新仓按 `multiplier[[d, i]]` 计算目标手数与开仓名义价值。
4. **保证金风控与强制去杠杆**：
   - 计算当前所有有效持仓（含 `pending_roll_lots`）所需保证金总额，若超过 `max_margin_ratio * equity[d-1]`（并计入 `margin_safety_multiplier`，默认 `1.1`），按比例同步缩减可成交品种手数并记录 `forced_deleverage_days`；若账户净值 $\le 0$ 触发粘性穿仓清盘。
5. **恒等式守恒与全维度遥测输出**：
   - 严格保持逐日资金守恒 $|\text{equity}_d - (\text{equity}_{d-1} + \text{gross\_pnl}_d - \text{fee}_d - \text{slippage}_d)| < 10^{-7}$；
   - 新增遥测输出：`blocked_orders`（细分为 `blocked_limit_up`、`blocked_limit_down`、`blocked_unilateral`、`blocked_no_volume`、`blocked_roll`）、`trade_count`、`roll_count`、`long_notional`、`short_notional`、`net_exposure`、`gross_leverage`、`margin_utilization`。

---

### 4.6 Stage 6 — Returns & Adjustment（绩效监控、14 因子归因与 3-Tab 导出）

1. **绩效 KPI 与在池等权商品基准指数**：
   - 核心 KPI：年化净收益、总收益、Sharpe、Sortino、Calmar、最大回撤（及修复天数）、日胜率、盈亏比、日均换手率、平均/最大保证金占用率、平均/最大名义杠杆、累计手续费/滑点/换月成本拖累；
   - **无未来函数对照基准**：构建「在池等权链式商品指数（`FutEqWeightIndex`）」：每日仅对 $T-1$ 收盘已确定在池（`in_universe`）的品种按同合约链式执行收益 $r_{t-1 \to t}$ 等权平均，避免生存者偏差。
2. **收益归因与品种穿透诊断**：
   - **时间序列收益分解**：将策略组合逐日净收益分解为 `Market + 6 Styles (SIZE/VOL/MOM/CARRY/INVENTORY/POSITIONING) + 7 Sectors + Idiosyncratic Alpha - (Fees + Slippage + RollCost)`；
   - **分年度表现表**：对比基准、策略净收益、超额收益、Sharpe、MaxDD、换手率、平均保证金率与阻断笔数；
   - **多空敞口与品种贡献**：展示多空净/总杠杆时序曲线、保证金占用曲线、交易阻断分解表，以及按品种汇总的盈亏贡献 Top 10 / Bottom 10。
3. **Adjustment 反馈闭环与 3-Tab 一键导出**：
   - 支持一键标记「当前实验基线（Baseline）」，在调节 Stage 1~5 参数（如切换日盘/首开盘时钟、增删板块中性约束、调整 `target_volatility` 或 `rebalance_buffer`）重跑后并排对比差异；
   - 导出弹窗提供完整 **3-Tab** 资产：① 期货整合 `backtest.yaml` + `fees.yaml` 快照；② 一键复现 CLI 命令（`.venv/bin/python scripts/run_futures_backtest.py ...`）；③ 独立的 `futures_strategy.py`（`StrategyBase` 兼容可独立运行策略代码）。

---

## 5. 后端控制器与前端双市场统一架构设计

### 5.1 后端控制器对称设计

1. **抽离公共异步任务基类**：将 [`StocksClosedLoopController`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/closed_loop.py#L243) 中的后台线程任务调度、进度百分比更新、SSE 流式状态快照与 CSV 读取辅助抽离为 `python/factorlib/core/closed_loop_base.py`。
2. **新增 `python/factorlib/markets/futures/closed_loop.py`（`FuturesClosedLoopController`）**：实现与 A 股完全对称的六阶服务接口：
   - Stage 1：`get_status`、`reload_panels`（支持版本切换、日期范围、资产大类/7 板块掩码筛选、执行时钟与在池门槛动态预览）；
   - Stage 2：直接复用 `/api/futures/probe`、`/api/futures/catalog/*`、`/api/futures/runs`（STGP 挖掘）与 `/api/futures/factors/*`；
   - Stage 3：`synthesize_prediction`（多因子合成 + 期货风险模型状态 + CS/TS 预测诊断）；
   - Stage 4：`solve_one_day_diagnostic`、`read_strategy_source`（四模式单日求解与保证金/风格/板块敞口诊断）；
   - Stage 5/6：`run_backtest`、`start_backtest_task`、`get_task_status`、`export_artifacts`、`get_run_csv_path`。
3. **路由扩展 [`python/factorlib/workbench_server.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/workbench_server.py)**：注册对称路由族 `/api/futures/closed-loop/{status,reload,predictions,solve-day,backtest,backtest/start,tasks/{task_id},tasks/{task_id}/stream,strategy-source,export,runs/{run_id}/daily_equity.csv}`，保留 `/api/stocks/closed-loop/*` 路径 100% 不变。

### 5.2 前端零构建 ES 模块化拆分与双市场驱动

当前 [`python/factorlib/frontend/index.html`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/index.html) 为 4,926 行单文件，继续在单文件内硬堆期货逻辑将极易引入 DOM ID 冲突与状态串扰。按「零构建原生 ES 模块（ES Modules）」重构为如下结构：

```text
python/factorlib/frontend/
├── index.html                  # 轻量骨架 HTML（Header 市场切换器 + 6 阶容器 + 弹窗占位）
├── styles/
│   └── editorial.css           # 现有 Paper/Navy/Red 主题 Token 与响应式布局样式
└── closed_loop/
    ├── app.js                  # 入口：初始化、顶部 [A股 | 期货] 市场切换与路由分发
    ├── state.js                # 分市场隔离状态容器 state[market]（迭代记录/因子池/基线互不污染）
    ├── api.js                  # 统一 apiFetch(/api/${market}/...) 与 SSE 任务订阅封装
    ├── market_schema.js        # 市场差异化元数据（字段分组、标签列表、风控因子清单、约束默认值）
    ├── stage1_data.js          # Stage 1 面板配置、双源(A股)/双时钟+板块过滤(期货)与状态卡片
    ├── stage2_factors.js       # Stage 2 因子字典、12 步后处理、Probe 卡片渲染、GP 轮询
    ├── stage3_predictions.js   # Stage 3 多因子合成、外部信号与 CS/TS 诊断图表
    ├── stage4_positions.js     # Stage 4 规则/LP/QP/StrategyBase 表单、单日诊断与 LP 防集中提示
    ├── stage5_orders.js        # Stage 5 资金/仓位或杠杆/时钟/费率参数、实时进度条与 SSE 订阅
    ├── stage6_returns.js       # Stage 6 KPI 卡片、净值对比、归因图表、分年度表与 Adjustment 对比
    ├── export_modal.js         # 3-Tab (YAML / CLI / strategy.py) 导出弹窗
    └── charts.js               # 复用现有 SVG/Canvas 绘图组件
```

#### 双市场各阶段核心 UI 差异映射

| 阶段 | A 股模式 (`market = stocks`) | 期货模式 (`market = futures`) |
| :--- | :--- | :--- |
| **Stage 1 Data** | `stocks/rq` + `stocks/barra` 双源校验、Bridge 对齐 (`T_close`/`T_exec`) | `futures/v2`（或 `v1`）全历史范围、资产大类 + 7 板块筛选、双时钟默认预览、`min_adv20`/`min_days_to_expiry` |
| **Stage 2 Factors** | A 股字段分组、10 Barra 风格因子、`dropNewStock` 等 | 期货量价/微观结构/展期/仓单/龙虎榜分组、6 大期货风格、`sector` 7 板块、GP 支持 `CS/TS` 切换 |
| **Stage 3 Predictions** | 总收益 `y_h` / Barra 特质 `y_idio_h`、截面 RankIC 与 5 分位图 | 总收益 `y_h` / 期货 14 因子特质 `y_idio_h`、`CS/TS` 模式切换、信号换手与胜率/RankIC 图 |
| **Stage 4 Positions** | 规则 Top-K、Horizon LP、Barra 42 因子 QP（基准权重对齐）、自定义 `StrategyBase` | 规则波动率平价（CS/TS）、Horizon LP、期货 14 因子 QP（含净敞口/总杠杆/保证金约束）、自定义 `StrategyBase` |
| **Stage 5 Orders** | `invest_ratio`、T+1、100 股整手、真实非对称税费 vs 平费率 | 执行时钟 (`day_open_30m` / `session_open_30m`)、`max_margin_ratio`、`margin_safety_multiplier`、`lot_rounding`、真实分品种费率 vs 平费率 |
| **Stage 6 Returns** | 超额净值对比 HS300/CSI500、Barra 42 因子归因、涨跌停/停牌/T+1 阻断 | 绝对净值对比在池等权商品指数、保证金利用率与多空杠杆曲线、14 因子+换月/滑点/手续费归因、品种贡献榜 |

### 5.3 同步修复 `frontend_testing_report.md` 中的 4 项已知缺陷

1. **修复导出弹窗 `reserve_cash` 语义歧义（[Report #1](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L88-L89)）**  
   - **根因定位**：[`index.html`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/index.html#L4247) 前端在 `orders` 中只传递 `reserve_cash: resolveInvestRatioFromUI()`，而 [`stocks/closed_loop.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/closed_loop.py#L2180-L2181) 在平台原生 YAML `execution` 段同时输出了同值的 `invest_ratio: 0.9` 与 `reserve_cash: 0.9`。  
   - **修复方案**：前端与后端原生配置统一显式传递并输出 `invest_ratio`（如 `0.90`）与 `cash_reserve_ratio = round(1.0 - invest_ratio, 6)`（如 `0.10`），原生 `backtest.yaml` 不再写入引起歧义的 `reserve_cash: 0.9`；仅在 `factorsim_config_yaml` 第三方兼容视图中显式标注 `factorsim` 字段映射关系。

2. **修复 Stage 2 Probe 卡片依赖与算子展示偏差（[Report #2](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L90-L91)）**  
   - **根因定位**：需确保前端精确绑定 [`core/probe.py`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/probe.py#L580-L587) 返回的 `dependencies.variables`、`dependencies.functions` 与 `postprocess_dependencies.variables`，并在离线兜底与在线返回切换时防止空默认值覆盖。  
   - **修复方案**：在 `stage2_factors.js` 重构时统一实现严格字段映射函数 `formatProbeDependencies(res)`，优先读取 `res.dependencies.variables` / `res.dependencies.functions` 并兼容别名字段，确保任何合法表达式与后处理链均实时渲染真实依赖与算子列表。

3. **修复 Stage 2 后台 GP 子进程状态栏丢失 PID（[Report #3](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L92-L93)）**  
   - **根因定位**：[`index.html`](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/index.html#L3484) 在刚启动 GP 时虽展示了 `(PID=...)`，但随后 `pollAsyncRunStatus` 轮询回调（第 3524 行）立即用 `[' + runId + '] ' + det.status + ...` 覆盖了同一文本节点，未拼接 `det.pid`。  
   - **修复方案**：在 `stage2_factors.js` 的通用轮询渲染中持久保留 `(PID=${det.pid ?? activePid})` 徽标，并在 `/api/{market}/runs/{run_id}` 详情返回缺失 `pid` 时以首次启动响应的 `pid` 兜底。

4. **增强 Stage 4 纯 LP 模式单标的权重上限推荐提示与防呆（[Report #4](file:///home/cr9294/repos/FactorLibrary/frontend_testing_report.md#L94-L95)）**  
   - **修复方案**：在 `stage4_positions.js` 中依据当前市场动态切换推荐区间与一键填充默认值（A 股提示 `0.015 ~ 0.03`、默认一键填入 `0.015`；期货提示 `0.10 ~ 0.15`、默认一键填入 `0.12`）；当选择纯 LP 且 `max_single_weight` 仍为空时，在「单日诊断」与「运行回测」按钮旁显示醒目风险提示标签并支持确认或一键套用推荐上限。

---

## 6. 分阶段实施路线图（M1 ~ M5）与精确文件清单

| 里程碑 | 核心目标 | 新增文件 | 修改文件 | 退出判据 |
| :--- | :--- | :--- | :--- | :--- |
| **M1：数据底座与双时钟 ETL** | 补全 97 品种费率、构建 2010–2026 双时钟全历史面板与双时钟标签 | `scripts/verify_futures_specs.py`（可选审计脚本） | `configs/futures/{data,fees,universe}.yaml`、`python/factorlib/markets/futures/etl/{exec_price,daily,adjust,labels,fields,build}.py` | 全历史 4,045 日面板构建内存 `< 1.5 GB`；`in_universe` 复权对账 0 失败；双时钟价与旧合约行情列齐全 |
| **M2：Rust 高精度内核与 Oracle 对账** | 实现 `futures.rs` 动态 2D 乘数/保证金、延迟换月结转、双费率与遥测；建立 Python 独立账本对账 | `tests/python/oracles/futures_ledger_ref.py`、`tests/python/test_futures_backtest_accuracy.py` | `rust/factorlib_core/src/backtest/futures.rs`、`rust/factorlib_core/src/lib.rs`、`python/factorlib/markets/futures/{adapter,backtest,profile}.py`、`python/factorlib/core/config.py` | 独立 Python Oracle 与 Rust 全周期对账误差 `< 1e-8`；换月单边市/乘数变更/平费率专项单测 100% 通过 |
| **M3：风险模型、共享 Stage 4 与后端 API** | 落地期货 14 因子风险模型、共享 `optimizer_base`、期货四模式优化器与 `/api/futures/closed-loop/*` | `python/factorlib/core/{optimizer_base,closed_loop_base}.py`、`python/factorlib/markets/futures/{risk_model,optimizer,closed_loop,strategy_export}.py`、`scripts/run_futures_backtest.py`、`tests/python/test_futures_closed_loop.py` | `python/factorlib/markets/stocks/{optimizer,closed_loop}.py`（抽离公共基类）、`python/factorlib/workbench_server.py` | A 股 `test_stocks_*` 全绿无退化；期货四模式优化单测、风险模型因果检查与 REST/SSE 接口全绿 |
| **M4：前端双市场 ES 模块重构与 Bug 修复** | 拆分 4,926 行单文件为零构建 ES 模块，上线顶部市场切换与期货六阶 UI，关闭 4 项已知问题 | `python/factorlib/frontend/styles/editorial.css`、`python/factorlib/frontend/closed_loop/{app,state,api,market_schema,stage1_data,stage2_factors,stage3_predictions,stage4_positions,stage5_orders,stage6_returns,export_modal,charts}.js` | `python/factorlib/frontend/index.html`、`python/factorlib/markets/stocks/closed_loop.py`（`invest_ratio` / `cash_reserve_ratio` 修复） | 所有前端 ES 模块加载零 404/语法错误；Report 4 项缺陷修复验证通过；A 股 & 期货双模式切换互不串扰 |
| **M5：全套自动化门禁与三大流派 E2E 验收** | 全仓代码质量认证与对标 A 股的期货三大流派浏览器实测验收 | `tests/python/test_futures_perturbation.py`（或并入 `test_perturbation.py`） | `docs/futures_platform_plan.md`（同步最新架构章节） | `bash scripts/verify.sh --all` 全通过 + 期货三大流派 & A 股抽测浏览器 E2E 报告归档 |

---

## 7. 回测准确性验证门禁与端到端验收矩阵

### 7.1 自动化数值、会计与因果门禁

1. **独立 Python Oracle 逐日盯市对账（`< 1e-8`）**  
   - 对标股票侧 [`tests/python/oracles/stock_ledger_ref.py`](file:///home/cr9294/repos/FactorLibrary/tests/python/oracles/stock_ledger_ref.py)，编写完全独立于 Rust 的纯 Python 逐日盯市参考账本 `tests/python/oracles/futures_ledger_ref.py`；
   - 在含真实品种乘数、固定/比例手续费、滑点、多空反手、保证金去杠杆与换月阻断的混合矩阵上，核验 `equity, cash, margin_used, leverage, gross_pnl, net_pnl, fee, slippage, roll_cost, positions` 与 Rust 输出最大差异 `< 1e-8`，逐日资金守恒 $|\Delta E_d - (\text{gross\_pnl}_d - \text{fee}_d - \text{slip}_d)| < 10^{-7}$。
2. **四大专项边界测试用例**  
   - **换月遇单边市/涨跌停延迟平仓**：构造换月日 $d$ 旧合约 `is_unilateral_old == true`，验证 $d$ 日旧仓按旧合约结算价 `settle_price_old` 盯市（0 跨合约跳空 PnL），$d+1$ 日恢复可交易后自动优先平清 `pending_roll_lots`；
   - **历史合约乘数变更**：构造 `FB` 500→10 换月场景，验证旧仓平仓盈亏与保证金使用 `prev_multiplier = 500`，新仓开仓使用 `multiplier = 10`；
   - **双时钟差异与非负对齐**：校验夜盘品种与日盘/金融品种在 `day_open_30m` 与 `session_open_30m` 时钟下均使用各自真实成交价与对应标签，且禁止跨时钟错配；
   - **郑商所与复权专项**：注入 `total_turnover == 0` 场景验证 VWAP 无 0 价污染；验证全历史在池品种 `verify_against_official` `failures_count == 0`。
3. **双时钟因果摄动防未来函数测试**  
   - 扩展 [`tests/python/test_perturbation.py`](file:///home/cr9294/repos/FactorLibrary/tests/python/test_perturbation.py)，在任意 $T_{\text{perturb}}$ 之后篡改所有量价、分钟线、仓单/龙虎榜/展期收益及主力映射，断言 $T \le T_{\text{perturb}}$ 的复权因子、`panel_daily` 全部特征、6 大风格因子、期货风险模型截面因子收益 $f_t$、优化权重以及未落入前向窗口的回测净值**保持 bit 等价（0 差值）**。
4. **全仓库提交前认证门禁**  
   - 执行 `bash scripts/verify.sh --all`（覆盖 `rust-analyzer`、`cargo check`、`cargo clippy -- -D warnings`、`cargo fmt --check`、`cargo test` 含 proptest、`ruff check/format`、`pytest`、只读 NumPy 不可变视图检验与大文件防泄露）。

### 7.2 期货三大流派浏览器端到端验收矩阵（对标 `frontend_testing_report.md`）

| 验收用例 | 对标 A 股用例 | Stage 1~3 算法与数据流 | Stage 4~5 组合与执行规则 | 重点核验指标与现象 |
| :--- | :--- | :--- | :--- | :--- |
| **期货 TC1：期限结构 Carry 流派**<br>（DSL + 规则波动率平价 + 真实费率） | 对标 A 股 TC1 | `2022–2024` 商品全品种 + Stage 2 输入 `cs_zscore(ry_ann)` + 12 步后处理 + Probe 校验 | Stage 4 规则模式（CS 截面多空 + 板块中性 + 波动率倒数 + 目标波动率 10%）；Stage 5 `day_open_30m` 时钟 + 全品种真实费率 | Probe 卡片准确展示 `ry_ann` 与 `cs_zscore`；换月/阻断计数精确；无 100 倍默认乘数错位；与基准等权商品指数对比完整渲染 |
| **期货 TC2：量价微观结构流派**<br>（STGP 演化 + Horizon LP/QP + 风格板块约束） | 对标 A 股 TC2 | Stage 2 启动后台 STGP 子进程（`2011–2018` Train / `2019–2021` Valid）+ 入池 + Stage 3 `LightGBM` Walk-Forward 合成 | Stage 4 启用 Horizon LP 或 14 因子 QP（施加 6 风格与 7 板块约束、LP 自动提示并填入单品种上限 `0.12`）+ 单日 `solve-day` 诊断 | 后台 GP 状态栏实时显示真实 `PID`；`solve-day` 校验风格与保证金约束满足度；Stage 6 14 因子收益归因与成本拆解自洽 |
| **期货 TC3：时序 CTA 趋势流派**<br>（自定义 `StrategyBase` + 目标波动率 + 平费率对账） | 对标 A 股 TC3 | Stage 1 勾选 `session_open_30m` 时钟 + Stage 3 `TS` 模式与趋势因子合成 | Stage 4 加载自定义 `StrategyBase` CTA 脚本 + 目标波动率定标；Stage 5 启用统一单边平费率（如 `3bps`）对账 | 多空双边净/总杠杆曲线动态合理；平费率成交额乘积对账精确；3-Tab（YAML / CLI / `futures_strategy.py`）导出并可执行一致复现 |
| **回归抽测：A 股双市场切换与 4 项修复** | A 股回归 | 顶部 Header 从 `期货` 切回 `A 股` | 重跑/查看 A 股规则或 QP 流程 + 打开导出弹窗 | 4 项遗留问题全部闭环关闭；A 股双市场迭代状态严格隔离、无回归故障 |

---

## 8. 风险清单与二期扩展预留

| 风险类别 | 具体风险描述 | 缓解与工程应对措施 |
| :--- | :--- | :--- |
| **离线静态费率与保证金偏差** | 离线 `exports/instruments_info` 缺少交易所历史上调保证金（如节假日前/极端行情）与逐日动态手续费调整记录 | ① `fees.yaml` 全部 97 品种按当前主流交易所标准配置，且面板读取逐合约真实 `margin_rate`；② 默认保留 `margin_safety_multiplier = 1.1` 安全垫；③ 允许在前端 Stage 5 自定义整体安全垫倍数与平费率压力测试。 |
| **单文件前端拆分引入回归** | 将 4,926 行 `index.html` 拆分为 12+ ES 模块时易遗漏事件绑定或全局函数引用 | M4 采用功能逐块迁移并保留关键 DOM ID 稳定；同时补充 FastAPI 静态资产可访问性与浏览器 E2E 全流程回归检查（覆盖 A 股与期货双切换）。 |
| **MOSEK 授权缺失影响凸优化可用性** | 跨环境运行 Stage 4 LP/QP 时可能无 `mosek.lic` | 共享 `CvxpySolverRunner` 默认配置 `MOSEK -> CLARABEL -> OSQP` 降级链，纯开源 `CLARABEL` 可无依赖稳定求解。 |
| **全历史 `bar_1m` 构建内存峰值** | 2010–2026 共 200 个月度分钟文件总计 9.5 GB，若一次性加载必触发 OOM | 严格恪守 [`audit_report.md`](file:///home/cr9294/repos/FactorLibrary/data/derived/futures/audit_report.md#L88-L94) 按月流式迭代器（single-month streaming），单次构建常驻内存锁定 `< 1.5 GB`。 |

**二期平滑扩展预留（Interface-Ready）**：  
若后续接入在线 `rqdatac` 增量数据，只需在 ETL 侧把 [`Ricequant.md`](file:///home/cr9294/repos/FactorLibrary/Ricequant.md#L609-L753) 中的 `futures.get_trading_parameters`（逐日动态保证金率、开/平/平今费率、客户端限仓手数）、`futures.get_contract_multiplier` 与股指 `futures.get_basis` 写入同一组 `(T, N)` 面板辅助矩阵（如新增 `open_fee_mat`, `close_fee_mat`, `close_today_fee_mat`, `client_limit`），即可无缝接入 `futures.rs` v2 与前端 Stage 4/5，无需改动核心架构。
