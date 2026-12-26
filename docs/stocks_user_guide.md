# FactorLibrary A 股量化全流程用户使用手册

> 本文描述 `455aa4c` 的现有接口。迁移目标见 [v3.1 执行计划](../quantenv_factorlibrary_fusion_blueprint.md)。当前 A 股自动基准存在两日错位，分组受未来收益缺失影响，优化器按上一期目标权重递推。未经复核请勿引用默认超额绩效。

> **适用范围**：A 股全市场（`data/derived/stocks/{rq, barra}`）研究、因子编写与探针校验、GP/ML/DL 多因子、本地 **MOSEK** Barra 组合优化与 Rust 实盘级回测全闭环。  
> **推荐环境**：所有命令均在仓库根目录使用 `.venv/bin/python`（或已激活的 Python 3.12 虚拟环境）运行。

---

## 0. 全局六阶闭环总览

股票研究从数据、因子、预测进入组合构建、订单撮合与收益分析。

```text
  [1. Data: rq & barra]
   ├─ 特征域 `rq`   (2,677 交易日 x 5,478 标的, 量价/估值/指数权重字段)
   │    └─ 加载时自动通过 RiskView 挂载 `barra` 的 vwap_open_30m 标签 (y_h, y_idio_h) 与 10 风格暴露
   └─ 执行域 `barra` (2,628 交易日 x 5,642 标的, VwapBegin30 + CNE5 + 42x42 COV risk_store)
          │
          ▼
  [2. Factors] ── DSL 表达式 / Python compute(context) + 12 步后处理 + probe_factor 探针
          │       或 GP 多岛演化自动挖掘 (uv run factorlib train gp)
          ▼
  [3. Predictions] ── Purged Walk-Forward ML (uv run factorlib train ml) / DL (uv run factorlib train dl) / 外部信号 Parquet
          │
          ▼  (SignalBridge 自动完成 6位代码归一 + T_close/T_exec 对齐)
  [4. Positions] ── SignalShaper → DynamicRiskGuard → BarraPortfolioOptimizer (本地 MOSEK 求解)
          │
          ▼
  [5. Orders] ── Rust 股票撮合状态机 (vwap_open_30m_adj, T+1, 100股整手, 停牌/涨跌停阻断, 双费率)
          │
          ▼
  [6. Returns] ── report.html + metrics.json (v4_stats + bridge_audit) + daily_equity.csv
```

---

## 1. Data：数据目录与面板构建

### 1.1 标准目录结构

```text
data/
├── raw/stocks/
│   ├── rq/                  # 米筐原始 Parquet (bar_1d, daily_basic, industry_sw, trade_status 等)
│   └── barra/               # Barra 原始资产 (Cache/AshareCache/*.ares, BarraCNE5_{RET,COV}, benchmark_000905_SH.csv, shifted_signal.parquet)
└── derived/stocks/
    ├── rq/                  # 米筐派生研究面板 (panel_daily.parquet, labels.parquet, meta.json, fields.json)
    └── barra/               # Barra 派生执行面板 (+ risk_store/{factor_cov.npz, factor_returns.parquet, store.json})
configs/stocks/
├── data.yaml                # 声明 rq 与 barra 两个数据集（逻辑名 == 目录名）
├── barra.yaml               # Barra CNE5 风险模型与动态特质方差参数
├── backtest.yaml            # 组合优化、SignalBridge、执行与作业预设 (default | quantile | flat_fee)
├── fees.yaml                # 双费率模式 (asymmetric | flat)
└── mosek.lic                # 本地 MOSEK 许可证（已由 .gitignore 忽略）
```

### 1.2 数据更新与面板重建（仅在拉取新行情后执行）

```bash
# 1. 增量同步米筐 A 股原始数据到 data/raw/stocks/rq/
uv run factorlib data download-rq --end-date 2026-11-10

# 2. 构建/更新米筐派生面板 data/derived/stocks/rq/
uv run factorlib data build-stocks-rq --version rq

# 3. 构建/更新 Barra 派生面板与 risk_store -> data/derived/stocks/barra/
uv run factorlib data build-stocks-barra

# 4. 校验 A 股面板
uv run factorlib data validate --market stocks
```

---

## 2. Factors：编写自定义因子与静态探针检查

可先用黄金因子检查定义，再用同一因子回测。运行 `uv run factorlib research stocks --help` 可查看 A 股研究套件的分步选项。

```bash
uv run factorlib factor probe --fixture Volume_Price_2_H5_2
uv run factorlib backtest stocks --fixture Volume_Price_2_H5_2
```

平台支持 **DSL 表达式** 与 **因果 Python 函数** 双模态编写，统一经 12 步零渗漏后处理管线与 `probe_factor` 静态探针校验。

### 2.1 方式 A：直接传入 DSL 表达式（最快）

支持 Rust 内核全部 **106 个 FactorLab 1d 算子**（128 个注册项含别名）及标准变量短名（如 `daily_derived_returns_c2c_1d` 自动归一为 `c2c_ret`、`barra_cne5_size` 归一为 `barra_size`）：

```bash
# 先做毫秒级静态探针校验（检查语法、未来函数、依赖字段与预热窗口）
uv run factorlib backtest stocks \
  --factor "neg(add(cs_zscore(ts_corr(close_hfq, log_amount, 20)), cs_zscore(ts_std(c2c_ret, 20))))" \
  --postprocess "baseUniMask,trdMask,dropNewStock:120,MAD:3,zScore,indNeut:sector,decay:5,rank" \
  --probe-only
```

常用 `--postprocess` 预设与参数说明：
- `standard`：`baseUniMask,trdMask,MAD:3,indNeut:sector,zScore`
- `minimal`：`baseUniMask,trdMask,zScore`
- `style_neutral`：包含行业与风格中性化
- 支持自定义逗号串，例如 `"baseUniMask,trdMask,dropNewStock:120,MAD:3,indNeut:sector,riskNeutMulti:SIZE,RESVOL,decay:5,rank"`。

### 2.2 方式 B：编写因子定义文件（`.yaml` / `.json` / `.py`）

#### YAML 表达式定义示例（`my_rev_factor.yaml`）

```yaml
name: short_rev_5d
factor_type: expression
expression: "-ts_sum(c2c_ret, 5)"
postprocess:
  - op: baseUniMask
  - op: trdMask
  - op: dropNewStock
    window: 120
  - op: MAD
    param: 3.0
  - op: indNeut
    group_by: sector
  - op: decay
    window: 5
  - op: zScore
```

#### Python 因果函数定义示例（`my_py_factor.py`）

> 因果沙箱规范：仅通过 `context["field"]` 读取 `(T, N)` 只读矩阵，严禁使用前向负位移或读取 `labels` / `aux_fields`。

```python
import numpy as np


def compute(context):
    close = context["close_hfq"]
    amount = context["amount"]
    ret = context["c2c_ret"]

    # 示例：20 日换手金额波动倒数 × 短期反转
    prev_close = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1, :]])
    daily_chg = (close - prev_close) / np.where(prev_close > 0, prev_close, np.nan)
    vol_proxy = np.sqrt(np.maximum(amount, 1.0))
    return -ret / vol_proxy - 0.1 * daily_chg
```

校验并直接回测文件因子：

```bash
uv run factorlib backtest stocks --factor-file my_rev_factor.yaml --probe-only
uv run factorlib backtest stocks --factor-file my_py_factor.py --postprocess standard --mode quantile
```

### 2.3 自动化显式挖掘（STGP）

```bash
uv run factorlib train gp \
  --market stocks \
  --config configs/stocks/gp_default.yaml \
  --population 200 --generations 10 --islands 4 --seed 42
```

---

## 3. Predictions：ML / DL 多因子合成与外部信号

### 3.1 Purged Walk-Forward 机器学习合成

```bash
uv run factorlib train ml \
  --market stocks \
  --config configs/stocks/ml_default.yaml \
  --target-label y_idio_5 \
  --start-year 2023 --end-year 2026
# 输出样本外预测长表：runs/ml_YYYYMMDD_HHMMSS/predictions.parquet
```

### 3.2 PyTorch 1d DL Alpha 合成

```bash
uv run factorlib train dl \
  --market stocks \
  --arch st_attention \
  --target-label y_idio_5 \
  --seq-len 20 --epochs 18 --n-folds 4 --n-seeds 3
# 输出样本外预测长表：runs/dl_YYYYMMDD_HHMMSS/predictions.parquet
```

### 3.3 外部预合成信号宽表

直接传入宽表 Parquet（索引/首列为日期、列名为 6 位或带交易所后缀股票代码，如 `data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet`），[`SignalBridge`](../python/factorlib/markets/stocks/bridge.py#L139) 会自动处理代码归一与 `T_close` / `T_exec` 对齐。

---

## 4. Positions：Barra 组合优化与本地 MOSEK 求解全流程

平台通过 [`BarraPortfolioOptimizer`](../python/factorlib/markets/stocks/optimizer/) 实现 **SignalShaper → DynamicRiskGuard → ConvexOptimizer** 三层融合求解。单期 Barra 优化器包由 `optimizer/portfolio.py` 编排逐日求解，`optimizer/drift.py` 提供持仓权重与漂移工具。

**逐日成交与反馈**　[`run_stock_closed_loop_backtest`](../python/factorlib/markets/stocks/backtest.py) 在 T 日收盘生成 `target_weights[T]`。Rust `StockLedger` 在 T+1 日早盘按首 30 分钟 VWAP 撮合，收盘按 `shares × valuation_price / equity` 计算 `actual_weights[T+1]`，直接作为当日求解的 `w_prev`。停牌、涨跌停、整手和现金约束造成的未成交记录见 `result.extras["unfilled_orders"]`。`reserve_cash` 表示目标投资比例，实际持仓保留未投资现金的影响，不强制归一。

**主动归因**　[`attribute_stock_backtest_result`](../python/factorlib/markets/stocks/barra.py) 用前一交易日收盘的实际权重减去同期基准权重，结合前日暴露计算本期贡献。缺少 `actual_weights` 时抛出 `DataAlignmentError`。提供 `spec_ret_vwap30` 后，可按以下恒等式核对逐日、`slice_period` 和 `summary_cum` 的算术加总。

> 主动收益 = 国家 + 风格 + 行业 + 特质收益 + 交易时点差 + 残差 − 交易成本

交易时点差（`daily_trading_timing_gap`）为当日成交至收盘的交易损益除以前日权益。残差（`daily_residual`）单列其余未解释收益。无独立特质收益时，未解释收益并入特质项，残差为零。

### 4.1 确认本地 MOSEK 许可证就绪

1. 许可证文件位于 [`configs/stocks/mosek.lic`](../configs/stocks/backtest.yaml#L53)（已在 `.gitignore` 中忽略）。
2. [`configs/stocks/backtest.yaml`](../configs/stocks/backtest.yaml#L62-L67) 默认求解器优先级：
   ```yaml
   solver:
     priority: [MOSEK, CLARABEL]
     mosek_license_file: ./configs/stocks/mosek.lic
     mosek_num_threads: 1
     allow_slack_fallback: true
     slack_penalty: 1000.0
   ```
3. 可通过 5 行 Python 快速验证 `MOSEK` 单日求解状态与约束满足度：

```bash
.venv/bin/python - << 'EOF'
from pathlib import Path
import numpy as np
from factorlib.markets.stocks.config import load_stock_backtest_config
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.profile import StocksProfile

prof = StocksProfile()
bt_cfg = load_stock_backtest_config(Path("configs/stocks/backtest.yaml"))
opt = prof.build_barra_optimizer(bt_cfg.portfolio)
barra = prof.load_panel(PanelSpec(version="barra"))
t = barra.T - 1
res = opt.solve_one_day(
    barra.fields["c2c_ret"][t],
    exposures=np.stack([barra.fields[f"barra_{s.lower()}"][t] for s in opt.risk_store.style_factors], axis=1),
    industry=barra.fields["barra_industry"][t],
    mask_active=barra.mask[t],
    mask_suspend=(barra.aux_fields["is_suspended"][t] > 0.5),
)
print("solver:", res.solver_used, "status:", res.status, "n_pos:", int(np.sum(res.weights > 1e-6)), "max_w:", float(np.max(res.weights)))
EOF
```

### 4.2 优化核心参数说明（`configs/stocks/backtest.yaml`）

- **`portfolio.optimizer`（唯一声明式优化配置，拒绝顶层 `strategy`、未知键与重复键）**：
  - `shaper`：`power`（头部幂次放大）、`ind_neutral_weight`（软行业中性）、`vol_weight`（低波 `RESVOL` 惩罚）、`memory`（信号塑形慢速 EMA 记忆）；
  - `guard`：`adaptive_stress_guard`（监测 `FactorRet['SIZE']` 10 日异动并在微盘回撤体制下收紧敞口）；
  - `objective`：`alpha_scale`、`risk_aversion`、`include_specific_risk` 控制收益风险项；单期买卖惩罚由 `trade_penalty_scale * (buy * sum(buy) + sell * sum(sell))` 控制，`persistence` 与 `buy_hurdle`/`hurdle_penalty` 独立控制防追高项；
  - `constraints`：`cash_buffer_max`（且强制 `1 - execution.reserve_cash <= cash_buffer_max`）、`max_single_weight` / `max_active_weight` / `max_daily_turnover`、`style_deviation_default` / `style_deviation_overrides`（`SIZE: 0.15`, `BETA: 0.20`）与 `industry_deviation: 0.02`；
  - `benchmark_weight_mode` & `benchmark_weights_path`：默认 `constituent` 模式要求运行期传入匹配的真实成分权重矩阵或文件路径，缺失立即报错拒绝运行，严禁静默回退代理或等权。

---

## 5. Orders & Returns：统一运行 A 股回测

全部 A 股回测统一使用 [`uv run factorlib backtest stocks`](../python/factorlib/cli/backtest.py)，执行域固定在 `barra`（`vwap_open_30m`），支持 CLI 参数覆盖，**无需反复修改 YAML**：

### 5.1 四大高频场景命令

```bash
# 场景 1：单因子 DSL + Barra QP (本地 MOSEK 求解 + A 股非对称税费)
uv run factorlib backtest stocks \
  --factor="-ts_sum(c2c_ret, 5)" \
  --postprocess standard \
  --profile default \
  --start-date 2024-01-01 --end-date 2026-11-10

# 场景 2：单因子快速分位等权基线 (仍走 SignalBridge -> barra vwap_open_30m)
uv run factorlib backtest stocks \
  --factor="-ts_sum(c2c_ret, 5)" \
  --postprocess standard \
  --profile quantile

# 场景 3：ML / DL 样本外预测长表回测
uv run factorlib backtest stocks \
  --pred runs/ml_20261121_120000/predictions.parquet \
  --profile default

# 场景 4：外部宽表信号 + flat_fee 单边费率预设 (仅切换 0.003 flat 费率，需显式传入信号、对齐与日期/资金覆盖)
uv run factorlib backtest stocks \
  --signal data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet \
  --align T_exec \
  --profile flat_fee
  # 如需先跑小窗口冒烟，可追加: --start-date 2024-01-02 --end-date 2024-03-31
```

### 5.2 回测产物说明

每次回测默认输出至 `runs/stocks_bt_YYYYMMDD_HHMMSS/`（或 `--output-dir` 指定目录）：

| 文件 | 内容说明 |
|---|---|
| `report.html` | 独立交互式诊断报告（净值与回撤曲线、月度收益热力表、交易成本拆解瀑布图、v4 分层/IC 图表） |
| `metrics.json` | 组合绩效指标、桥接审计报告 (`bridge_audit`)、探针报告 (`probe_report`) 及 `v4_stats`（含 IC/RankIC/分组收益/10 维风格暴露） |
| `daily_equity.csv` | 逐日资金权益、收益率、现金、杠杆、毛/净盈亏、佣金、滑点、印花税、换手率、阻断单数及基准收益 |

---

## 6. 完整 Python SDK 端到端实例（写因子 → 探针 → 桥接 → MOSEK 优化 → 回测）

```python
from pathlib import Path
import numpy as np
from factorlib.markets.stocks.config import load_stock_backtest_config, load_stock_fees_config
from factorlib.core.evaluate import evaluate_factor_v4_stats
from factorlib.core.probe import FactorDefinition, evaluate_factor_definition
from factorlib.core.report import generate_html_report
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.backtest import run_stock_backtest_pipeline
from factorlib.markets.stocks.bridge import SignalBridge
from factorlib.markets.stocks.profile import StocksProfile

# 1. Data: 加载 rq（自动挂载 barra 的 vwap_open_30m 标签与 10 维风格）与执行域 barra
prof = StocksProfile()
rq_panel = prof.load_panel(PanelSpec(version="rq"))
barra_panel = prof.load_panel(PanelSpec(version="barra"))

# 2. Factors: 编写因子 + 探针校验 + 后处理求值 + Layer 1 v4 统计评价
defn = FactorDefinition(
    name="vp_rev_combo",
    factor_type="expression",
    expression="neg(add(cs_zscore(ts_corr(close_hfq, log_amount, 20)), cs_zscore(ts_std(c2c_ret, 20))))",
    postprocess=["baseUniMask", "trdMask", "dropNewStock:120", "MAD:3", "zScore", "indNeut:sector", "decay:5", "rank"],
)
scores_rq, probe_rep = evaluate_factor_definition(defn, rq_panel)
v4_stats = evaluate_factor_v4_stats(scores_rq, rq_panel, profile=prof)

# 3. SignalBridge: 跨源单向投影至 barra (T_close 对齐)
scores_barra, bridge_rep = SignalBridge.from_panel(rq_panel, scores_rq, barra_panel, input_signal_alignment="T_close")
print("Bridge coverage:", bridge_rep.symbol_match_ratio, bridge_rep.non_null_coverage_ratio)

# 4. Positions: 本地 MOSEK + Barra 42 因子低秩 QP 组合优化（演示取最近 60 个交易日）
bt_cfg = load_stock_backtest_config(Path("configs/stocks/backtest.yaml"))
fees_cfg = load_stock_fees_config(Path("configs/stocks/fees.yaml"))
weights = prof.build_weights(
    scores_barra,
    np.zeros_like(scores_barra),
    barra_panel.mask,
    config=bt_cfg.portfolio,
    panel=barra_panel,
    reserve_cash=bt_cfg.execution.reserve_cash,
)

# 5. Orders & Returns: Rust 实盘撮合 + HTML 报告输出
res = run_stock_backtest_pipeline(barra_panel, weights, config=bt_cfg, fees=fees_cfg)
print(res.summary())
generate_html_report(res, Path("runs/sdk_demo/report.html"), v4_stats=v4_stats, probe_report=probe_rep)
```

---

## 7. 匿名因子库（`anon400`）剖析、融合建模与白盒代理工作流

Phase 5A/5B 新增独立模块 `python/factorlib/markets/stocks/anon400/` 与编排器 `python/factorlib/research/anon400_suite.py`，支持在不污染主 `Panel` / Rust `Engine` 的前提下处理大规模外部匿名因子（只读 `(F, T, N)` float32 memmap）。默认诊断运行不写入正式 `FactorRegistry`。

### 7.1 新增 5 个 CLI 命令

```bash
# 1. 构建按日期/证券键对齐的 anon400 只读 float32 立方体（约 16.34 GiB）
uv run factorlib data build-anon400 \
  --raw-dir data/raw/stocks/anon400 \
  --output-dir data/derived/stocks/anon400 \
  --rq-panel data/derived/stocks/rq_v2 \
  --barra-panel data/derived/stocks/barra_v2

# 2. 对匿名因子执行 Barra CNE5 XRay 风格/行业剥离、半衰期与 Spanning 剖析
uv run factorlib factor xray --help

# 3. 使用纯 rq 因果字典执行一级白盒代理匹配与 BH-FDR 检验（关闭自动 RiskView 挂载）
uv run factorlib factor decode --help

# 4. 高维分块 Ridge（float64 累加 X^T X）训练入口
uv run factorlib train ridge-highdim --help

# 5. 分项运行 Phase 5B 四组实证研究（1: 偏差与 XRay, 2: 12 单元融合对比, 3: 真实指数/摩擦/容量, 4: 白盒代理与历史留出）
uv run factorlib research anon400 --exp 1 --cube-dir data/derived/stocks/anon400 --rq-panel data/derived/stocks/rq_v2 --barra-panel data/derived/stocks/barra_v2 --raw-anon-dir data/raw/stocks/anon400 --whitebox-snapshot runs/phase5b/whitebox_pool_snapshot.json --dev-end-date 2021-12-31 --out-dir runs/phase5b/exp1
uv run factorlib research anon400 --exp 2 --cube-dir data/derived/stocks/anon400 --rq-panel data/derived/stocks/rq_v2 --barra-panel data/derived/stocks/barra_v2 --whitebox-snapshot runs/phase5b/whitebox_pool_snapshot.json --device cuda --out-dir runs/phase5b/exp2
uv run factorlib research anon400 --exp 3 --cube-dir data/derived/stocks/anon400 --rq-panel data/derived/stocks/rq_v2 --barra-panel data/derived/stocks/barra_v2 --index-bar data/raw/stocks/rq/benchmark/index_bar_1d.parquet --out-dir runs/phase5b/exp3
uv run factorlib research anon400 --exp 4 --cube-dir data/derived/stocks/anon400 --rq-panel data/derived/stocks/rq_v2 --barra-panel data/derived/stocks/barra_v2 --dev-end-date 2021-12-31 --holdout-start-date 2025-01-02 --out-dir runs/phase5b/exp4
```

### 7.2 实证报告与当前边界

- 完整实证结果、口径声明与人工复核清单见 **[《A 股匿名因子库（`anon400`）剖析、融合建模与白盒代理实证研究报告》](research/stocks_anon400_fusion_report.md)**。
- **状态边界**：`R-Exp1`（含 `14/400` 总收益及 `7/400` 特质收益半衰期 `不可估计`）、`R-Exp2` 信号与 `quantile_top20_ex_ante` 组合、`R-Exp3a` 与 `R-Exp4`（`wrote_formal_registry=false`）为 `已完成`；`R-Exp3b`（及依赖逐日真实成分权重的 Barra QP 指数增强）与 `R-Exp3c`（早盘 30 分钟容量）因真实数据缺失为 `数据不足暂停`。
- `2017–2024` 匿名数据仅作相对对照（上游筛选偏差未知）；`2025–2026` 纯 `rq` 评估为历史留出检验（非前瞻样本外）。
