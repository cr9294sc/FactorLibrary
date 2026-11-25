# 期货六阶闭环与双市场统一工作台浏览器端到端验收报告 (Futures Frontend E2E Testing Report)

**测试时间**：2026-11-25  
**测试环境**：`http://127.0.0.1:8080/`（FastAPI + Rust `factorlib_core` + 零构建原生 ES 模块前端）  
**回测窗口**：`2022-01-04 ~ 2024-12-31`（726 个有效期货交易日）  
**底座数据**：`data/derived/futures/v2`（4,046 交易日 × 97 品种，`2010-01-04 ~ 2026-08-31`，33 个研究字段 + 双执行时钟价 + 逐合约动态乘数/保证金与旧合约结转矩阵）  
**资金基准**：初始资金 `¥20,000,000`（2,000 万），最大保证金占用上限 `50%`（安全垫倍数 `1.1`）  
**执行方式**：真实 Chromium 浏览器全流程交互（顶部 `[A 股 | 期货]` 市场切换、Stage 1~6 全链路点击填报、Probe 静态探针、后台 GP 子进程、14 因子 MOSEK QP 单日诊断、SSE 异步回测进度、3-Tab 导出弹窗与切回 A 股回归抽测）；**ConsoleErrors = 0**，**HTTP >= 400（含 404/500）= 0**。

---

## 一、期货三大流派端到端实测绩效对比

| 核心指标 | 期货 TC1：期限结构 Carry 流派<br>(DSL + 规则波动率平价 + 真实费率) | 期货 TC2：量价微观结构流派<br>(STGP + Ridge + 14因子 MOSEK QP + 风格板块约束) | 期货 TC3：时序 CTA 趋势流派<br>(TS 模式 + StrategyBase + 3bps 平费率) |
| :--- | :---: | :---: | :---: |
| **回测目录 ID** | `fut_cl_20261125_110717_001` | `fut_cl_20261125_110944_002` | `fut_cl_20261125_111446_001` |
| **研究池与时钟** | 商品期货 (`65` 活跃 / 日均 `57.1`)<br>`day_open_30m`（统一日盘 09:00） | 商品期货 (`65` 活跃 / 日均 `57.1`)<br>`day_open_30m`（统一日盘 09:00） | 全品种 (`73` 活跃 / 日均 `63.8`)<br>`session_open_30m`（首开盘 21:00/09:00） |
| **算法载体** | `cs_zscore(ry_ann)`<br>+ `MAD:3.0 → indNeut:sector → zScore` | `fut_carry_cs` + `gp_fut_carry_rev_42` + `gp_fut_oi_mom_42`<br>Purged WF `Ridge (y_5)` | `ts_mean(delta(close, 5), 10)`<br>`TS` 流派（未做截面去均值） |
| **组合优化模式** | `Rule-InvVol` (CS, 板块中性, 目标波 `10%`) | `MOSEK` 14 因子 QP (`CARRY<=0.30`, `黑色金属<=0.30`) | `StrategyBase:FuturesVolTargetCtaStrategy` |
| **费率模式** | 真实分品种交易所费率 (`realistic`, 97 品种) | 真实分品种交易所费率 (`realistic`, 97 品种) | **统一单边 3bps 平费率 (`flat = 0.0003`)** |
| **信号 RankIC / 特质 IC** | `0.0159 / -0.001` | `0.0057 / 0.022` | `-0.0273 / -0.153`（TS 方向胜率 `49.5%`, 自相关 `0.9736`, 均持 `14.3d`） |
| **年化净收益率** | `-2.99%` | `-13.86%` | `-2.57%` |
| **夏普 / Sortino / Calmar** | `-0.43` / `-0.60` / `-0.14` | `-1.39` / `-1.81` / `-0.37` | `-0.26` / `-0.38` / `-0.12` |
| **最大回撤 (MaxDD)** | `-21.12%` | `-37.85%` | `-21.45%` |
| **日均单边换手率** | `31.80%` | `104.98%` | `21.26%` |
| **平均保证金率 / 平均杠杆** | `41.9% / 1.90x` | `42.9% / 1.93x` | `16.6% / 0.76x` |
| **成交笔数 / 换月次数** | `14,037 笔 / 930 次换月` | `11,610 笔 / 212 次换月` | `20,837 笔 / 830 次换月` |
| **阻断订单拆解** | `7 笔`（涨停买 `1` / 单边 `4` / 无量 `2`） | `583 笔`（涨停 `1` / 跌停 `1` / 单边 `5` / 无量 `576`） | `504 笔`（涨停 `2` / 单边 `4` / 无量 `498`） |
| **年化成本拆解 (费/滑/换月)** | 手续费 `-0.53%` · 滑点 `-2.18%` · 换月 `-0.79%` | 手续费 `-1.92%` · 滑点 `-7.18%` · 换月 `-0.37%` | 手续费 `-1.61%` · 滑点 `-1.01%` · 换月 `-0.55%` |

---

## 二、2022–2024 分年度表现与品种穿透诊断

### 1. TC1（期限结构 Carry · 规则波动率平价）
- **2022 年 (242d)**：组合 `+4.03%` vs 在池等权商品指数 `+6.56%`（超额 `-2.53%`, Sharpe `0.58`, MaxDD `-8.56%`, 日均换手 `30.12%`）
- **2023 年 (242d)**：组合 `-11.03%` vs 基准 `+4.39%`（超额 `-15.43%`, Sharpe `-2.04`, MaxDD `-12.53%`, 日均换手 `33.08%`）
- **2024 年 (242d)**：组合 `-0.99%` vs 基准 `-4.15%`（超额 **`+3.17%`**, Sharpe `-0.14`, MaxDD `-6.21%`, 日均换手 `32.21%`）
- **品种正/负贡献 Top 3 / Bottom 3**：正贡献 `P +3.63%, M +2.66%, EC +2.59%`；负贡献 `PK -2.86%, NR -2.40%, PG -2.29%`。

### 2. TC2（STGP + Ridge + 14 因子 MOSEK QP）
- **2022–2024 分年度**：2022 年 `-21.39%`（Sharpe `-1.98`）、2023 年 `-10.33%`（Sharpe `-1.22`）、2024 年 `-7.63%`（Sharpe `-0.83`）。
- **14 因子归因洞见**：特质 Alpha 年化贡献 **`+17.02%`**，但无换手惩罚抑制下日均换手达 `104.98%`，交易成本（手续费 `-1.92%` + 滑点 `-7.18%`）与风格暴露回撤侵蚀了纯 Alpha 收益，验证了归因系统对风控/换手参数调优的精确指引能力。

### 3. TC3（时序 CTA + 自定义 `StrategyBase` + `session_open_30m` + 3bps 平费率）
- **2022 年 (242d)**：组合 `+3.90%` vs 基准 `+4.88%`（Sharpe `0.41`, MaxDD `-12.20%`, 换手 `21.41%`）
- **2023 年 (242d)**：组合 `-0.11%` vs 基准 `+4.11%`（Sharpe `0.02`, MaxDD `-7.23%`, 换手 `20.10%`）
- **2024 年 (242d)**：组合 `-10.59%` vs 基准 `-2.37%`（Sharpe `-1.65`, MaxDD `-10.96%`, 换手 `22.26%`）
- **品种正/负贡献 Top 3 / Bottom 3**：正贡献 `SN +9.18%, NI +8.32%, LC +6.14%`；负贡献 `SS -0.63%, PP -0.33%, PF -0.23%`。
- **3-Tab 一键导出核验**：Tab 1 YAML 正确输出 `session_open_30m` 与 `flat` 模式；Tab 2 输出完整 `.venv/bin/python scripts/run_futures_backtest.py ...` 复现命令；Tab 3 导出独立 `ExportedFuturesStrategy(StrategyBase)`（`futures_strategy.py`）。

---

## 三、双市场切换隔离与 4 项遗留问题闭环核验

| 核验项目 | 实测现象与结果 | 状态 |
| :--- | :--- | :---: |
| **ES 模块加载与静态资产** | `/styles/editorial.css` 与全部 12 个 `/closed_loop/*.js` 模块均返回 HTTP 200；Browser ConsoleErrors = 0；HTTP >= 400 = 0 | **PASS** |
| **双市场状态严格隔离** | 从期货 2~3 次迭代切回「A 股」后，`迭代次数: 0`、因子池为 `0`、Stage 5 无期货进度/摘要残留，A 股与期货草稿及历史运行互不污染 | **PASS** |
| **Fix #1：导出 `reserve_cash` 语义对齐** | A 股 Stage 5 设 `invest_ratio = 0.90`，导出提示条与 Tab 1 原生 `backtest.yaml` 准确输出 `invest_ratio: 0.9`、`cash_reserve_ratio: 0.1`，且不含歧义 `reserve_cash:` 字段 | **PASS** |
| **Fix #2：Stage 2 Probe 依赖展示** | 期货 `cs_zscore(ry_ann)` + `indNeut:sector` 准确渲染显式依赖 `ry_ann`、隐式依赖 `sector[indNeut]`、算子 `cs_zscore`；A 股 `-ts_sum(c2c_ret, 5)` 准确渲染 `c2c_ret(5d)` 与 `ts_sum, neg` | **PASS** |
| **Fix #3：GP 后台轮询保留 PID** | 启动 STGP 子进程后，`#gpRunMsg` 在 3 秒异步轮询期间持久保留 `(PID=3635)` 徽标，未被后续状态文本覆盖 | **PASS** |
| **Fix #4：市场感知 LP 单标的上限提示** | 期货选 `lp` 且留空 `maxSingleW` 时 `#lpCapAdviceBanner` 提示 `10%~15%（如 0.12）` 且 `#lpSolveRiskBadge` 同步出现，一键填入 `0.12` 后消失；切回 A 股后提示 `1%~2%（如 0.015）` 并一键填入 `0.015` | **PASS** |
| **E2E 现场发现并修复的额外缺陷** | 初次跑 TC3 时暴露 `FuturesVolTargetCtaStrategy` 对 `self.dataloader.vol` (`97,`) 与活跃子集 `signals` (`70,`/`61,`) 未按品种对齐导致的广播 `ValueError`，以及跨市场切换时 Stage 5 进度条未隐藏；已修复 [market_schema.js](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/closed_loop/market_schema.js)、[strategy_export.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/strategy_export.py) 与 [app.js](file:///home/cr9294/repos/FactorLibrary/python/factorlib/frontend/closed_loop/app.js) 并复测全绿 | **FIXED & PASS** |

---

## 四、E2E 关键截图证据索引

所有截图均归档于浏览器取证目录（`/home/cr9294/.gemini/antigravity/brain/ff341aa1-9a5c-450f-9425-4c1ad36c049f/browser_sandbox/screenshots/`）：

- `step_140_shot_1.png`：TC1 Stage 2 Probe 静态探针（`ry_ann` / `sector[indNeut]` / `cs_zscore` + 20 分箱直方图）
- `step_167_shot_1_case1_stage6_kpi_charts.png`、`step_167_shot_2_case1_stage6_equity_attr.png`、`step_167_shot_3_case1_stage6_yearly_symbols.png`：TC1 Stage 6 完整 KPI、净值基准曲线、成本归因、分年度与品种 Top/Bottom 贡献表
- `step_173_shot_1_case2_lp_warning.png`：TC2 Stage 4 期货 LP 模式 `10%~15% (0.12)` 引导与 `lpSolveRiskBadge` 提示
- `step_184_shot_1_case2_stage6_kpis.png`、`step_184_shot_2_case2_stage6_14f_attr.png`、`step_184_shot_3_case2_stage6_cost_attr.png`：TC2 Stage 6 KPI 与 14 因子收益归因图表
- `step_212_shot_1_case3_stage4_custom_1day_solve.png`：TC3 Stage 4 `FuturesVolTargetCtaStrategy` 单日诊断 `[SOLVED]`
- `step_216_shot_1_case3_tc3_stage6_kpis_charts.png`、`step_216_shot_2_case3_tc3_stage6_leverage_margin.png`、`step_216_shot_3_case3_tc3_stage6_symbol_contrib.png`、`step_216_shot_4_case3_tc3_export_tab3_strategy.png`：TC3 Stage 6 CTA 绩效、保证金/杠杆曲线、品种贡献与 Tab 3 `futures_strategy.py` 导出
- `step_199_shot_1_case4_stocks_export_tab1_yaml.png` & `step_218_shot_1_case4_stocks_stage5_clean.png`：A 股双市场切回隔离、Stage 5 洁净状态与原生 YAML `invest_ratio` / `cash_reserve_ratio` 导出核验
