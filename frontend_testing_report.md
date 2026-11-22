# FactorLibrary A 股量化六阶闭环工作台：前端端到端交互测试与问题诊断报告

> **测试环境与目标**：
> - **访问入口**：`http://127.0.0.1:8080/`（FastAPI + Uvicorn + 纯原生 ES/DOM 响应式工作台）
> - **测试用例**：基于 FIN6106 Assignment 3 策略包（`strategy.py`, `config.yaml`, `config_gp.yaml`, `README.md`）
> - **交互方式**：全程通过浏览器自动化智能体（Browser Subagent）模拟用户点击、输入、诊断与回测流转。

---

## 目录
1. [关于「能不能直接使用 computer use 来操作」的架构解答](#1-关于能不能直接使用-computer-use-来操作)
2. [全流程端到端交互执行实录](#2-全流程端到端交互执行实录)
3. [量化绩效结果与策略对齐分析](#3-量化绩效结果与策略对齐分析)
4. [中途遭遇问题全面统计与缺陷评级表](#4-中途遭遇问题全面统计与缺陷评级表)
5. [改进与工程修复建议](#5-改进与工程修复建议)

---

## 1. 关于「能不能直接使用 computer use 来操作」

### 明确结论
**不能（在当前环境），并且强烈不建议针对 Web 页面采用 Computer Use。**

### 原因对比与技术解析

| 维度 | OS 层 Computer Use（桌面像素级控制） | 浏览器原生智能体 / Chrome DevTools MCP |
| :--- | :--- | :--- |
| **工作原理** | 通过截取整个 OS 桌面屏幕，由多模态大模型预测 `(x, y)` 像素坐标，生成虚拟鼠标点击、拖拽与键盘按键。 | 基于 CDP (Chrome DevTools Protocol) / DOM 树精确寻址（`#extParquetPath`, `#runBacktestBtn`）。 |
| **当前环境可行性** | **不可行**。本机运行于 Linux (WSL2 / 无头容器环境)，未配置物理显示服务器（X11/Wayland 桌面会话），无桌面 GUI 窗口管理器可供接管。 | **完全可行**。基于 Headless Chromium / Chrome for Testing，直接在沙箱中运行并提供毫秒级响应。 |
| **交互精度与健壮性** | **脆弱易失误**。极易受分辨率缩放、页面局部滚动条、动态高度伸缩影响，易点偏或误触；长文本粘贴容易乱码。 | **绝对精准**。直接调用 DOM 节点并触发真实事件监听，不受视口尺寸、折叠卡片位置影响。 |
| **可观测性与网络调试** | **完全黑盒**。仅能看到页面渲染出的像素，无法获知 HTTP 请求是 Pending、504 超时还是 Console 报错。 | **全面透明**。实时捕获每个 API 的响应耗时（如捕获 `reload` 耗时 60s、`backtest` 耗时 567s）、状态码与 JavaScript 异常。 |

**因此，操作本地或线上 Web 应用的最佳方案是使用 Antigravity 内置的 Browser 智能体或 Chrome DevTools MCP 插件。**

---

## 2. 全流程端到端交互执行实录

```mermaid
flowchart TD
    S1["1. Data\n(校验加载面板)"] -->|耗时 ~60s| S2["2. Factors\n(暂存池: 0/可跳过)"]
    S2 -->|外部信号模式| S3["3. Predictions\n(导入 shifted_signal.parquet\n强制 T_exec 审计)"]
    S3 -->|审计通过 685×5642| S4["4. Positions\n(单日 MOSEK 诊断 846ms\n配置单票0.625%与换手)"]
    S4 --> S5["5. Orders\n(2000万资金 / 千3单边费\nvwap_open_30m / 触发回测)"]
    S5 -->|567s 计算与撮合| S6["6. Returns\n(绩效监控看板\nBarra 归因 / 导出弹窗)"]
```

### Stage 1 · Data（数据底座与桥接）
- **输入路径**：
  - 特征域路径：`data/derived/stocks/rq`（2,677 交易日 × 5,478 标的，2015-11-02 ~ 2026-11-06）
  - 执行域路径：`data/derived/stocks/barra`（2,628 交易日 × 5,642 标的，2016-01-06 ~ 2026-11-10）
- **操作与响应**：
  - 点击「校验 / 加载面板」按钮。
  - 数据健康条正常亮起：`RiskView 跨源挂载 [vwap_open_30m + 10 风格]`、`Barra RiskStore (42×42 COV)`、`MOSEK 求解器就绪 (mosek.lic 有效)`。
  - 接口 `POST /api/stocks/closed-loop/reload` 耗时 **~60 秒** 返回 200 OK。

### Stage 2 · Factors（因子生产线）
- **页面核验**：
  - 包含 `Expression (Rust DSL)`、`Python (compute)`、`GP 挖掘` 三个 Tab，右侧算子词典包含 102 个算子。
  - 因子暂存池为 0。界面没有限制外部信号必须定义因子，可直接点击底部按钮前往 Stage 3。

### Stage 3 · Predictions（信号合成与桥接审计）
- **输入与配置**：
  - 切换至「外部信号导入 (Parquet)」Tab（`#ptab-ext`）。
  - 下拉选择发现的本地预合成信号文件：`data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet`。
  - 对齐方式覆盖选择：`强制 T_exec`（对应课程策略中已对齐执行日）。
  - 点击「生成预测信号并桥接审计」（`#genSignalBtn`）。
- **审计反馈**：
  - 成功生成信号 ID：`sig_decb7bed819b`
  - 矩阵维度：`685 × 5642`（日期区间 `2024-01-02 ~ 2026-11-10`）
  - 标的映射率：`100.0%`，非空有效覆盖率：`52.9%`
  - 截面 RankIC / 特质 RankIC：`0.0636`，ICIR：`1.072`，IC 胜率：`86.0%`。

### Stage 4 · Positions（组合构建与单日诊断）
- **策略参数映射**：
  - 单票上限 `maxSingleW`: `0.00625`（对应 `h_max: 0.00625`）
  - 日换手硬上限 `maxDailyTo`: `0.3`（对应 `tvr: 0.3`）
  - 换手惩罚 `turnoverPenaltyInput`: `0.7`（对应 `trade_penalty: 0.7`）
  - 启用 `SignalShaper`，平滑记忆系数 `shaperMemory`: `0.7`（对应 `smooth_alpha: 0.7`）
- **单日诊断**：
  - 点击「⚡ 单日 MOSEK 求解快速诊断」按钮。
  - 返回结果：`[SOLVED] 截面日 2025-07-01 · 求解器: MOSEK (optimal)`，单日耗时 `846.4 ms`，入选股票 `157 只`，最大权重 `0.63%`（`0.00625`），目标权重和 `98.0%`。

### Stage 5 · Orders（Rust 撮合状态机与回测执行）
- **配置与撮合规则**：
  - 初始资金：`20000000`（2,000 万 CNY）
  - 保留现金比例 / 仓位系数：`0.9`
  - 成交价窗口：`vwap_open_30m_adj`
  - 费率模式：单选「统一单边费率 (flat)」，`0.003`（千分之三对账模式）
  - 微观交易约束：开启 T+1、100 股整手、停牌阻断、涨跌停阻断。
- **回测执行**：
  - 点击「运行全链路回测」按钮。
  - 进度条在 `49%` 跃迁至 `85%` 后挂起等待。由于需要对 685 个交易日逐日执行 MOSEK 凸优化求解（约 5600 变量 QP），后端同步计算共耗时 **567.14 秒（约 9.45 分钟）** 后完成回测并生成 `runs/stocks_bt_20261122_112325_1`。
- **撮合结果卡片**：
  - 累计成交笔数：`49,193 笔`
  - 阻断订单拆解（T+1 / 涨跌停 / 停牌）：`5,961 / 13,547 / 7,587`（共 `27,095` 笔被微观规则阻断）
  - 有效平均仓位：`97.5%`
  - 年化交易成本拖累：`-1.16%`

![Stage 5 撮合摘要](/home/cr9294/.gemini/antigravity/brain/2d040b33-023f-451c-abf5-0fea438dc91f/screenshots/stage5_orders_summary.png)

### Stage 6 · Returns & Adjustment（绩效监控与策略导出）
- **看板展示**：
  - 净值曲线图与水下回撤曲线正常渲染。
  - Barra CNE5 10 维风格暴露与分年度表现正常统计。
  - 独立 `report.html` 链接有效。
  - 顶部「导出配置 / CLI / 策略」弹窗成功生成对应的 YAML、CLI 及 `strategy.py`。

![Stage 6 绩效看板 KPI 与净值](/home/cr9294/.gemini/antigravity/brain/2d040b33-023f-451c-abf5-0fea438dc91f/screenshots/stage6_kpi_nav.png)

![Stage 6 风格暴露与年度拆解](/home/cr9294/.gemini/antigravity/brain/2d040b33-023f-451c-abf5-0fea438dc91f/screenshots/stage6_barra_yearly.png)

![导出策略弹窗](/home/cr9294/.gemini/antigravity/brain/2d040b33-023f-451c-abf5-0fea438dc91f/screenshots/export_strategy_modal.png)

---

## 3. 量化绩效结果与策略对齐分析

### 回测指标对比表

| 指标 | 工作台前端回测结果 (Barra QP + Shaper) | 用户原策略 (README.md - PatientRebalancer LP) | 差异原因解析 |
| :--- | :---: | :---: | :--- |
| **回测区间** | 2024-01-02 ~ 2026-11-10 (685 天) | 2020-07-02 ~ 2025-07-02 (1,211 天) | 前端默认开始日期限制在 2024 年初（需手动修改全局日期） |
| **累计净收益** | **+44.31%** (年化 +14.47%) | **+247.4%** | 时间跨度差异 + 目标函数数学模型不同 |
| **夏普比率 (Sharpe)** | **0.66** | **1.155** | 原策略为纯 LP 信号最大化；工作台 QP 增加了方差惩罚与风格收缩 |
| **最大回撤 (MaxDD)** | **-29.17%** | **-28.5%** | 两者回撤水平非常接近（~29%），主要发生在 2024 年初小微盘流动性冲击期 |
| **日均换手率** | **1.28%** | **5.0%** | 前端 QP 换手控制更为严苛，交易活跃度降低 |
| **累计手续费与成本** | **约 78.4 万元** (费用 64 万 + 滑点 14 万) | **约 527 万元** | 换手率显著降低使得交易摩擦成本缩减至原来的 1/7 |
| **平均持股数量** | **约 157 只** (max_w: 0.625%) | **约 160 只** (h_max: 0.00625) | 均精确满足 $1 / 0.00625 = 160$ 票箱体约束 |

---

## 4. 中途遭遇问题全面统计与缺陷评级表

本次前端测试共识别出 **11 项问题与体验瓶颈**，按严重程度分级如下：

| 编号 | 严重级别 | 所属环节 | 核心问题描述 | 影响与表现 |
| :---: | :---: | :---: | :--- | :--- |
| **BUG-01** | **P0 (阻塞)** | **Stage 5 / API** | **`POST /api/stocks/closed-loop/backtest` 长时间同步阻塞 FastAPI 事件循环** | 685 天逐日 MOSEK 求解耗时 567 秒，在 `async def` 路由中同步执行，导致 Uvicorn 主事件循环完全被阻塞，连带导致导出弹窗、状态轮询等所有并发请求死锁挂起。 |
| **BUG-02** | **P1 (核心缺失)** | **Stage 4** | **不支持上传或执行自定义 Python `StrategyBase` 类** | 前端仅提供内置的 Barra QP 与规则法（Top-N/分位），无法直接挂载用户的 `PatientRebalancer` 源码；缺乏纯 `LP` 优化与 `hysteresis_band` 开关。 |
| **BUG-03** | **P1 (参数失真)** | **导出弹窗** | **导出 YAML 与 CLI 命令的信号对齐参数覆盖失效** | Stage 3 明确设置了 `T_exec` 强制覆盖，但导出的 `backtest.yaml` 与 CLI 仍然导出默认的 `T_close`，用户直接运行导出的命令会导致信号二次 shift。 |
| **BUG-04** | **P2 (表单歧义)** | **Stage 5** | **`reserveCashInput` 字段承担双向正反语义** | 标题写作「保留现金比例 / 仓位系数」，文档注明 `0.02=保留2%现金，0.90=90%仓位`。实际输入 `0.9` 后，实盘撮合的平均仓位却为 `97.5%`，逻辑混淆。 |
| **BUG-05** | **P2 (数据展示)** | **Stage 6** | **五分位分层收益 (G1–G5) 全部显示为 0.0%** | 在外部 Parquet 信号 + Barra QP 组合下，Stage 6 顶部的五分位柱状图未能正常计算分层收益，数据丢失。 |
| **BUG-06** | **P2 (基准数据)** | **Stage 6** | **基准指数净值在 2025-07 之后拉平断流** | `000905.SH` 基准 CSV 仅更新至 2025 年 7 月，导致 2025 下半年至 2026 年基准收益被填补为水平直线（0.00%）。 |
| **BUG-07** | **P2 (文件下载)** | **Stage 6** | **`daily_equity.csv` 下载链接打开空白标签页** | `<a>` 标签采用 `target="_blank"` 且后端可能未声明 `Content-Disposition: attachment`，导致浏览器直接尝试加载而非下载，最终超时空白。 |
| **BUG-08** | **P3 (UI 响应)** | **Stage 5 / 6** | **前端进度条为虚假阶段预估，且 Stage 6 无法自动重绘** | 进度条迅速到达 85% 后假死长达 8 分钟；当后端回测完成时，停留在 Stage 6 的页面不会自动更新图表，必须切走再切回。 |
| **BUG-09** | **P3 (交互遮挡)** | **全局** | **右下角 Toast 弹窗遮挡底部主流程导航按钮** | 每次操作成功或失败后弹出的黑色 Toast 浮窗正好覆盖「返回」与「下一步」操作按钮，用户必须等待几秒或手动点击右上角关闭。 |
| **BUG-10** | **P3 (控件回弹)** | **Stage 3** | **`extQuickSelect` 选定文件后自动重置回占位项** | 点击下拉框选择 `shifted_signal.parquet` 后，虽然下方路径填充成功，但下拉框自身瞬间弹回 `"-- 手动输入或选择 ... --"`，视觉反馈不直观。 |
| **BUG-11** | **P3 (耗时无反馈)** | **Stage 1** | **`POST /reload` 耗时 60 秒且无 Loading 状态** | 点击「校验 / 加载面板」后按钮未置灰、无加载 Spinner，用户容易以为点击失效而反复重复点击。 |

---

## 5. 改进与工程修复建议

### 1. 架构改造：将回测路由改造为异步任务队列（Celery / BackgroundTasks + SSE）
- **现状瓶颈**：当前回测为单个 HTTP 长连接，耗时 5~10 分钟极易被反向代理（Nginx/Cloudflare）掐断（504 Gateway Timeout），且单 Worker 会阻塞其他所有请求。
- **改造方案**：
  1. `POST /api/stocks/closed-loop/backtest` 接收任务后立即返回 `202 Accepted` 与 `task_id`，将繁重回测移入进程池或线程池；
  2. 提供 `GET /api/stocks/closed-loop/tasks/{task_id}/progress` 轮询或基于 SSE (`EventSource`) 推送真实逐日求解进度（如 `正在求解 2024-05-10 [120/685]...`）；
  3. 完成后通知前端直接拉取结果渲染。

### 2. 功能增强：开放自定义策略注入与纯 LP 优化模式
- 在 Stage 4 增加第三个 Tab：`自定义 StrategyBase (Python 脚本)`；
- 允许用户直接选择本地 `strategy.py` 文件或在线粘贴代码，并在 `run_backtest` 中直接实例化执行 `generate_positions(signals, last_hold)`；
- 在凸优化配置中增加 `mode: "lp"` 开关及 `hysteresis_band` 参数，满足课程 assignment 等以换手为核心惩罚项的高夏普策略回测需求。

### 3. 数据与配置一致性修复
- **对齐参数修复**：在 `closed_loop.py` 的 `export_artifacts` 与 `run_backtest` 中，优先读取 `body["predictions"]["ext_align_override"]`，确保 Stage 3 的 `T_exec` 能够完整透传至导出的 YAML 和 CLI。
- **下载响应头**：在 `api_stocks_closed_loop_csv` 中显式设置 `headers={"Content-Disposition": f"attachment; filename={filename}"}`，并在前端 `<a>` 标签加上 `download` 属性。
- **基准数据补齐**：自动使用 `rq` 数据源中的 `000905.XSHG` 收盘价将基准数据延展至 2026-11-10，消除 2025 年 7 月后的基准平线假象。
