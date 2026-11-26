# FactorLibrary 量化研究（QR 优先）补全与实习经历改造蓝图

> **编制日期**：2026-11-26  
> **目标定位**：将现有具备扎实工程底座的 `FactorLibrary` 平台，补齐实证因子资产、多模型消融与多重检验统计审计，改造为面向**头部量化私募量化研究员（Quant Researcher, QR）**岗位的双市场（**A 股指增 + 商品期货 CTA**）高质量实习经历。  
> **核心原则**：在简历与面试叙事中保持 **85% 量化研究实证 + 15% 工程痛点修坑**；每一项研究结论与指标均由本地严格 Lockbox 样本外（OOS）实验可复现支撑。

---

## 一、现状诊断：从“平台工程”到“QR 实习经历”的差距

| 维度 | 当前仓库真实状态 | QR 面试官视角下的核心缺口 |
| :--- | :--- | :--- |
| **工程与数据底座（已超标）** | Rust + Python 双语 106 算子、双市场数据底座（A 股 `rq`+`barra` 2016–2026 5642 股；期货 `v2` 2010–2026 97 品种含分钟微结构/展期/仓单/龙虎榜）、Barra CNE5 42 因子与期货 14 因子风险模型、MOSEK 凸优化、防前视摄动测试。 | **工程味过重**：若简历仅强调“实现了 106 个算子/搭建 FastAPI 工作台”，易被归类为 **QD（量化开发）**。工程能力必须压缩为“发现并解决回测失真、时钟错配、防前视漏洞”的研究支撑项。 |
| **因子与策略沉淀（核心短板）** | [factors.sqlite](file:///home/cr9294/repos/FactorLibrary/data/registry/factors.sqlite) 仅收录 **9 条因子**（期货 4 条 seed，A 股 5 条且 4 条为同源量价变体）；`runs/` 目录下多为功能验收冒烟回测，尚无系统性 OOS 正超额/高 Sharpe 策略闭环实证。 | **缺少成体系 Alpha 资产**：面试官必问“因子经济逻辑、特质 IC/IR、因子间相关性控制、合成模型消融、组合优化与风控贡献拆解”，必须补齐扎实且可复现的实证结果。 |
| **防过拟合统计学审计（缺失）** | [evaluate.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/evaluate.py) 与 [admission_audit.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/core/admission_audit.py) 已具备 IC/RankIC/Spanning 正交检验，但缺少**多重检验校正与样本外过拟合统计检验**。 | 无论是 A 股 GP/DL 挖因子还是期货 [member_crowd_consist_strategy.py](file:///home/cr9294/repos/FactorLibrary/configs/futures/member_crowd_consist_strategy.py) 复现研报，若无 **DSR / PBO / 参数稳健性高原**，难以抵御“调参过拟合”质疑。 |

---

## 二、总体架构与 2–3 周实施路线图

两条研究线在方法论上完全正交互补：**A 股主攻横截面多因子指增（Barra + 凸优化）**，**期货主攻中低频时序 CTA（趋势 + 拥挤度/基本面过滤与微结构风控）**，底层共用一套**多重检验防过拟合统计审计模块**。

```mermaid
flowchart LR
    P0["Phase 0 (Day 1-3)\n通用防过拟合审计模块\nDSR / CSCV-PBO / 参数高原热力图"]
    P1["Phase 1 (Day 4-10)\nA 股指增全链路研究\n中证1000为主 / 中证500对照"]
    P2["Phase 2 (Day 11-16)\n期货时序 CTA 研究\n研报证伪 -> 趋势+拥挤度+基本面过滤"]
    P3["Phase 3 (Day 17-20)\n研究报告归档 + 真实指标回填\n简历 STAR 定稿与模拟拷打演练"]

    P0 --> P1
    P0 --> P2
    P1 --> P3
    P2 --> P3
```

### 阶段 Checklist
- [x] **Phase 0**：完成 `overfitting_audit.py`（DSR、CSCV/PBO、参数高原稳健性、Markdown/HTML SVG 报告）、`audit_overfitting.py` CLI 与单测，全量门禁通过。
- [x] **Phase 1**：完成 A 股 4 大经济逻辑族因子池（40 候选→22 低相关入选 + 3 STGP 正交增量），在严格 OOS（2022–2026.11）完成 4 组实证实验（`S-Exp1` ~ `S-Exp4`）并归档至 [stocks_zz1000_enhancement_report.md](file:///home/cr9294/repos/FactorLibrary/docs/research/stocks_zz1000_enhancement_report.md)。
- [x] **Phase 2**：实现期货多周期趋势 CTA 与展期/仓单/会员拥挤度门控融合策略 [cta_strategies.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/cta_strategies.py)，在严格 OOS（2022–2026.08）完成 4 组实证实验（`F-Exp1` ~ `F-Exp4`）并归档至 [futures_cta_research_report.md](file:///home/cr9294/repos/FactorLibrary/docs/research/futures_cta_research_report.md)。
- [x] **Phase 3**：将真实 OOS 实证数字回填至简历 STAR 模板与面试拷打 Q&A 手册，完成端到端可复现校验。

---

## 三、Phase 0：通用多重检验与回测过拟合审计模块

- **目标文件**：
  - 核心算法：`python/factorlib/core/overfitting_audit.py`（严格遵守 `core/` 不导入 `markets/` 边界约束）
  - CLI 工具：`scripts/audit_overfitting.py`（支持宽表 CSV/Parquet 与直接读取 `runs/*/daily_equity.csv` 对齐分析）
  - 单元测试：`tests/python/test_overfitting_audit.py`
- **核心统计检验指标**：
  1. **Probabilistic Sharpe Ratio (`PSR`) & Deflated Sharpe Ratio (`DSR`)**：基于 Bailey & López de Prado (2014)，引入收益率偏度 $\gamma_3$ 与 **Pearson 总峰度** $\gamma_4$ 修正 Sharpe 标准误，并利用 $N_{\text{trials}}$ 及相关矩阵特征值 Participation Ratio 估计的有效独立试验数 $N_{\text{eff}}$ 计算多重检验零假设期望最大 Sharpe $E[\max SR]$。
  2. **CSCV / PBO（Combinatorially Symmetric Cross-Validation）**：将等长连续时间块划分为偶数 $S$ 份（默认 $S=16$），枚举 $\binom{S}{S/2}$ 组合切分 IS/OOS，统计样本内最优策略在样本外落入中位数以下的过拟合概率 $\text{PBO}$、OOS 亏损概率、`logit` 分布与 IS-OOS 性能退化斜率。
  3. **参数高原稳健性（Parameter Sensitivity）**：对 1D/2D 参数网格计算峰值、Moore 邻域均值与高原稳健比 `plateau_ratio = neighbor_mean / peak_value`，并在 HTML 报告中生成自包含 SVG 直方图与热力图。

---

## 四、Phase 1：A 股中证 1000（主）/ 中证 500（辅）指数增强全链路研究

> **样本切分红线**：`2016–2020` Train、`2021` Valid、`2022–2026` 严格 Lockbox OOS（完整涵盖 2022 熊市、2023 小微盘抱团、**2024.01–02 微盘流动性危机**、2024.09 急涨与 2025–2026 震荡市）。

### 4.1 需补开发资产
1. **逻辑因子池配置**：`configs/stocks/alpha_library_v1.yaml` + 注册脚本 `scripts/register_stocks_alpha_pool.py`
   - 基于 [fields.json](file:///home/cr9294/repos/FactorLibrary/data/derived/stocks/rq/fields.json) 真实字段设计 4 大逻辑家族（35–45 个手工因子），统一经 `baseUniMask -> trdMask -> dropNewStock(120) -> MAD(3) -> indNeut -> riskNeutMulti(SIZE,SIZENL,RESVOL,LIQUIDTY)` 校验：
     - **机构/散户筹码与笔均成交微结构族**（`num_trades`、`avg_trade_size`、`turnover_rate`）：大单吸筹动量、笔均成交额突变与收益背离、低换手缩量突破；
     - **量价背离与日内振幅结构族**（`open/high/low/close/vwap/amount`）：量价相关性反转、上下影线非对称博弈、日内收益 vs 隔夜跳空剪刀差、流动性冲击弹性；
     - **波动率偏度与尾部风险族**（`c2c_ret`）：特质波动率异象、上行/下行半方差偏度、极端收益 Lottery Demand 反转惩罚；
     - **估值-量价交互族**（`pe_ratio_ttm`、`pb_ratio_lf`、`ps_ratio_ttm`、`circ_mv`）：低估值叠加低换手质量、估值分位锚定反转。
2. **A 股研究实证套件**：`scripts/run_stocks_research_suite.py`，产出研究报告 `docs/research/stocks_zz1000_enhancement_report.md`。

### 4.2 4 组必跑 OOS 实证实验
| 实验编号 | 消融对照组 | 核心研究结论目标 |
| :--- | :--- | :--- |
| **S-Exp1：因子池与正交增量** | 4 大逻辑族手工库（`\|corr\| < 0.6` 去重）+ [run_gp.py](file:///home/cr9294/repos/FactorLibrary/scripts/run_gp.py) 多岛 STGP 增量 + [spanning.rs](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/metrics/spanning.rs) Spanning 检验 | 输出每个入库因子的总 RankIC、**Barra 42 因子中性后特质 RankIC / ICIR**、截面换手率、STGP 边际增量 IC 与 DSR。 |
| **S-Exp2：双标签与多模型合成消融** | 标签：`y_5`（总收益）vs `y_idio_5`（Barra 纯特质收益）<br>模型：Equal Weight / Rolling ICIR / Ridge / LightGBM vs PyTorch `GRU` / `ST-Attention`（[loss.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/dl/loss.py) 日内截面 IC + 换手惩罚 Loss，在本地 RTX 4070 SUPER 实跑） | 定量证明：`y_idio_5` 训练压低隐性风格暴露；树模型与神经网络的预测低相关性及集成后 RankIC/ICIR 净增量；换手 Loss 对费后净值的改善。 |
| **S-Exp3：Barra 组合优化消融** | 在**中证 1000（主）与中证 500（辅）**上对比：<br>① Top-10% 等权基准 → ② 行业中性化权重 → ③ MOSEK Barra 42 因子严格约束 QP（成分偏离/风格敞口/非对称换手惩罚） → ④ 叠加 `DynamicRiskGuard`（[optimizer.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/optimizer.py)），全部经 [stocks.rs](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/stocks.rs) `vwap_open_30m_adj` 实盘撮合（含 2× 滑点费率压测） | 拆分 Alpha 信号、Barra 风险约束与换手惩罚各自对超额年化、信息比率（IR）、跟踪误差与资金容量的边际贡献。 |
| **S-Exp4：2024 微盘危机归因与审计** | 切片 **2024.01–2024.02 微盘股踩踏期** 的 Barra 42 因子收益拆解（`SIZE`/`SIZENL`/`LIQUIDTY`/`RESVOL`/特质 Alpha/成本）+ 全样本 DSR/PBO 审计 | 精准量化极端行情的风格归因及 `DynamicRiskGuard` 收紧微盘敞口前后对最大超额回撤与全周期收益的权衡。 |

---

## 五、Phase 2：商品期货中低频时序 CTA 研究（趋势 + 拥挤度/基本面过滤）

> **样本切分红线**：`2010` 预热、`2011–2018` Train、`2019–2021` Valid、`2022–2026.08` 严格 Lockbox OOS。

### 5.1 需补开发资产
1. **期货 CTA 策略库**：`python/factorlib/markets/futures/cta_strategies.py`（继承 `StrategyBase`，严格因果并支持单日 `solve-day`）
   - **多周期趋势核心（Trend Core）**：TSMOM（`20/60/120d`）、EMA 交叉与通道突破，配波动率倒数定仓 + 组合动态目标波动率（Vol Targeting）+ 板块风险预算；
   - **会员持仓泛化重构**：将 [member_crowd_consist_strategy.py](file:///home/cr9294/repos/FactorLibrary/configs/futures/member_crowd_consist_strategy.py) 从逐品种查表（`report_composite`）升级为按资产大类统一规则 + 连续分位数映射；
   - **基本面与微结构条件门控过滤**：
     - 期限结构展期过滤（`ry_main_sub` / `ry_ann`）：顺期限结构（深贴水做多/深升水做空）放行、逆期限结构降权；
     - 仓单库存过滤（`wh_chg5` / `wh_z60`）：低库存去库共振强化、高库存累库抑制追多；
     - 席位拥挤度反身性降仓（`mr_crowd1/3`）+ 分钟微结构波动过滤（`rv_up/rv_down`、`spread_night_day`）压缩趋势反转尾部回撤。
2. **期货研究实证套件**：`scripts/run_futures_cta_research_suite.py`，产出研究报告 `docs/research/futures_cta_research_report.md`。

### 5.2 4 组必跑 OOS 实证实验
| 实验编号 | 消融对照组 | 核心研究结论目标 |
| :--- | :--- | :--- |
| **F-Exp1：研报复现与过拟合证伪** | 对比 `report_composite`（逐品种查表）vs `uniform`（统一参数）vs 连续化资产大类泛化版在 Train / Valid / OOS 的表现 + **CSCV/PBO 与 DSR** | 用实证揭露券商研报“逐品种挑参”高 PBO 与样本外衰减，证明连续泛化改造后的稳健性提升。 |
| **F-Exp2：CTA 趋势 + 增量过滤消融** | ① 多周期趋势 CTA 基线 → ② + 展期/仓单基本面门控 → ③ + 会员持仓拥挤度/一致性低相关组合 → ④ + 动态目标波动率与 Ledoit-Wolf 收缩风险平价 | 给出各层增量对费后 Sharpe、Calmar、最大回撤、危机期表现及子策略低相关性矩阵的真实数据。 |
| **F-Exp3：实盘摩擦与“虚假夏普”审计** | 对比 **粗糙回测**（收盘成交/静态默认乘数/无单边市阻断/轻费率）vs **严格实盘撮合**（[futures.rs](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs) 2D 动态乘数与保证金、双执行时钟 30m VWAP、换月延迟旧仓结转、真实滑点+换月成本，含 2× 滑点压测）+ 换月缓冲优化 | 量化换月/单边市/滑点对账面 Sharpe 的侵蚀幅度，并展示平滑换月优化挽回的费后净收益。 |
| **F-Exp4：14 因子风险归因与保证金审计** | 调用 [risk_model.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/futures/risk_model.py) 分解 OOS **MARKET + 6 风格 + 7 板块 + 交易成本 + 特质 Alpha**，统计最大保证金利用率与杠杆分布 | 证明策略收益跨板块分散来源于风险溢价与择时 Alpha，而非单押单一品种行情。 |

---

## 六、可落地简历 STAR 模板（已完成双市场真实 OOS 实跑回填）

### 模板 A：A 股量化研究方向（指数增强 / 多因子 / AI Quant，详见 [stocks_zz1000_enhancement_report.md](file:///home/cr9294/repos/FactorLibrary/docs/research/stocks_zz1000_enhancement_report.md)）

**量化研究实习生｜A 股中低频多因子与 Barra 指数增强策略研究**
- **逻辑因子体系与正交挖掘**：基于全 A 2016–2026 日频量价、估值及笔均成交微结构数据（`num_trades`、`avg_trade_size`），构建筹码微结构、量价背离、波动偏度与估值交互 4 大逻辑因子族共 `40` 个基础因子；严格样本内去重筛选（`max|ρ| < 0.60`）结合多岛 STGP（评估 `320` 棵树）与 Rust Spanning 正交检验新增 `3` 个正交增量因子（如 `ts_cov(close_hfq, turnover_rate, 10)`，OOS Spanning `t = 8.94–10.69`，DSR `100%`），沉淀 `25` 个有效特征（22 手工入选池平均 OOS 特质 RankIC `+0.0391`、ICIR `0.646`，最高 `1.075`）。
- **特质收益标签与非线性合成消融**：针对总收益预测隐含风格暴露的问题，构造基于 Barra CNE5 的纯特质收益标签（`y_idio_5`），在 Purged Walk-Forward 框架下系统对比 Ridge、LightGBM 与 PyTorch GRU / ST-Attention（日内截面 IC + 换手差分联合 Loss）；仅切换至特质标签即令 LightGBM 的 2022–2026 Lockbox OOS 特质 RankIC 从 `+0.0501` 跃升至 `+0.0763`（`+52%`）、日换手降 `28%` 且 `SIZE` 隐性暴露归零，四模型集成（树模型与神经网络截面相关仅 `0.63–0.67`）将 OOS 总/特质 RankIC 进一步推升至 `+0.0648 / +0.0821`（ICIR `0.978`，日换手 `0.194`）。
- **Barra 凸优化指增与极端行情风控归因**：基于 Barra 42 因子低秩协方差与 MOSEK 凸优化器构建中证 1000（及中证 500 对照）指增组合，嵌入非对称换手惩罚与实盘微结构撮合（T+1、100 股整手、开盘 30m VWAP、涨跌停/停牌阻断）；对比玩具级 Top-10% 等权（年化换手 `79.9x`、成本吞噬 `-9.01%/yr` 致费后超额 `-2.86%`、超额最大回撤 `38.47%`），Barra QP 将换手压缩 `81%` 至 `15.4x`，2022–2026 样本外费后年化超额达 `+5.02%`、信息比率 `0.83`、跟踪误差 `6.03%`、超额最大回撤收敛至 `11.42%`（2× 佣金滑点压测仍录得 `+2.37%`），并通过 **2024.01–02 微盘流动性危机** 42 因子归因证实静态 Barra 约束已将 `SIZE` 风格拖累压缩 `84%`（`-4.12% → -0.66%`），同时客观证伪启发式 `DynamicRiskGuard` 在震荡修复期造成的过度防守损耗（`+4.22%`, IR `0.64`）。

### 模板 B：商品期货量化研究方向（中低频 CTA / 多策略，详见 [futures_cta_research_report.md](file:///home/cr9294/repos/FactorLibrary/docs/research/futures_cta_research_report.md)）

**量化研究实习生｜商品期货中低频时序 CTA 与另类持仓信号研究**
- **研报复现证伪与持仓信号泛化**：基于 2010–2026 全市场 97 品种交易所席位龙虎榜数据，因果构造 18 个投机席位拥挤度与多空阵营一致性特征；通过 Lockbox OOS 与 CSCV/PBO 审计揭示传统研报“逐品种查表配置”（`report_composite`）仅在 2019–2021 窗口表现突出而存在严重样本外衰减（CSCV 过拟合概率 PBO 达 `20.7%`、OOS 亏损概率 `88.0%`、IS→OOS 退化斜率 `-0.717`、DSR 仅 `6.5%`），据此抛弃高频强反转查表，将其重构为跨品种统一的慢速净持仓流向连续分位泛化信号（`M4`），在 Train/Valid/OOS 三段分别取得 `+0.72 / +1.25 / +0.51` Sharpe（OOS 最大回撤 `3.35%`），将 PBO 压降至 `14.6%`、`DSR` 提升至 `98.5%`（参数高原稳健比 `0.849`）并将年化换手降低 `39%`（`27.5x → 16.7x`）。
- **多周期趋势 CTA 与基本面/微结构过滤融合**：搭建覆盖 7 大板块的多周期无跳空链式趋势 CTA 基线（TSMOM/EMA/Donchian + 波动率倒数定仓），结合期限结构展期（Carry）与仓单库存变化在样本内将趋势 Sharpe 从 `+1.11 / +0.84` 推升至 `+1.35 / +1.08`，并叠加席位拥挤度反身性与分钟微结构过滤（与泛化持仓信号保持 `-0.119` 负相关）；按 Valid 最优 `55% / 45%` 比例融合并配板块风险预算与 Ledoit-Wolf 收缩目标波动率，将 `2022–2026.08` 震荡市样本外费后 Sharpe 由纯趋势基线 `-0.09` 提升至 `+0.281`（无换月缓冲 `+0.390`、Calmar `0.10`、年化 `+1.85%`、基准相关度仅 `+0.093`，参数网格高原稳健比 `0.833` 且 `100%` 网格正 Sharpe，低相关融合静态回撤由 `7.74%` 收敛至 `3.91%`）。
- **实盘撮合失真审计与 14 因子风险归因**：定位并修正传统 CTA 回测中静态乘数、夜盘/日盘时钟错位及换月 `is_roll=0` 跨合约虚假跳空漏洞（对照组审计显示粗糙回测与严格日盘 30m VWAP 撮合存在 `-0.637` 的 Sharpe 失真并低估保证金逾半）；引入因果换月缓冲降低 `23%` 换手（`121.2x → 93.0x`）与 `88 bps/yr` 成本拖累（并经 2×/3× 滑点费率压测确认 `93x` 换手框架下的容量边界）；结合自研因果 14 因子期货风险模型完成加性归因（闭合误差 `1.7e-18`），证实累计毛收益（`+20.52%`）主要来源于跨板块 `MOMENTUM (+113.01%)` 与 `POSITIONING (+37.97%)` 风险溢价（国债 `+3.17%` 与金融 `+0.55%` 对冲商品震荡），且保证金峰值 `40.9%` 严守 `< 50%` 风控红线。

---

## 七、高频量化研究面试拷打题库与证据映射

| 高频拷打主题 | 核心回答逻辑 | 仓库/实验证据锚点 |
| :--- | :--- | :--- |
| **1. 防前视与数据洁癖** | 严格区分特征收盘时钟与 $T+1$ 开盘 30m VWAP 执行时钟；Barra 与期货 14 因子协方差全滚动因果估计；因果摄动回归测试篡改 $T > T_0$ 全行情后历史特征/标签 bit 级 0 差异。 | [test_perturbation.py](file:///home/cr9294/repos/FactorLibrary/tests/python/test_perturbation.py)、[futures_closed_loop_plan.md](file:///home/cr9294/repos/FactorLibrary/docs/futures_closed_loop_plan.md) |
| **2. 多重检验与过拟合** | 严格 Lockbox 样本外隔离；用 `DSR`（偏度/Pearson 峰度修正 + 有效独立试验数 $N_{\text{eff}}$）、`CSCV/PBO` 及参数高原邻域稳健比量化筛选风险，主动展示对期货研报查表过拟合的证伪案例。 | `overfitting_audit.py`、`S-Exp1` / `S-Exp4`、`F-Exp1` |
| **3. A 股特质 Alpha 纯度与 2024.02** | 用 `y_idio_5` 训练对比 `y_5` 证明剥离风格贝塔；用 Barra 42 因子分解 2024.01–02 微盘踩踏期回撤来源，定量说明 `DynamicRiskGuard` 收紧敞口的收益/风控权衡。 | `S-Exp2`、`S-Exp4`、[optimizer.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/markets/stocks/optimizer.py) |
| **4. ML/DL 为何未过拟合** | Purged Walk-Forward（Purge=$h$）、截面 Rank Gauss 预处理、日内截面 IC + 换手差分 Loss、Spanning 正交增益及低相关模型集成增量。 | [pipeline.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/ml/pipeline.py)、[loss.py](file:///home/cr9294/repos/FactorLibrary/python/factorlib/dl/loss.py)、`S-Exp2` |
| **5. 期货 CTA 实盘落地陷阱** | 74 品种乘数缺口、4 品种历史乘数变更、单边市换月延迟结转、夜盘/日盘时钟错位、郑商所 583 万根 0 成交额分钟 bar 的 `close*vol/vol` VWAP 修正及实盘摩擦定量对比。 | `F-Exp3`、[futures.rs](file:///home/cr9294/repos/FactorLibrary/rust/factorlib_core/src/backtest/futures.rs) |
| **6. 资金容量与滑点敏感性** | 给出年化换手、平均持仓周期及 1×/2×/3× 滑点与费率压力测试下的超额/Sharpe 衰减曲线，明确策略容量边界。 | `S-Exp3`、`F-Exp3` |
