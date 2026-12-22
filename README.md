# FactorLibrary

---

## 核心

| 维度 | 核心成果与实测指标 | 工程 / 研究价值 |
| :--- | :--- | :--- |
| **Rust 极速内核** | 对比 Python/SciPy 实现 **9.9× ~ 82.6×** 端到端加速（20 因子相关矩阵 `79.7 ms`、A 股 1,000d×2,000 股实盘撮合 `68.2 ms`） | PyO3 释放 GIL + Rayon 多核并行 + Fortran 列优先内存零拷贝 + 只读视图防缓存污染 |
| **Alpha 因子池与合成** | 40 候选 → 25 低相关特征（4 逻辑家族 + STGP 正交增量）；**4 模型集成 OOS 特质 RankIC `+0.0821`（ICIR `0.978`）** | 引入 Barra 纯特质收益标签 `y_idio_5`，使 LightGBM 特质 IC 跃升 **+52%** 且 `SIZE` 暴露归零 |
| **中证 1000 指数增强** | **2022–2026 Lockbox OOS** 费后年化超额 **`+5.02%`**、信息比率 **`0.83`**、跟踪误差 **`6.03%`**（2× 滑点费率压测仍录得 `+2.37%`） | Barra 42 因子低秩 QP + 非对称换手惩罚，将年化换手压降 **81%**（`79.9x → 15.4x`）、超额回撤从 `38.5%` 收敛至 `11.4%` |
| **极端行情风控归因** | **2024.01–02 微盘流动性危机**：静态 Barra 约束将 `SIZE` 风格拖累压缩 **84%**（`-4.12% → -0.66%`），加性归因闭合误差 `< 1e-17` | 精准拆解 10 风格 + 31 行业 + 国家 + 交易成本 + 纯特质 Alpha，避免盲目调参 |
| **防前视与过拟合审计** | 因果摄动回归测试（Perturbation Test 0 bit 偏差）+ 多重检验 **DSR / CSCV-PBO / 参数高原稳健性**统计模块 | 从 AST 静态检查、T+1 开盘 30m VWAP 撮合到 Purged Walk-Forward 全链路杜绝未来函数 |

---

## 一、系统架构

FactorLibrary 严格遵循 **「市场无关计算内核（Core）」** 与 **「市场适配层（MarketAdapter）」** 的解耦设计，围绕 **Data → Factors → Predictions → Positions → Orders → Monitor** 构建：

```mermaid
flowchart LR
    subgraph S1["1. Data 底座"]
        D1["Polars 流式 ETL<br/>日频宽表 + 执行时钟对齐"]
        D2["Fortran 列优先 Panel<br/>(T × N 连续内存)"]
        D1 --> D2
    end

    subgraph S2["2. Factors 生产"]
        F1["AST 静态防前视校验<br/>代数规范化 + 分片 LRU"]
        F2["多岛 STGP 演化<br/>Rust MGS2 Spanning 准入"]
        F3[("SQLite 因子注册库<br/>全生命周期追踪")]
        F1 --> F2 --> F3
    end

    subgraph S3["3. Predictions 合成"]
        P1["Barra 纯特质收益标签<br/>(y_idio_h 剥离风格/行业)"]
        P2["Purged Walk-Forward<br/>Ridge / LGBM / GRU / ST-Attn"]
        P1 --> P2
    end

    subgraph S4["4. Positions 优化"]
        O1["SignalShaper 塑形<br/>低波倾斜 / EMA 慢记忆"]
        O2["Barra 42 因子低秩 QP<br/>非对称换手惩罚 + 风格/行业硬约束"]
        O1 --> O2
    end

    subgraph S5["5. Orders 实盘撮合"]
        E1["Rust 实盘状态机<br/>T+1 锁仓 · 100 股整手"]
        E2["开盘 30m VWAP 撮合<br/>涨跌停/停牌阻断 · 非对称税费"]
        E1 --> E2
    end

    subgraph S6["6. Monitor & Audit"]
        M1["Barra 42 因子加性归因<br/>闭合误差 < 1e-17"]
        M2["过拟合统计审计<br/>DSR / CSCV-PBO / Web 工作台"]
    end

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S6 -.->|"风控与参数反馈调优"| S3
    S6 -.->|"约束与换手阈值迭代"| S4
```

### 核心架构设计决策

1. **跨语言边界与内存安全（Rust ↔ Python / PyO3）**
   - 矩阵面板在内存中采用 **Fortran-order（列优先）$(T, N)$ 连续布局**，使时序切片与逐标的计算保持最高 CPU L1/L2 缓存命中率。
   - 所有批量计算在进入 Rust 前显式调用 `py.allow_threads(...)` **释放 Python GIL**，由 Rayon 线程池打满多核；通过 FFI 借用给 Python 的共享只读数组强制锁定 `writeable = False`，杜绝 Python 端就地修改污染底座面板或全局 LRU 缓存。
2. **双源物理分库与严格因果时钟**
   - 特征研究面板与 Barra 风险/执行面板物理隔离，运行时通过只读视图按需挂载风格暴露与 42×42 协方差矩阵；所有信号在 $T$ 日收盘截断，经 `SignalBridge` 显式对齐至 $T+1$ 日 **开盘前 30 分钟成交量加权均价（`vwap_open_30m`）** 执行撮合，杜绝收盘价前视与隐性成交假设。
3. **多市场可插拔扩展（A 股 + 期货）**
   - 除主线 A 股指增外，平台通过 `MarketProfile` 协议原生支持商品与金融期货市场：Rust 内核内置期货实盘状态机（[`futures.rs`](rust/factorlib_core/src/backtest/futures.rs)），支持 2D 动态合约乘数/保证金率、主力换月延迟平仓与单边市涨跌停阻断，并配套 14 因子期货风险模型与双执行时钟。

---

## 二、Rust 计算内核与实测性能基准

下表与图表为本机（Intel Core Ultra 7 270K Plus, 10 线程, Python 3.12, Rust Release）在 **A 股生产级矩阵规模** 下的实测性能对比（基准均为展示分支可见的原生 Rust 模块 vs 等价 Python/NumPy/SciPy 实现）：

![Rust 原生内核 vs Python/SciPy 实测性能基准](docs/assets/rust_engine_benchmark.png)

| 核心计算模块（对应 Rust 源码） | 矩阵规模 | Python / SciPy | Rust 内核 | 加速比 | 关键工程优化 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **多因子截面 Rank 相关矩阵** ([`corr.rs`](rust/factorlib_core/src/metrics/corr.rs)) | 20 因子 × 500d × 2,000 股 | `6,583.6 ms` | **`79.7 ms`** | **82.6×** | Rayon 并行预排序 + 向量化上三角内积 |
| **MGS2 正交 Spanning 检验** ([`spanning.rs`](rust/factorlib_core/src/metrics/spanning.rs)) | 20 基准 × 500d × 2,000 股 | `1,719.0 ms` | **`40.5 ms`** | **42.4×** | 两次修正 Gram-Schmidt 数值稳定正交投影 |
| **全市场截面 RankIC + NW-t** ([`ic.rs`](rust/factorlib_core/src/metrics/ic.rs)) | 1,000d × 3,000 股 | `485.0 ms` | **`25.3 ms`** | **19.1×** | 零堆分配单日排序缓冲 + Newey-West 滞后校正 |
| **A 股 T+1 实盘撮合状态机** ([`stocks.rs`](rust/factorlib_core/src/backtest/stocks.rs)) | 1,000d × 2,000 股 | `976.7 ms` | **`68.2 ms`** | **14.3×** | 100 股整手离散化 + T+1 锁仓 + 涨跌停/停牌精确阻断 |
| **10 分位分层组合回测** ([`quantile.rs`](rust/factorlib_core/src/metrics/quantile.rs)) | 1,000d × 3,000 股 | `166.1 ms` | **`16.9 ms`** | **9.9×** | 截面一次排序多组累加，无 Pandas GroupBy 开销 |

---

## 三、精选 Alpha 因子资产与多模型特质合成（2022–2026 OOS）

研究严格遵循样本切分红线：**Train (`2016–2020`) → Valid (`2021`) → Lockbox OOS (`2022-01-04 ~ 2026-11-06`, 1,167 交易日)**，完整横跨 2022 熊市、2023 小微盘抱团、**2024.01–02 微盘流动性危机**、2024.09 急涨与 2025–2026 震荡行情。

![A 股多家族 Alpha 因子池与 ML/DL 特质收益合成消融](docs/assets/alpha_factors_and_ml_ablation.png)

### 3.1 精选代表性 Alpha 因子榜单（仅展示经济逻辑与 OOS 实证绩效）

从 4 大经济逻辑家族共 40 个候选因子出发，严格在样本内完成方向锁定与低相关筛选（$\max |\rho| < 0.60$，入选 22 个），再结合多岛 STGP 遗传规划（评估 320 棵树）与 Rust Spanning 正交检验新增 3 个增量因子（OOS Spanning $t = 8.94 \sim 10.69$），最终沉淀 **25 个高正交特征**。以下为按 **Barra 42 因子中性化后 OOS 纯特质 ICIR** 排序的 Top 10 代表性因子：

| 因子名称 | 经济逻辑家族 | 核心经济学含义 | OOS 总 RankIC | OOS 特质 RankIC | **OOS 特质 ICIR** | IC 胜率 | Top10% 日换手 | DSR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ms_avg_trade_size_z60` | 筹码与笔均微结构 | 笔均成交额相对中期均值的标准化突破，刻画大单资金异动 | `+0.0420` | `+0.0610` | **`+1.075`** | `85.4%` | `0.562` | `100%` |
| `ms_turnover_shock_rev_20` | 筹码与笔均微结构 | 短期放量换手脉冲反转，规避散户情绪过热后的筹码派发 | `+0.0397` | `+0.0677` | **`+0.944`** | `82.0%` | `0.159` | `100%` |
| `ms_avg_trade_size_mom_20` | 筹码与笔均微结构 | 笔均成交额短长期相对动量，捕捉机构吸筹与资金集中度变化 | `+0.0329` | `+0.0483` | **`+0.937`** | `82.7%` | `0.215` | `100%` |
| `vt_vol_ratio_5_60` | 波动率与尾部风险 | 短长期波动率剪刀差负向信号，识别尾部波动突发放大风险 | `+0.0259` | `+0.0466` | **`+0.867`** | `80.2%` | `0.423` | `100%` |
| `ms_avg_trade_size_ret_corr_20` | 筹码与笔均微结构 | 笔均成交额与日收益的同步相关性，度量资金拉升效率 | `+0.0254` | `+0.0383` | **`+0.783`** | `79.4%` | `0.239` | `100%` |
| `vt_high_low_vol_ratio_20` | 波动率与尾部风险 | Parkinson 高低振幅波动率稳定性负向因子，捕捉低波防御异象 | `+0.0340` | `+0.0469` | **`+0.779`** | `78.6%` | `0.136` | `100%` |
| `vt_max_ret_20` | 波动率与尾部风险 | Bali MAX 效应：惩罚近期单日极端涨幅对应的博彩需求溢价 | `+0.0306` | `+0.0490` | **`+0.743`** | `78.0%` | `0.123` | `100%` |
| `vp_amount_weighted_rev_15` | 量价背离与日内结构 | 成交额加权衰减反转，强化放量冲高后的均值回复特征 | `+0.0371` | `+0.0634` | **`+0.730`** | `77.6%` | `0.224` | `100%` |
| `val_sp_low_vol_20` | 估值-量价交互 | 高营收价值叠加低波动防御复合，兼具极低换手与稳健特质收益 | `+0.0261` | `+0.0385` | **`+0.714`** | `75.2%` | **`0.068`** | `100%` |
| `val_bp_change_60` | 估值-量价交互 | 中期账面市值比相对均值扩张度，捕获价格相对基本面超调 | `+0.0322` | `+0.0659` | **`+0.674`** | `74.5%` | `0.133` | `100%` |

### 3.2 双标签（`y_5` vs `y_idio_5`）与 ML/DL 合成核心发现

在 Purged Walk-Forward（剔除 $h=5$ 天标签重叠隔离带）框架下，系统对比线性模型（Ridge）、树模型（LightGBM）与 PyTorch 时序/时空神经网络（`GRU` / `ST-Attention`，采用截面 IC + 换手差分联合 Loss）：

- **纯特质收益标签带来结构性跃升**：仅将训练目标从总收益 `y_5` 切换为剥离 Barra 风格与行业后的纯特质收益 `y_idio_5`，即令 LightGBM 的 OOS 特质 RankIC 从 `+0.0501` 跃升至 **`+0.0763`（+52%）**、日换手下降 **28%**（`0.344 → 0.248`），同时 Top10% 组合的隐性 `SIZE` 风格暴露由 `-0.063` 压降至 **`-0.000`**。
- **跨模型族真正低相关集成**：树模型（Ridge / LightGBM）与神经网络（GRU / ST-Attention）的 OOS 截面预测秩相关系数仅 **`0.627 ~ 0.670`**；四模型等权集成将 OOS 总/特质 RankIC 进一步推升至 **`+0.0648 / +0.0821`**（特质 ICIR `0.978`，日换手仅 `0.194`）。

---

## 四、Barra 42 因子凸优化指增

所有回测均在 `2022-01-04 ~ 2026-11-06` Lockbox OOS 上，由 Rust 实盘状态机以 **$T+1$ 开盘 30 分钟 VWAP、100 股整手、T+1 锁仓、涨跌停/停牌阻断、A 股真实非对称税费（买佣金万 1 / 卖佣金万 1 + 印花税万 5 + 过户费 + 1 tick 滑点）** 严格撮合：

![A 股中证 1000 指增四档消融与 2024 微盘危机 Barra 42 因子归因](docs/assets/stocks_zz1000_ablation_and_attribution.png)

### 4.1 四档组合优化消融与压力测试（中证 1000 OOS）

| 策略档位 | 费后年化超额 | 信息比率 (IR) | 跟踪误差 | 超额最大回撤 | 年化单边换手 | 年化成本拖累 | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `T1_Top10_EW`（Top 10% 等权） | `-2.86%` | `-0.32` | `9.06%` | `38.47%` | `79.9x` | `9.01%` | 高频换手与无约束风格暴露吞噬全部 Alpha |
| `T2_IndNeut_Top10`（仅行业中性） | `-1.95%` | `-0.19` | `10.06%` | `40.22%` | `86.7x` | `10.33%` | 仅控行业不控换手与市值风格仍严重失真 |
| **`T3_Barra_QP`（Barra 42 因子 QP）** | **`+5.02%`** | **`0.83`** | **`6.03%`** | **`11.42%`** | **`15.4x`** | **`1.99%`** | **换手直降 81%，超额最大回撤收敛超七成** |
| `T4_Barra_QP_Guard`（+ 动态守卫） | `+4.22%` | `0.64` | `6.58%` | `16.37%` | `15.6x` | `2.01%` | 客观证伪启发式动态守卫在震荡修复期的过度防守损耗 |
| `T4_Stress_2x`（2× 佣金滑点压测） | `+2.37%` | `0.36` | `6.61%` | `17.41%` | `15.0x` | `3.97%` | 双倍摩擦压力下仍保持正向样本外超额收益 |

### 4.2 `2024.01–02` 微盘流动性危机归因（加性闭合误差 `< 1e-17`）

- **风险源精准定位**：在 2024 年 1–2 月微盘股踩踏期，`T1_Top10_EW` 虽产生 `+5.92%` 的纯特质 Alpha，却被 `-9.89%` 的风格敞口（其中 `SIZE -4.12%`、`RESVOL -2.01%`、`SIZENL -1.62%`）与 `-1.60%` 交易成本完全淹没，区间主动收益达 **`-5.47%`**。
- **Barra 凸优化的机构级价值**：`T3_Barra_QP` 通过静态风格边界与低秩协方差风险项，将 `SIZE` 风格拖累由 `-4.12%` 压缩至 **`-0.66%`（降幅 84%）**，交易成本由 `-1.60%` 降至 `-0.27%`，同时完整保留 `+3.15%` 纯特质 Alpha，最终危机期主动收益仅 `-0.58%`，显著优于未约束组合。
- **统计审计闭环**：全样本多重检验审计（[`overfitting_audit.py`](python/factorlib/core/overfitting_audit.py)）显示有效独立试验数 $N_{\text{eff}} = 1.60$，CSCV 过拟合概率 **PBO = `13.13%`**（$S=16$）。

---

## 五、工程质量门禁与交互工作台

| 工程能力 | 实现模块 | 核心机制 |
| :--- | :--- | :--- |
| **因果摄动防前视审计** | [`tests/python/test_perturbation.py`](tests/python/test_perturbation.py) | 随机截断基准日 $T_0$ 并篡改 $T > T_0$ 全量行情，断言 $T \le T_0$ 特征、复权与标签 **0 bit 偏差** |
| **多重检验防过拟合模块** | [`python/factorlib/core/overfitting_audit.py`](python/factorlib/core/overfitting_audit.py) | 实现 Bailey & López de Prado **PSR / DSR**（含特征值有效试验数 $N_{\text{eff}}$）、**CSCV-PBO** 与参数高原稳健比 |
| **一键六维质量门禁** | [`scripts/verify.sh`](scripts/verify.sh) | 集成 Rust `clippy -D warnings`、`cargo fmt`、Python `ruff` + `pytest`、`uv lock --check` 与暂存区大文件防泄漏审计 |
| **双市场 Web 投研工作台** | [`python/factorlib/workbench_server.py`](python/factorlib/workbench_server.py) & [`frontend/`](python/factorlib/frontend/) | FastAPI + 零构建原生 ES 模块前端，提供数据体检、因果沙箱探针、回测对比、GP/DL 训练监控与因子台账审核 |

---

<details>
<summary><b>📁 展开查看代码库目录结构（Showcase 展示分支）</b></summary>

```text
FactorLibrary/
├── rust/factorlib_core/                 # Rust 原生计算内核 (PyO3 + Rayon)
│   └── src/
│       ├── backtest/                    # A 股 (stocks.rs) 与期货 (futures.rs) 实盘语义状态机
│       ├── expr/                        # DSL 词法/语法解析、强类型静态防前视检查、代数规范化与分片 LRU 缓存
│       ├── metrics/                     # RankIC、分位数收益、相关性矩阵、MGS2 Spanning 正交残差检验
│       ├── labels.rs                    # 双市场统一 T+1 远期收益标签与顺延平仓内核
│       ├── panel.rs & nan.rs            # Fortran 列优先零拷贝面板容器与 NaN 安全数值原语
│       └── py.rs                        # PyO3 只读视图绑定与 GIL 释放入口
│                                        # (注：私有核心算子库 src/ops/ 未包含于本公开展示分支)
├── python/factorlib/                    # Python 量化研究闭环主包
│   ├── core/                            # 面板、DSL、评估体系、三关准入审计、过拟合统计审计 (DSR/CSCV-PBO)、SQLite 注册库、工作台服务
│   ├── gp/                              # 强类型遗传规划 (STGP) 多岛并行演化与正交准入漏斗
│   ├── ml/                              # Purged Walk-Forward 滚动训练 (Ridge / LightGBM / 截面预处理)
│   ├── dl/                              # PyTorch 1d 深度学习 Alpha 管线 (GRU / ST-Attention / TCN / Gated-MLP + IC/换手联合 Loss)
│   ├── markets/
│   │   ├── stocks/                      # A 股 Barra 42 因子风控、模块化凸优化器 (optimizer.py)、SignalBridge 与回测封装
│   │   └── futures/                     # 商品/金融期货适配器、14 因子因果风险模型、多周期 CTA 框架与流式 ETL
│   ├── frontend/                        # FastAPI 配套零构建原生 ES 模块 Web 投研工作台
│   └── workbench_server.py              # FastAPI + Uvicorn 服务端入口
├── configs/{stocks,futures}/            # 声明式 YAML 配置（风控约束、回测参数、GP/ML 超参、费率模型）
├── scripts/                             # 生产级 CLI（回测、GP、ML、DL、过拟合审计、Web 工作台、verify.sh 门禁）
├── tests/python/                        # 自动化测试套件（配置校验、因果摄动测试、Barra 归因、过拟合审计、工作台接口）
└── docs/assets/                         # 本 README 嵌入式高清实测图表资产
```

</details>

<details>
<summary><b>⚡ 展开查看典型 CLI 与工程工作流示例</b></summary>

```bash
python scripts/run_web.py --synthetic --port 8080

# 2. A 股多因子预测长表 → Barra 42 因子凸优化 → Rust T+1 实盘撮合回测
python scripts/run_stocks_backtest.py --pred runs/ml_ensemble/predictions.parquet --profile default

# 3. 独立运行 Purged Walk-Forward ML / PyTorch DL 训练
python scripts/run_ml.py --market stocks --config configs/stocks/ml_default.yaml --purge-window 5
python scripts/run_dl.py --market stocks --arch st_attention --target-label y_idio_5

# 4. 多重检验 DSR 与 CSCV/PBO 回测过拟合统计审计
python scripts/audit_overfitting.py --help
```

> 注：本 `showcase` 分支不包含原始行情数据与私有核心算子源码，完整编译运行需挂载内部 `rust/factorlib_core/src/ops/` 模块与本地数据面板。

</details>
