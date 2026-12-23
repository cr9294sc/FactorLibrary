# QuantENV × FactorLibrary 历史探针与测量审计记录

> 本文保留旧方案的实测证据和局限，章节中的“蓝图”指当时的研究设想。现行范围、工单和准入标准见 [v3.1 执行计划](../quantenv_factorlibrary_fusion_blueprint.md)。2017–2024 匿名结果受上游筛选偏差影响，仅作相对对照。
> 审计方式：读源码（`panel.py` / `registry.py` / `optimizer.py` / `ml/dataset.py` / `dl/dataset.py` / `gp/engine.py`）加 5 个实测探针。
> [探针脚本](../scripts/probes/) 可在 `455aa4c` 查阅。数据和产物分别位于本地 `data/derived/probes/` 与 `runs/probes/`，未纳入 Git。
> 机器：RTX 4070 SUPER 12GB、23GB RAM、10 核。

---

## 0. 结论摘要

蓝图的工程设想大，但它依赖的 5 个前提，以下列出实测结果和风险：

| # | 蓝图前提 | 实测结论 | 严重度 |
|---|---|---|---|
| P1 | 样本外 2022–24 是干净的，可用于验证 | 400 个因子很可能用含 2022–24 的数据筛选过；"样本外"不能当干净样本外 | 致命 |
| P2 | 信号有"快信号 α1d + 慢信号 α5d"两层期限结构，值得做双期 QP | 因子衰减很慢，α1d 与 α5d 日均秩相关 0.90，α5d 对 α1d 的残差增量 ICIR 只有 0.18–0.30 | 高 |
| P3 | 400 因子 + 复杂非线性模型（MLP/GBDT 三剑客/ST-Attention）带来显著增益 | Ridge 的 RankIC 反而最高；非线性只提升 Pearson IC（尾部），代价是预测更不稳定 | 高 |
| P4 | 750 万行 `label` 有效样本就是"在池样本"，竞赛 IC=0.088 可作为口径 | 标签 NaN 编码了未来可交易性；按它筛行会让 RankIC 虚高约 12%（0.0816 对 0.0726） | 高 |
| P5 | 现有 Rust 回测、基准、超额口径可信，可以直接做漏斗归因 | 回测内置 `benchmark_returns` 与组合错位 2 天；该探针默认路径的超额和 IR 失真（IR 0.45 对 1.29） | 高 |

另外有 3 类问题：蓝图对代码改造成本的低估、数学和口径漏洞、可以删掉的自研底座（见第 2–4 节）。

---

## 1. 实测证据

### 1.1 `anon400` 的选择偏差（探针 1，[probe1_selection_bias.py](../scripts/probes/probe1_selection_bias.py)）

逐日截面 RankIC，按 2017–21（A 段）、2022（B 段）、2023–24（C 段）分组：

| 指标 | 结果 |
|---|---|
| A 段 \|t\|>3 的因子占比 | **100%**（400/400），最小 \|t\|=3.1 |
| A 段与 C 段 IC 同号率 | 100% |
| 样本外保留率 `mean(sign_A·IC_C)/mean\|IC_A\|` | **1.13**（Pearson 为 1.15） |
| 跨因子 Spearman(IC_A, IC_C) | 0.87 |
| 平均 \|IC\|：A / B / C | 0.0279 / 0.0330 / 0.0315 |
| 分年度均值（按全样本方向对齐） | 2017：0.022，2018：0.024，2019：0.033，2020：0.029，2021：0.032，2022：0.033，2023：0.033，2024：0.030 |

解读：

- **没有赢家诅咒**。如果只用 2017–21 筛选，样本外应该衰减，保留率应小于 1；这里是 1.13。
- A 段全部因子 \|t\| 都大于 3，说明上游有明显的显著性筛选。
- 因子本身也可能就是稳定的，这个探针**无法区分**"后见之明筛选"与"真稳定"。所以结论是"不能排除污染"，不是"已证明污染"。
- 蓝图把 2017–21 当训练集、2022–24 当干净样本外，这个设计的前提不成立。
- 匿名特征截至 2024-12-31。2025 年起只能对显式白盒公式做历史留出检验。

### 1.2 因子很慢，没有"快慢双轨"（探针 5，[probe5_ic_lag.py](../scripts/probes/probe5_ic_lag.py)）

**(a) 400 单因子的 sign·RankIC 滞后曲线**（k=0 为次日标签，全样本，仅描述）

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IC | 0.0295 | 0.0256 | 0.0238 | 0.0217 | 0.0194 | 0.0184 | 0.0178 | 0.0171 | 0.0162 | 0.0155 | 0.0149 |
| 相对 k=0 | 1.00 | 0.87 | 0.80 | 0.74 | 0.66 | 0.62 | 0.60 | 0.58 | 0.55 | 0.52 | 0.51 |

- 快衰减因子（IC1/IC0 小于 0.5）只占 **2.8%**。
- 慢因子（IC4/IC0 大于 0.5）占 **84.5%**。
- 10 日后 IC 仍保留约一半，实际半衰期在 10 日左右。

**(b) Ridge-1d 的样本外滞后曲线**（2023–24）

| k | 0 | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|---|
| Ridge-1d | 0.0792 | 0.0703 | 0.0667 | 0.0614 | 0.0604 | 0.0587 | 0.0449 |
| Ridge-5d | 0.0812 | 0.0736 | 0.0698 | 0.0648 | 0.0637 | 0.0624 | 0.0490 |

**(c) α1d 与 α5d 的独立性**（测试期）

| 信号 → 目标 | RankIC | ICIR |
|---|---|---|
| p1 → 次日 | 0.0792 | 0.68 |
| p5 → 次日 | 0.0812 | 0.62 |
| p1 → 累计 5 日 | 0.1132 | 0.91 |
| p5 → 累计 5 日 | 0.1175 | 0.82 |
| p1 → 第 2–5 日增量 | 0.1002 | 0.83 |
| p5 → 第 2–5 日增量 | 0.1045 | 0.74 |
| p5 对 p1 逐日回归的残差 → 次日 | 0.0193 | 0.18 |
| p5 对 p1 残差 → 累计 5 日 | 0.0349 | 0.30 |
| p5 对 p1 残差 → 第 2–5 日增量 | 0.0316 | 0.28 |

- 日均截面秩相关 `corr(p1,p5)=0.900`。
- p1 本身对第 2–5 日增量的 IC 就是 0.100，说明 1d 信号已经"自带慢变量"。
- 5d 标签训练出来的信号相对 p1 的增量很弱（残差 ICIR 0.18–0.30）。
- 蓝图 Exp3 的核心设计是"快信号择时 + 慢信号锚定底仓的真双期 QP"。这个设计的信息前提（快慢信号有显著差异）没有数据支撑。
- 蓝图 Exp3 对照组使用的"启发式 `persistence=0.35`"，本身也被误读了（见 2.2）。

### 1.3 非线性模型的真实增益（探针 3，[probe3_models.py](../scripts/probes/probe3_models.py)）

条件：同特征（400 因子）、同切分（train 2017–21，purge 2 日，val 2022，test 2023–24）、同目标（逐日 rank-gauss 标签）。所有模型都只用 train 拟合，test 预测不含 val 重拟合。

| 模型 | test RankIC | test ICIR | test Pearson IC | 预测日间秩自相关 |
|---|---|---|---|---|
| **Ridge**（λ=3e6） | **0.0782** | 0.71 | 0.0717 | **0.840** |
| MLP（MSE，rank-gauss 目标） | 0.0708 | **0.84** | 0.0750 | 0.713 |
| MLP（逐日 Pearson，rank-gauss 目标） | 0.0754 | 0.73 | **0.0823** | 0.787 |
| MLP（逐日 Pearson，原始标签） | 0.0635 | 0.85 | 0.0781 | 0.793 |
| LightGBM（早停于第 101 轮） | 0.0730 | 0.73 | 0.0770 | 0.704 |

解读：

- **Ridge 的 RankIC 最高**，比任何非线性模型都高。
- 非线性模型的增益集中在 Pearson IC（受尾部影响），RankIC 不升反降。
- 用原始标签训练的 Pearson-IC MLP，Pearson IC 高于 Ridge（0.0781 对 0.0717），但 RankIC 低很多（0.0635 对 0.0782）。这与 QuantENV 报告里 MLP 的 Pearson IC 0.070 对 RankIC 0.040 的反差一致，说明它在拟合尾部而不是改善排序。
- 非线性模型预测日间秩自相关更低（0.70–0.79 对 0.84），意味着更高换手，而探针 4 已证明换手是主要成本。
- LightGBM 第 101 轮就早停，说明可用的非线性信号有限。
- 部分 MLP 的 ICIR（0.84–0.85）高于 Ridge（0.71），所以"非线性完全没价值"也不成立，结论是增益边际且不稳健。
- QuantENV 报告里的 Ridge_CS 测试 RankIC 为 0.062，低于这里的 0.078。我没有读它的训练代码，原因不确定，可能与正则强度和目标变换有关。能确定的是：Ridge 调好之后，基线并不弱。
- 局限：单随机种子、无 bagging、训练集子采样（MLP 60%，LightGBM 约 40%）、MLP 只训练 14 轮。这个对比只能说明"差距不大"，不能说明"非线性永远无用"。

### 1.4 `label` 的有效性掩码是前视信息（新发现）

做法：把 `anon400` 的 `label` 的 NaN 与特征覆盖率对比，再用 `barra` 的 `y_1` 查看被排除行的真实次日收益。

| 指标 | 数值 |
|---|---|
| 特征覆盖率不低于 50% 的格点 | 7,701,742 |
| 其中标签 NaN 的格点 | 214,761（2.8%） |
| 标签有效总行数 | 7,491,190（日均 3,855） |
| `label` 与 `y_1` 的相关系数（有效行） | 0.99989 |

被排除行的次日收益分布（`barra` `y_1`）：

| 分组 | 平均 `y_1` | `y_1`>+9% 占比 | `y_1`<−9% 占比 |
|---|---|---|---|
| 被排除行 | **+2.21%** | **21.8%** | 8.7% |
| 保留行 | −0.04% | 0.6% | 0.4% |

对信号 IC 的影响（Ridge 样本外信号 × `barra y_1`）：

| 口径 | RankIC |
|---|---|
| 仅标签有效行 | 0.0816 |
| 全部有信号的行 | **0.0726** |
| 仅被排除行 | 0.1111 |

- 被排除行的信号平均分位是 0.287，也就是信号倾向把它们排在后面。
- 结论：标签掩码剔除了"次日涨停或跌停、停牌"这类样本，这是 T+1 之后才知道的信息。
  - 按它筛选训练和评估的 750 万行，是以未来信息定义的样本。
  - 评估 IC 会被抬高约 12%（0.0816 对 0.0726），蓝图和 QuantENV 报告里的 0.088 都在这个口径上。
  - 蓝图写"`DaySlicedTensorStore` 仅存储每日在池有效样本 `(M_valid, F)`"，如果 `M_valid` 沿用标签有效性，就把这个泄漏固化进了存储层。
- 探针 4 的 Ridge 信号在预测时没有用这个掩码（只用特征覆盖率），所以回测本身没有泄漏。

---

## 2. 代码现实与蓝图脱节

### 2.1 `Panel`（[panel.py](../python/factorlib/core/panel.py)）

- `fields` 是 `dict[str, (T,N) float64]`，`__post_init__` 会遍历所有值校验形状，非 F 连续的还会拷贝（`panel.py:208-224`）。
- `to_rust_engine` 把整个 `self.fields` 传给 `factorlib_core.Engine`，`state_key` 还会遍历每个字段取值（`panel.py:518-556`）。
- 蓝图的 `LazyFieldMapping` 如果不是真 `dict`，PyO3 提取时会迭代全部值，等于一次性物化 400 列。要真正懒加载，必须改 Rust 绑定的签名，蓝图没算这笔改造。
- `DEFAULT_AUX_BACKTEST_FIELDS`（`panel.py:34-76`）写死了期货字段，`sym6` 只适用于股票。"期货零破坏"没有对应的测试面。
- 蓝图要做"Panel 与 FeatureLake 同时重写"，实际上只需要一个独立的 float32 memmap 加日索引，完全不碰 `Panel`（见第 4 节）。

### 2.2 `optimizer.py`（[optimizer.py](../python/factorlib/markets/stocks/optimizer.py)）

- 第二期 `w2` 的目标是 `discount·(forecast·w2 − turnover_penalty·‖w2−w‖₁)`（`:1049-1077`）。
- 它只在 `horizon_mode and risk_aversion==0 and forecast is not None` 时启用（`:811-813`）。双期模式与 Barra 风险项互斥，蓝图要的"双期 Barra QP"需要重写模型。
- `build_weights` 调 `solve_one_day` 时从不传 `forecast`（`:1586-1600`），生产路径上这个模式从未被启用。
- `persistence=0.35` 只用于 `alpha_ema`（`:1579`），驱动买入门槛（`buy_hurdle`，`:1038`），不是在"猜次期收益"。蓝图对它的诊断是错的。
- 另外，`backtest.yaml` 里的 `strategy.mode: horizon`、`persistence`、`discount` 是走 `custom_strategy` 路径的参数，与 `ConvexOptimizerConfig` 的同名字段不是一回事，蓝图把二者混为一谈。

### 2.3 `gp/engine.py`（[engine.py](../python/factorlib/gp/engine.py)）

- `_extract_horizon_from_label` 只认 `y_<数字>`（`:62-67`），`y_idio_1` 会被误判成 5 日，purge 窗口因此出错。
- 适应度函数只接受单个 `raw_fitness`（`:364-383`），要加"师生 RankCorr"项，需要改 `evaluate_individuals`。
- 便宜做法：把教师矩阵注册为 `label`，直接复用 IC 评估。
- 即便如此，教师因子很可能来自分钟线或另类数据，用日频 `rq` 字段很难复现；而且探针 1 说明教师本身可能带污染，蒸馏的保真度没有验证意义。

### 2.4 `registry.py`（[registry.py](../python/factorlib/core/registry.py)）

- `source` 与 `factor_type` 是 SQL `CHECK` 约束（`:331`、`:341`）。新增 `precomputed`/`distilled` 要重建表并升级 `SCHEMA_VERSION`。
- 预计算因子没有 `canon_expr`/`canon_hash`（均为 NOT NULL），只能塞伪表达式。更合适的是 sidecar 表。

### 2.5 `ml/dataset.py` 与 `dl/dataset.py`

- `ml/dataset.py:276-309`：`build_slice` 用 Python list-of-list 逐元素拼装，750 万行 × 500 维约 3.75×10⁹ 个 Python float，峰值内存远超 120GB。
- `dl/dataset.py`：`x_cube` 是 float64，`(1943, 5642, 500)` 约 44GB；`np.stack` 翻倍，再加 `raw_valid`、`x_cube[train_indices]` 拷贝和 `FoldScaler.transform` 的 float32 拷贝，峰值超过 150GB。
- `causal_rolling_ts_zscore` 是纯 Python 三重循环，规模约 5×10⁹ 次迭代。
- 这几处确实需要重写，但重写目标是"用 numpy 花式索引与 float32 流式读取"，不需要"合并 `ml/` 与 `dl/` 成新的 `predict/` 包"。
- 在已标准化的特征上再做 MAD + rank_gauss（`dl/dataset.py:109-126`）只会丢信息。

---

## 3. 数学与交易口径漏洞

### 3.1 三目标复合损失

蓝图损失：`(1 − mean(IC)/(std(IC)+ε)) + w_h·Huber + w_to·mean((ŷ_t − ŷ_{t−1})²)`。

- IC 对尺度和平移不变，Huber 会把尺度钉死，两者天然冲突。
- 换手差分项可以靠把 ŷ 缩小到 0 来最小化；逐日 z-score 后它等价于 `1 − 自相关`。
- 它还要求相邻日成对采样，和 Day-Batch 随机采样冲突。
- `1−mean/std` 在批内天数很少时分母不稳，梯度容易爆。
- 探针 5 显示信号本身偏慢，换手惩罚项本来就不是瓶颈。真正控制换手的是组合层（见 3.4）。

### 3.2 双期 Horizon QP 的区间与量纲

- α5d 对应 5 日累计收益，却被当成第二期的单日收益，放大约 5 倍。
- `y_5` 的区间 [t+1, t+5] 包含了 α1d 的 [t+1]，同一天被重复计入。需改用第 2–5 日增量标签，或者 α5d/5。
- `shape_scores` 输出的是无量纲的排序分数，而风险项是收益量纲，需要先用 IC×σ 做校准。
- 探针 5 又说明，即使修好这些，α5d 相对 α1d 的增量也很小。

### 3.3 容量口径

- 成交用开盘前 30 分钟的 VWAP，这 30 分钟的成交量通常只占全天的 10–15%。
- 蓝图用全日 ADV20 做冲击成本和容量压测，会把容量高估约 5–10 倍；应当使用 30 分钟成交量的参与率。
- `adv20_turnover` 是期货专用字段，股票侧没有对应字段。
- ADV 必须截止到 T 日，冲击系数需要标定，蓝图没有给出标定方法。

### 3.4 信号换手和现有 QP 的关系（探针 4）

回测区间 2023-01-03 至 2024-12-31，初始资金 1000 万，信号为 Ridge（只在 2017–22 上训练），经 `SignalBridge`（`T_close`）接入现有单期 `BarraPortfolioOptimizer`。

| 组合方式 / 费率 | 日均换手 | 年化毛收益 | 年化成本 | 年化净收益 |
|---|---|---|---|---|
| 分位等权 / flat 0.003 | 65% | 9.1% | 40.7% | **−38.5%** |
| 分位等权 / 非对称 | 68% | 12.9% | 21.1% | −8.5% |
| Barra QP / flat 0.003 | **1.56%** | 10.2% | 1.5% | **+8.5%** |
| Barra QP / 非对称 | 1.57% | 10.5% | 0.6% | **+9.4%** |

- 直投信号被成本吃光，但现有单期 QP 通过换手惩罚和 `max_daily_turnover`，已经把毛收益几乎无损地保留下来。
- 真正的 Horizon QP 增量空间很小，原因是信号本来就慢（1.2 节）、QP 本来就压换手。
- 注意：flat 0.003 对低换手的 QP 反而比非对称更苛刻，不是净值上界。
- 没有覆盖的部分：冲击成本、容量、AUM 扩展。1000 万的结论不能外推到 1 亿以上。

### 3.5 回测内置基准错位 2 天（新发现的缺陷）

- 组合收益与 `daily_equity.csv` 里的 `benchmark_returns` 相关系数只有 0.05；与日期对齐的 000905.SH 收盘价收益相关系数是 0.956。
- 把内置基准错位 2 行后相关系数是 0.957。

| 口径 | 年化超额 | 跟踪误差 | IR |
|---|---|---|---|
| 内置（错位，barra_qp_flat） | 13.8% | 30.6% | 0.45 |
| 日期对齐后重算（barra_qp_flat） | **8.5%** | **6.6%** | **1.29** |
| 日期对齐后重算（barra_qp_asymmetric） | 9.4% | 6.6% | 1.43 |

- 分年度（flat，对齐后）：2023 年超额 10.0%、IR 2.25；2024 年超额 7.1%、IR 0.86。
- 已确认的调用链：[ares_bridge.py:362](../python/factorlib/markets/stocks/ares_bridge.py#L362) 构造 `bench_fwd_close_1[:-2] = b[2:]/b[1:-1] − 1`，第 t 行放的是 t+2 日收益；[ares_bridge.py:665](../python/factorlib/markets/stocks/ares_bridge.py#L665) 又把它同时当作 `bench_ret`；[backtest.py:137-138](../python/factorlib/markets/stocks/backtest.py#L137) 直接取同一行使用。
- v3.1 复核确认 [Rust 撮合](../rust/factorlib_core/src/backtest/stocks.rs#L501) 直接使用当日 `bench[d]`。传入远期基准会使超额收益错位。
- 影响：蓝图的"六阶损耗漏斗"和"多产线超额"都依赖这个口径，需要先修再用。校验脚本是 [probe4_true_excess.py](../scripts/probes/probe4_true_excess.py)。

### 3.6 DSR / PBO 的试验数无法确定

- 蓝图要求对 "400+16 模型" 跑 DSR 与 CSCV/PBO，且考虑有效独立试验数 `N_eff`。
- 400 个因子在送到手之前已经被上游筛选过，筛选的试验数未知，DSR 的 `N_eff` 因此无法给出可信的下限。
- 在 `N_eff` 无法确定的情况下，DSR 通过率只能作为参考，不能当过拟合证据。

---

## 4. 算力账与过度设计

### 4.1 实测算力

- 数据规模：1943 天 × 5642 股 = 10.96M 格点；标签有效 7.49M 行（68.3%，日均 3,855）。
- 500 维 float32：`7.49M × 500 × 4B ≈ 15.0GB`；float64 则约 30GB。
- 全量稠密立方体：400 因子 float32 约 17.5GB，磁盘 memmap 读写，构建耗时 27 秒。

| 步骤 | 实测耗时与资源 |
|---|---|
| 构建 float32 立方体（400 因子） | 27 秒 |
| 400 因子 × 1943 天逐日 IC（GPU） | 32 秒 |
| Ridge 训练（410 万行 × 400，GPU 法方程） | 约 27 秒，含 λ 网格 |
| MLP 训练（单次，约 246 万行，14 轮） | 约 30 秒 |
| LightGBM（约 164 万行，早停第 101 轮） | 约 42 秒 |
| 探针 3 整体 | 4 分 52 秒，峰值内存约 17GB |

- 上表记录单次探针资源消耗。17 GB 峰值已超过当前本地运行限制，后续按 v3.1 的预算分块或转云端。

### 4.2 低 ROI 项

| 项 | 为什么 ROI 低 |
|---|---|
| 重写 `Panel` / `FeatureLake` | 一个 float32 memmap 加 `day_starts` 就够，150 行代码；动 `Panel` 会牵出 Rust 绑定改造 |
| `ST-Attention` 特征瓶颈 | 瓶颈层只省激活显存，宿主机内存不省；探针 3 显示非线性增益边际 |
| STGP 蒸馏 | 保真度无法验证、教师可能被污染、2025+ 无法验证 |
| 合并 `ml/` 与 `dl/` | 慢循环用 numpy 花式索引就能修，不需要整体重写 |
| XGBoost / CatBoost / Stacking | 探针 3 里 LightGBM 第 101 轮就早停，多一个 GBDT 家族的边际接近 0 |

---

## 5. v3.1 复核补充（455aa4c）

以下为合成数据和源码复核，不能当作投资绩效。

| 观察 | 对应证据 | 计划处理 |
|---|---|---|
| 缺基准时，绝对收益和 Sharpe 被作为超额指标返回 | [Rust 汇总](../rust/factorlib_core/src/backtest/stocks.rs#L579) | 1A 明确绝对模式和缺失处理 |
| 同一合成序列按 252 日年化得到 Rust −7.6271、Python −5.6343 | [Python 复利计算](../python/factorlib/core/evaluate.py#L420) 与 [Rust 统计](../rust/factorlib_core/src/backtest/stocks.rs#L541) | 1A 统一 IR 分子和统计区间 |
| 12 只股票固定排序，改空第 3 日最高分股票的未来收益，第 3、4 日 Top 换手从 0 变为 25% | [分组前过滤收益](../rust/factorlib_core/src/metrics/quantile.rs#L106) | 1A 先分组，后做事后收益统计 |
| 40 只股票的 CLARABEL 单期测试中，turnover_penalty 从 0.0015 调到 1，最大权重变化为 0。将买卖系数缩至四分之一，换手约从 40% 上升到 50% | [目标函数](../python/factorlib/markets/stocks/optimizer.py#L1035) | 1B 验证参数传递和实际解 |
| 上一期目标直接进入下一日求解，权重路径和线程字段在配置转换后缺失 | [优化器](../python/factorlib/markets/stocks/optimizer.py#L1602)、[配置转换](../python/factorlib/markets/stocks/optimizer.py#L1420) | 1B 与 3B 分别处理 |
## 6. 附录：探针清单与局限

### 6.1 脚本与复现

| 探针 | 脚本 | 产出 | 备注 |
|---|---|---|---|
| 公共工具 | [common.py](../scripts/probes/common.py) | `data/derived/probes/anon400_f32.npy` | float32 立方体 `(400, 1943, 5642)` |
| 探针 1 | [probe1_selection_bias.py](../scripts/probes/probe1_selection_bias.py) | `runs/probes/probe1_ic.npz` | GPU，约 32 秒 |
| Ridge 信号 | [ridge_signal.py](../scripts/probes/ridge_signal.py) | `data/derived/probes/ridge_signal.parquet` | 2017–22 训练，只输出 2023–24 |
| 探针 4 | `scripts/run_stocks_backtest.py` + [probe4_summary.py](../scripts/probes/probe4_summary.py)、[probe4_true_excess.py](../scripts/probes/probe4_true_excess.py) | `runs/probes/p4_*` | 四组回测约 10 分钟 |
| 探针 5 | [probe5_ic_lag.py](../scripts/probes/probe5_ic_lag.py) | 控制台输出 | 约 2 分 43 秒 |
| 探针 3 | [probe3_models.py](../scripts/probes/probe3_models.py) | `runs/probes/probe3_results.npy` | 约 4 分 52 秒 |

### 6.2 局限

- 所有探针只用 2023–24 做测试，覆盖一个完整的微盘危机（2024 年初）和一次急涨（2024 年 9 月），样本有限；且受 1.1 节污染影响。
- 探针 3：单种子，未做 bagging；训练集子采样；MLP 与 LightGBM 未调参，结论只表明"差距不大"。
- 探针 4：只覆盖 1000 万 AUM；冲击成本与容量没有建模；回测使用的是现有 `barra_qp` 配置，参数没有为这个信号调优。
- 探针 1 无法区分"后见之明筛选"与"因子真稳定"。
- 标签掩码对 IC 的影响（1.4 节）用 `barra` 的 `y_1` 与 Ridge 信号估计，没有验证对其他模型的影响幅度。
