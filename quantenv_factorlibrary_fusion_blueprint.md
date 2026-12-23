# QuantENV × FactorLibrary v3.1 分阶段执行计划

**修订日 2026-12-23 · 基线 `refactor/headless-pragmatic` @ `455aa4c` · 状态为待逐阶段批准。**

Phase 0 已完成（`43aaefc` 移除前端与服务端，`455aa4c` 补充协作规则）。下文的新增命令、模块、测试、配置与研究结论均待实施。当前操作参阅 [README](README.md) 和 [A 股手册](docs/stocks_user_guide.md)。工程约束见 [AGENTS.md](AGENTS.md)，原始证据见 [探针审计](docs/quantenv_fusion_blueprint_audit.md)。

本文件是融合与重构的唯一执行计划。旧方案可从 `455aa4c` 查回。历史报告保留当时的数据、代码和统计口径，不作为本轮验收结果。每次批准只覆盖指定节点，代码交付与实证运行分别授权。

**快速导航**　[准入与暂定项](#admission) · [测量契约](#measurement) · [工单规则](#tasks) · [1A](#phase1a) · [1B](#phase1b) · [2](#phase2) · [3](#phase3) · [4](#phase4) · [5A](#phase5a) · [5B](#phase5b) · [门禁与回滚](#checks)


<a id="admission"></a>

## 1. 决策与准入

| 事项 | v3.1 执行约束 |
|---|---|
| 架构 | 保持 Data → Factors → Predictions → Positions → Orders → Returns & Adjustment。市场独立存储，运行期按交易日和证券键对齐。匿名数据单独管理，禁止把 400 列塞进 Panel 或 Rust Engine。 |
| R-Exp4 | 仅一级白盒字典匹配。去掉 STGP 教师拟合。保留现有通用 GP。高相关只支持“代理公式”结论。 |
| A 股配置 | 只保留 `portfolio.optimizer`、`default / quantile / flat_fee`。删除顶层 `strategy`、旧导出器与 A 股双期参数。期货 CTA、StrategyBase 和期货优化能力保持。 |
| CLI | Phase 4A 一次切换六域入口，删除旧 Python 脚本及探针，scripts 仅留 verify.sh。此前保持现有脚本能运行。 |
| 数据 | Phase 5A 实拷贝课程包。已确认计划内云端计算和内部入库授权，数据与权重不入 Git。 |
| 研究边界 | 2017–2024 匿名结果统一标注“上游已筛选择偏差说明，仅作相对对照”。2025–2026 已存在历史研究使用记录，本轮此前使用范围待核实，统一称“历史留出检验”。 |
| 真实数据 | 指数与早盘成交额必须有真实历史来源。缺失时暂停对应子实验，输出缺失清单。禁止代理指数、全日成交额比例或默认零值填补正式结果。 |

### 尚待裁决的三个实施细节

| 决策点 | 本版暂定处理 | 解除限制所需证据 |
|---|---|---|
| 权重频率 | 暂按逐日真实历史成分权重验收。2024 年两指数各有 13 个快照，仅可作数据检查。 | 补齐逐日权重，或明确批准按已公布且已生效的真实快照向后沿用，披露频率、陈旧天数和偏差。 |
| 成交额来源 | 已有 VwapBegin30 价格，尚未找到早盘成交额。暂停容量实验。 | 提供真实 30 分钟成交额或可汇总的分钟成交记录，核对交易时段、单位、复权与缺失。 |
| 惩罚量纲 | 建议先保留单期买卖系数，以 1 为缩放基线。1B 审核时确认。 | 如改为基点费率，需事前标定 alpha、方差和成本单位，另跑基线，禁止将两种参数横向混比。 |

### 节点与交付

保留五个宏观阶段，建议按下表拆成独立审核、独立门禁和独立提交的节点。用户批准后，节点内工单按编号串行执行。任一上游契约变化都要重跑受影响的验收。

| 节点 | 通过条件 | 建议中文提交标题 |
|---|---|---|
| 1A | 时钟、绩效、标签成熟、事前选股通过对账 | `fix(metrics): 统一收益时钟与标签隔离并修复分组泄漏` |
| 1B | 外部垫片清除，单一配置的每个字段可验证 | `refactor(stocks): 收敛优化配置并移除历史策略垫片` |
| 2 | 保持公开接口，验证错误、只读视图、存根及安装包 | `refactor(rust): 拆分绑定并补齐类型化错误与存根` |
| 3A | 核心层无市场依赖，旧库可用，运行追踪可用 | `refactor(core): 拆分市场配置与注册库并显式注入依赖` |
| 3B | 单期求解以真实持仓递推，撮合账本逐日对账 | `fix(stocks): 打通单期优化与真实成交持仓反馈` |
| 3C | 跨块数值、预测覆盖与内存验收通过 | `refactor(ml): 统一流式预处理与训练切片` |
| 4A | 脚本功能迁移和六域入口通过合成端到端测试 | `feat(cli): 统一六域命令并移除旧脚本` |
| 4B | 七道门禁生效，静态问题清零 | `chore(quality): 启用全仓类型检查与严格质量门禁` |
| 5A | 数据检查及四模块轻量验收通过，未启动全量研究 | `feat(stocks): 建立匿名因子数据与实证研究模块` |
| 5B | 逐项报告完成、暂停和不可估计状态，完成口径复核 | `docs(research): 归档匿名因子实证与研究限制` |

<a id="measurement"></a>

## 2. 全阶段不可变的测量契约

### 2.1 时钟和统计窗口

令 T 为信号交易日，P 为后复权早盘 30 分钟 VWAP，B 为明确指定的指数收盘价。T 收盘信号只依赖截至当日 15:00 已发布数据。风险暴露、协方差、指数成分及财务数据须记录可用时点，发布时间不明时不得假定当日可用。

| 对象 | 定义及约束 |
|---|---|
| 特征 | rq 保留自身 open_adj 数据语义。白盒纯 rq 求值关闭自动 RiskView 挂载，禁止无意引入 Barra 特征。 |
| 预测标签 | `y_h[T] = P[T+1+h]/P[T+1] - 1`，`y_idio_h[T] = ∏(1+spec_ret[T+k])-1`，k 从 2 到 h+1。明确记录标签来源、时钟、成熟日。 |
| 前瞻评价 | `bench_ret` 保留前瞻语义。rq 开盘时钟用远期开盘收益，Barra 现有 `bench_fwd_close_1[T] = B[T+2]/B[T+1]-1` 是收盘代理，须标明与 VWAP 的差异。挂载标签后核对时钟和指数，禁止混算。 |
| 成交 | `SignalBridge.project(..., input_signal_alignment="T_close")` 保留 T，Rust 于 T+1 执行。T_exec 仅在桥接处回移一次。正式 A 股执行缺少早盘价立即报错，禁用回退开盘或全天 VWAP。 |
| 每日绩效 | `bench_c2c[d] = B[d]/B[d-1]-1`，与 Rust 当日持仓盯市收益相减。无前收时首行缺失。基准列仅存 aux_fields，不进 DSL。 |
| 训练冻结 | Purge 至少 h 日，另断言训练标签最晚实现时刻早于验证冻结时刻，验证标签最晚实现时刻早于测试冻结时刻。若首日前冻结，须剔除实现于首日的样本。以交易日历判断，必要时再多隔离一天。 |

显式基准优先，校验日期、长度、指数代码、有限值及顺序。未提供时只取 `bench_c2c`。缺列、全空或窗口内断档，正式超额研究抛出 DataAlignmentError。显式绝对收益模式允许无基准，所有超额统计及曲线标记不可用，禁止以组合 Sharpe 顶替 IR。统计窗口从首个实际持仓或成交日开始，排除预热和无前收首日。跨组合比较另取相同有效窗口并公布起止日与样本数。

令 e 为费后组合日收益减同日基准，D=252，n 为有效日数。Python、Rust、年度表、汇总报告使用同一日序列。

| 正式字段 | 公式 |
|---|---|
| annualized_active_return | 252 × mean(e) |
| annualized_relative_return | (组合累计净值 / 基准累计净值)^(252/n) − 1 |
| tracking_error | √252 × std(e, ddof=1) |
| information_ratio | annualized_active_return / tracking_error |
| active_max_drawdown | 相对净值相对历史最高点的最大跌幅，初值为 1 |
| additive_max_drawdown | 累计加法超额的最大峰谷差，独立命名 |

不足两日或跟踪误差为零时 IR 不可估计。旧 FactorLab 几何复利超额单独命名，保留复现用途。审计中的旧 IR 只作错位诊断，不能作为新公式的精确期望值。

### 2.2 掩码和缺失值

| 层 | 可见信息 | 必须保持的性质 |
|---|---|---|
| universe_mask | T 日基础池、交易状态和已知上市信息 | 不读未来标签或 T+1 可交易状态 |
| signal_mask | universe_mask 与特征覆盖、预热条件 | 决定归一化、预测、分组、组合与换手。匿名池基线要求至少 50% 特征有效。 |
| loss_mask | 已冻结的训练池内已成熟、有限的目标 | 仅进入监督损失与训练目标变换，不能影响特征缩放和推理对象 |
| metric_mask | 事前选定组员中已实现且可观测的收益 | 仅作事后配对统计，单列缺失比例与组内覆盖，不用未来有效股票补位 |

同一因子先定成员、再算组内可观测收益。无观测则标记缺失。未成交持仓及费用按实际账本核算。课程包 `label_valid_mask` 只供 R-Exp1 的隔离诊断。改变未来收益值、NaN 位置、停牌或涨跌停后，截止时点的选股、换手、输入、预测、目标订单和已成熟标签必须不变。跨越截止日的前瞻标签与事后指标允许响应扰动。

<a id="tasks"></a>

## 3. 工单派发与验收规则

路径简写为 `P=python/factorlib`、`S=P/markets/stocks`、`F=P/markets/futures`、`R=rust/factorlib_core/src`、`T=tests/python`。花括号表示逐个展开，标为新增的路径允许创建。下文每份工单给出写入边界，必要的接口文件只读。需枚举调用方时先做定向符号搜索，附**逐文件清单**经该节点审核后派发，禁止把整个目录授权给编码任务。每个涉及架构、入口或配置的节点另含白皮书及相关手册的同步修改。

- 每单列目标、文件、禁止项、接口与失败语义、轻量验收命令。按 AGENTS.md 使用 Codex CLI，首步 Context7 先解析库再查单一主题，读取 pragmatic 主文件及活跃 Python 或 Go/Rust 栈。记录所核版本、签名与采用的边界规则。
- 每单只跑合成小网格、定向测试或冒烟。提交前主控审查工作区、未跟踪文件、差异与暂存区，按文件暂存后执行 `bash scripts/verify.sh --all`。失败不提交。4B 之前另跑各节点尚未接入脚本的专项检查。
- 交付展示文件清单、`git diff --cached --stat`、测试数量与跳过原因、文档依据、资源峰值、回滚点和提交 SHA。等待下一节点批准。禁止擅自运行 5B 或推送远端。

```bash
codex exec -m gpt-6.3-astra -C /home/cr9294/repos/FactorLibrary \
  --sandbox workspace-write --ephemeral -o /tmp/codex_last_msg.md "<已批准的单份工单>"
```

<a id="phase1a"></a>

## 4. Phase 1A · 修复测量和信息隔离

**WO-1A.1　领域异常与原子写入**

- 白名单 `P/core/{errors,io,__init__,config}.py`、`T/{test_core_io_and_errors,test_config}.py`。
- 新建 FactorLibError、ConfigError、DataAlignmentError、LookaheadViolationError、SolverError、RegistryError。ConfigError 同时继承 ValueError，原 config 路径导出同一对象。
- 新建 `write_{text,json,csv,parquet}_atomic`。同目录临时文件，刷新、同步、关闭后替换，失败清理，父目录自动创建。多文件产物先写版本目录，清单最后发布。追加式 JSONL 与 SQLite 事务各自处理。
- 验收 `pytest -q tests/python/{test_core_io_and_errors,test_config}.py`，覆盖并发、写入失败、替换失败、旧文件完整性和异常类型兼容。

**WO-1A.2　基准和正式绩效**

- 白名单 `S/{panel_loader,ares_bridge,backtest,profile,bridge}.py`、`P/core/{evaluate,backtest,report}.py`、`R/{backtest/stocks,py}.rs`、`scripts/run_stocks_research_suite.py`、`T/{test_stock_backtest,test_evaluate_excess,test_stocks_panel_and_eval,test_metrics}.py`。
- 实施第 2 节。StockPanelData 添加可选 bench_c2c，覆盖内存、落盘、重读和切片。纠正研究脚本缺失收益补零及统计窗口。保留旧字段时给出版本与映射，禁止指标同名异义。
- 验收使用人工可算的非周期指数序列，逐日断言 `ret[d]-bench[d]`、显式覆盖、缺失、预热、跨年、零波动和日期错位。相关系数仅作辅助。重建扩展后运行上述四个测试文件。

**WO-1A.3　20 日标签、Purge 与既有面板升级**

- 白名单 `configs/stocks/data.yaml`、`P/core/{config,evaluate,labels}.py`（新增共享 labels）、`S/{panel_loader,ares_bridge,bridge,profile}.py`、`P/gp/engine.py`、`P/ml/{dataset,pipeline,splits}.py`、`P/dl/{dataset,trainer}.py`、`scripts/{build_panel,build_stocks_lb_barra}.py`、`T/{test_config,test_gp,test_ml,test_dl_pipeline,test_stocks_barra,test_stocks_panel_and_eval,test_perturbation}.py`。
- 以完整匹配 `y_(?:idio_)?([1-9][0-9]*)` 解析期限，旧别名显式登记。缺请求标签立即失败，短折隔离不足时跳过并记因，全部无效时失败。禁止静默改用 y_5。保留期货原期限。
- 股票两源配置与默认值统一为 1、2、5、10、20。rq 原生总收益、Barra 总收益与特质收益分开生成。RiskView 投影后验证标签逐列时钟，防止部分覆盖造成混合标签。支持大截面显式请求全部期限。
- 载入前核对 meta、配置指纹、字段和实际标签列。旧资产保持只读，新目录重建后校验再切换。小样本验证旧缓存拒用、末尾 h+1 行不可实现、节假日和跨年边界。真实资产重建在 5B 准入时执行。

**WO-1A.4　事前掩码贯穿分组、训练与推理**

- 白名单 `P/core/{preprocess,evaluate,ops_ref}.py`、`P/ml/{dataset,pipeline}.py`、`P/dl/{dataset,trainer}.py`、`R/metrics/quantile.rs`、`rust/factorlib_core/tests/proptest_ops.rs`、`T/{test_preprocess,test_metrics,test_rust_core,test_evaluate_excess,test_ml,test_dl_pipeline,test_perturbation}.py`。
- 新建 build_ex_ante_mask。按第 2 节拆分预测与可监督样本，训练折缩放不读目标缺失。修复 Python 小截面、Rust 大截面两条分组路径及 Top 换手。
- 固定 12 只股票 5 天排名，仅改第 3 日最高分股票未来收益为 NaN，Top 换手保持零。覆盖并列、整组无收益、退市、全空、无穷值及跨语言误差小于 1e-9。运行上述测试与 Rust 性质测试。

<a id="phase1b"></a>

## 5. Phase 1B · 清理垫片和配置

**WO-1B.1　删除旧作业适配**

- 删除 `S/{custom_strategy,strategy_export}.py`、`F/strategy_export.py`、`scripts/export_factorsim_strategy.py`、`T/test_strategy_export.py`。修改 `scripts/run_stocks_backtest.py`、`P/core/config.py`、`T/{test_futures_closed_loop,test_config}.py`。
- 移除股票 custom_strategy 模式、脚本参数、解析逻辑和导出测试。保留期货自定义策略和独立合成 CLI 测试。验证无悬空导入，运行股票、期货回测入口 --help 及 `pytest -q tests/python/{test_futures_closed_loop,test_futures_cta_strategies,test_member_crowd_consist,test_config}.py`。

**WO-1B.2　唯一股票回测配置**

- 白名单 `configs/stocks/backtest.yaml`、`P/core/{config,optimizer_base}.py`、`S/{profile,optimizer}.py`、`scripts/run_stocks_{backtest,research_suite}.py`、`T/{test_config,test_stocks_optimizer,test_stocks_barra_optimizer_integration}.py`。
- 下例为目标结构，数值基线待 1B 确认。正式指数模式要求传入匹配的真实权重，示例空路径用于显示必填位置，缺失必须拒绝运行。日期、资本和 SignalBridge 配置保留。

```yaml
portfolio:
  mode: barra_qp
  optimizer:
    barra_config: ./configs/stocks/barra.yaml
    benchmark_weight_mode: constituent
    benchmark_weights_path: null
    shaper: {memory: 0.75, vol_weight: 0.12, ind_neutral_weight: 0.42, power: 1.8}
    guard:
      adaptive_stress_guard: true
      stress_lookback: 10
      stress_z_window: 252
      stress_cumret_threshold: -0.03
      stress_z_threshold: 1.5
      vol_multiplier: 1.8
      power_scale: 0.85
      size_tilt: 0.15
    objective:
      alpha_scale: 1.0
      risk_aversion: 2.5
      include_specific_risk: true
      trade_penalty_scale: 1.0
      asymmetric_trade_penalty: {buy: 1.0, sell: 0.45}
      persistence: 0.35
      buy_hurdle: true
      hurdle_penalty: 0.45
    constraints:
      cash_buffer_max: 0.02
      max_single_weight: 0.03
      max_active_weight: 0.015
      max_daily_turnover: 0.15
      style_deviation_default: 0.25
      style_deviation_overrides: {SIZE: 0.15, BETA: 0.20}
      industry_deviation: 0.02
      respect_t_close_suspend: true
    solver:
      priority: [MOSEK, CLARABEL]
      mosek_license_file: ./configs/stocks/mosek.lic
      mosek_num_threads: 1
      allow_slack_fallback: true
      slack_penalty: 1000.0
execution:
  reserve_cash: 1.0
profiles:
  default: {portfolio_mode: barra_qp, fee_mode: asymmetric}
  quantile: {portfolio_mode: quantile, fee_mode: asymmetric}
  flat_fee: {portfolio_mode: barra_qp, fee_mode: flat, fee_rate: 0.003}
```

- 优先级为显式 CLI、选定 profile、基础 YAML。拒绝重复键、未知键、旧 strategy、factorsim_match、股票 horizon_mode 和 discount。flat_fee 只改变费率，禁止隐式切换资金、日期、信号来源或对齐方式。求解器路径、线程数、权重路径必须传到消费端。
- `reserve_cash` 沿用历史含义“目标投资比例”，允许范围 (0,1]。现金下界为 1 减投资比例，若大于 cash_buffer_max，拒绝配置，禁止截短。memory 控制塑形记忆，persistence 控制防追高参考序列。
- 同步单期求解目标与诊断复算。按建议方案，买卖惩罚为 `scale × (buy_coef × 总买入 + sell_coef × 总卖出)`，独立保留防追高项。使用约束未饱和的合成截面验证基线复现、调参影响、配置透传和失效键报错。用真实 CLARABEL 跑定向测试，禁止以 NumPy 降级结果验收。旧双期内部实现留待 3B 删除。

<a id="phase2"></a>

## 6. Phase 2 · Rust 与 Python 绑定

**WO-2.1　拆分绑定与类型化错误**

- 白名单 `R/{lib,error,py,expr/parser,ops/elem}.rs`、新增 `R/py/{mod,error,array,engine,metrics,backtest}.rs`，迁完删除 py.rs。先按编译诊断列出仍需类型传播的调用方。基线已有 thiserror 1.0，原五个目标文件中 7 处生产 unwrap、12 处测试 unwrap，按实时代码重计。
- 核验 PyO3 0.22、rust-numpy 0.22。错误类型覆盖形状、字段、解析、类型、回测与数值错误。逐接口固定 ValueError、KeyError、RuntimeError 及批处理逐项失败语义。非测试路径启用 clippy::unwrap_used，优先传播错误，数学不变量须写明理由。
- Arc 持有者与借用数组的生命周期证明留在 array.rs。安全初始化内存，导出后立刻锁只读，密集求值释放 GIL。保留 1A 的新指标语义。执行 cargo test、clippy、fmt 和 `uv run maturin develop --release`，使用当前扩展跑 `pytest -q tests/python/{test_rust_core,test_metrics,test_backtest,test_stock_backtest}.py`。

**WO-2.2　类型存根与安装验收**

- 新增 `python/factorlib_core/{__init__.pyi,py.typed}`、`P/py.typed`、`T/test_core_stub_sync.py`，补充 `T/test_rust_core.py`。若安装包缺文件，明确列入 pyproject.toml 和必要的 uv.lock 更新。
- 对照运行期 __all__ 的 17 个符号和 Engine 的 23 个公开属性与方法（构造器另测）。验证属性类别、参数顺序、默认值、关键字、NDArray 类型与 TypedDict 键。构建 wheel 并在源码目录外验证安装产物。
- 覆盖 eval、eval_batch、eval_batch_safe 的结果写入失败、清缓存、Engine 销毁后的读取，与无缓存参考对账。运行 `pytest -q tests/python/{test_core_stub_sync,test_rust_core}.py`。后续新增逐日撮合接口须同步更新存根及同步测试。

<a id="phase3"></a>

## 7. Phase 3 · 分层、实际持仓与流式计算

### 3A 核心与市场边界

**WO-3A.1　配置归属和依赖注入**

- 白名单 `P/core/{config,panel,protocols,_hooks,admission_audit,evaluate,styles,backtest,probe,portfolio}.py`、`P/markets/{registry,profile,__init__}.py`、`S/{config,profile}.py`、`F/{config,profile}.py`、`T/{test_import_boundaries,test_config,test_panel}.py`。补充精确引用被迁符号的包、脚本、测试和初始化文件，派发前锁定。
- core 保留异常、通用解析、GP/ML/WalkForward 配置和最小协议。股期专属数据、费用、执行、风控和回测配置下沉，无跨层重导出。市场层冻结注册表，入口显式注入 profile。删除 _hooks 前迁完所有消费者。辅助字段由市场声明或面板元数据提供，缺少分类依据时防止未来字段进入 DSL。
- 验收新旧导入边界、相对导入、两市场启动、期货双合约换月和股票标签隔离。运行 `pytest -q tests/python/{test_import_boundaries,test_config,test_panel,test_perturbation}.py`。

**WO-3A.2　注册库拆分**

- 删除 `P/core/registry.py`，新增 `P/core/registry/{__init__,schema,models,factors,recipes,runs}.py`。允许修改 `P/core/runs.py`、`T/{test_registry,test_phase1_control_plane}.py`。
- 保持 schema v2、WAL、外键、事务、FactorRegistry、六类 Record 和已有查询行为。保留 RunTracker 使用的心跳、进度、日志、运行目录与状态。数据库结构变更另开迁移单，禁止直接操作研究数据库。
- 临时旧库夹具验证因子版本、配方、运行心跳、失败回滚、重复初始化与完成状态。运行上述两个测试文件。

### 3B 组合和撮合

**WO-3B.1　单期 Barra 优化器**

- 删除 `S/optimizer.py`，新增 `S/optimizer/{__init__,config,shaper,guard,solver,drift,portfolio}.py`，修改 `S/profile.py`、`scripts/run_stocks_research_suite.py`、`T/{test_stocks_optimizer,test_stocks_barra_optimizer_integration}.py`。
- 保持公开导入路径。删除仅股票双期使用的 forecast、w2、discount 和 horizon_mode，保留防追高 EMA。显式记录风险库完整性、实际求解器、松弛量和降级原因。正式指数增强禁止回退代理或等权，正式风险实验禁止无协方差继续。
- 验证 1B 的配置透传、信号塑形、风控触发、不可行约束、初始建仓、现金、风险项及惩罚敏感性。独立实验之间重置 EMA 与风控状态。运行上述两个测试文件。

**WO-3B.2　逐日成交状态与归因**

- 白名单 `R/{backtest/stocks,py/backtest,py/mod}.rs`、`python/factorlib_core/{__init__.py,__init__.pyi}`、`S/{backtest,profile,barra,optimizer/portfolio,optimizer/drift}.py`、`scripts/run_stocks_{backtest,research_suite}.py`、`T/{test_core_stub_sync,test_stock_backtest,test_stocks_barra_optimizer_integration,test_perturbation,oracles/stock_ledger_ref}.py`。
- 单批次与逐日运行共享同一 Rust 撮合状态机。d 日早盘执行 d−1 目标，按卖出、买入、费用、阻断与整手更新现金和股数。d 日收盘盯市，以实际股数 × 估值价 / 实际权益反馈下一次求解。保存未成订单及原因，禁止目标权重冒充持仓或将真实持仓强制归一到投资比例。
- 真实股数与费用按原始价格及公司行动核对，复权收益时钟与名义股数保持一致。验证拆分除权、停牌、涨跌停、现金不足、零股、滑点、锁仓与清仓。逐日核对现金、持仓、权益、净损益和成本。主动归因使用期初真实暴露，显式列示交易时点差及残差，核对贡献合计。运行上述测试和 Rust 股票账本测试。

### 3C 共享预处理

**WO-3C.1　数值与分块边界**

- 白名单 `P/core/{preprocess,ops_ref}.py`、`T/{test_preprocess,test_perturbation}.py`。补齐 float32 截面 MAD、Z-Score、平均秩 Rank-Gauss、因果滚动 Z-Score。按特征来源验证 pre_standardized，只跳过已经完成的变换。不得原地改写源面板。
- 对照小型 float64 参考验证整段和跨块计算，覆盖常量、全空、单点、并列、Inf、预热和大窗口。声明 float32 的绝对与相对容差，独立保留 Rust/NumPy 算子 1e-9 对账标准。验证同一路径未来扰动的历史输出严格一致。

**WO-3C.2　训练器与推理管线**

- 白名单 `P/ml/{dataset,pipeline,splits}.py`、`P/dl/{dataset,trainer}.py`、`T/{test_ml,test_dl_pipeline,test_preprocess}.py`。
- ML 按块预分配，不构造全量 Python 列表。DL 按日读窗、按折流式拟合和变换，不整折复制。仅用训练期估计参数。控制训练、验证和测试的同时驻留体积。禁止以随机逐行切分代替时序折。
- 验收固定种子复现、特征尺度、缺标签预测覆盖、折间隔离、分块结果和峰值记录，运行上述三个测试文件。不能流式处理的旧模型超限前明确中止或按云端规则执行。

<a id="phase4"></a>

## 8. Phase 4 · CLI 和门禁

### 4A 迁移后删除旧入口

**WO-4A.1　业务迁入包内**

- 新增 `P/research/{__init__,pipeline,stocks_suite,futures_suite}.py`、`S/{download_rq,alpha_pool}.py`、`F/audit.py`。跨市场调度由 research 负责，期货审计留在市场层。其余命令复用现有业务模块，禁止把市场适配器导入 core。
- 迁移路径基于显式根目录和配置解析，移除 sys.path 注入。库日志走 stderr，CLI 数据走 stdout。保留合成运行、配方、退出码、费用和审计产物。先与旧入口对照，再删除。

**WO-4A.2　命令迁移矩阵与切换**

新增 `P/cli/{__init__,main,data,factor,train,backtest,audit,research}.py`，修改 `pyproject.toml`、必要时 `uv.lock`、`scripts/verify.sh`、`docs/quantenv_fusion_blueprint_audit.md`、三份 README、API 手册及股票手册。新增 `T/test_cli.py`，迁移 `T/test_{dl_pipeline,phase1_control_plane,download_rq_stocks,futures_closed_loop,e2e_pipeline,stocks_barra,overfitting_audit}.py`。入口为 `factorlib.cli:main`。

| 旧 scripts 文件名（省略 .py） | 目标命令，统一前缀 uv run factorlib |
|---|---|
| build_panel、build_stocks_lb_barra、build_member_extension | data build-futures / build-stocks-rq / build-stocks-barra / build-member-ext |
| download_rq_stocks、audit_data | data download-rq / audit / validate |
| catalog、init_seed_factors、register_stocks_alpha_pool | factor catalog / probe / init-seeds / register-pool |
| run_gp、run_ml、run_dl、run_pipeline | train gp / ml / dl / pipeline |
| run_backtest、run_futures_backtest、run_stocks_backtest | backtest futures / stocks，保留两条期货路径的必要参数 |
| audit_overfitting | audit overfitting |
| run_stocks_research_suite、run_futures_cta_research_suite | research stocks / futures |
| backtest_volume_price_factor、backtest_multi_factors | 迁移黄金因子和多因子对账夹具，复用 factor probe 与 backtest stocks，取消一次性入口 |

- 删除表中 20 个顶层脚本和 `scripts/probes/{common,probe1_selection_bias,probe3_models,probe4_summary,probe4_true_excess,probe5_ic_lag,ridge_signal}.py`。先记录可复现的最后提交及探针参数，替换审计报告中的脚本链接。Phase 1B 已删除导出脚本。保留 verify.sh。
- 本节点同步切换现有脚本门禁，避免删脚本后门禁悬空。检查动态导入、子进程、文档示例和工作目录依赖。每个叶子命令验证帮助、关键参数和合成最小路径。下载测试模拟数据提供方，禁止真实下载。运行上述八个测试文件。

### 4B 静态规则与持久化

**WO-4B.1　异常和写盘边界**

- 在已迁移包中枚举宽泛捕获和直接覆写，按命中位置冻结文件名单。重点检查 core 的 runs、report、registry、extensions、admission_audit，市场 ETL、风险库、优化器与研究输出。
- 只捕获可解释的具体异常，保留异常链和上下文。禁止 BLE001 豁免与静默降级。快照统一走原子写入，追加日志、数据库、memmap 采用各自一致性协议。覆盖中断、损坏、部分写入和并发测试。

**WO-4B.2　启用严格检查**

- 白名单 `pyproject.toml`、`uv.lock`、`scripts/verify.sh`，按诊断逐文件冻结 Python 库、存根与测试整改清单。先记录实际 Pyright 基线，再按类型、测试、Unicode 分批整改。升级锁文件后运行 uv lock --check。
- Pyright standard 覆盖 python/factorlib、python/factorlib_core、tests/python，新增开发依赖 pyright>=1.1.390。Ruff 增加 BLE、SIM、RET、PT、RUF，移除旧脚本豁免，禁止通过批量忽略告警验收。
- 原基线 Ruff 0.17.4 试开规则共 2,486 项，其中 Unicode 2,297 项，未含迁入脚本。禁止无审查全量字符替换，保护中文、数学符号、字段名与因子表达式。复核输出快照和解析结果。

<a id="phase5a"></a>

## 9. Phase 5A · anon400 工程化

### 数据准入与资源预算

主控在获批后检查可用磁盘、内存、GPU、源清单和目标目录，确认 data/ 与 QuantENV/ 被 Git 忽略。将 `QuantENV/final_project/project_data/` 实拷贝至 `data/raw/stocks/anon400/`。先在同一文件系统临时目录完成校验，目标已有版本时比对清单，禁止覆盖冲突文件或删除原始目录。运行时只读归仓副本。

| 资产 | 已核基线 | 处理约束 |
|---|---|---|
| 课程包 | 2017-01-03 至 2024-12-31，1,943 × 5,642，每文件 10,962,406 行 | 对 manifest 的 401 个文件逐个核验字节、SHA256、列、行数、日期和股票键，记录清单指纹 |
| rq | 2,677 日 × 5,478 股，至 2026-11-06，当前 fields.json 登记 31 个 DSL 字段 | 仅允许通过因果审查的原生字段，别名去重，不把辅助字段和挂载暴露计为新增来源 |
| barra | 2,628 日 × 5,642 股，至 2026-11-10，风险协方差自 2017-01-12 起 | 核对交易日历、可用日期、原始价格、指数和风险库完整性，早期无协方差段独立标记 |
| 资源 | 400 列完整 float32 约 16.34 GiB，500 列约 20.42 GiB，750 万行 × 500 列约 13.97 GiB | 内存预算含输入复制、Engine 缓存、中间矩阵、子进程与输出。禁止一次性物化。 |

**WO-5A.1　Cube**

- 新增 `S/anon400/{__init__,cube}.py`、`T/test_anon400_cube.py`。将分列文件流式写入独立派生目录的 float32 memmap，顺序 (F,T,N)。meta.json 含日期、六位证券代码、因子名、dtype、布局、清单指纹、版本和掩码规则。
- 每块核对日期、代码和顺序，检测重复、缺行、轴错位、前导零丢失与无穷值。按键对齐，禁止仅凭 shape 相同直接 reshape。额外输出与 rq/Barra 的匹配率、有效覆盖和未匹配原因。只读分块接口单次工作集小于 2 GB。
- 对照共同股票池与各自自然覆盖，特征有效计数按块累计。验收损坏清单、交换同日两只股票、缺列、部分写入、重复构建、跨块一致性及未来标签扰动。运行 `pytest -q tests/python/test_anon400_cube.py`。

**WO-5A.2　XRay 与一级字典**

- 新增 `S/anon400/{xray,decoder}.py`、`T/test_anon400_xray_and_decoder.py`。复用现有风险回归、Rust Engine 和过拟合审计。分析结果写入独立 `anon400_xray.parquet`，不增加匿名因子注册类型。
- 回归按日、因子、有效样本分块。国家截距与完整行业虚拟变量共线，采用行业零和约束或等价可识别设计。固定权重定义、最小样本、空行业和秩不足处理。验证残差加权正交性、风格与完整解释度、最大风格暴露及残差 RankIC。
- 字典至少 250 个规范化且可计算的去重候选。分批 eval_batch，限制日期块、候选批量和缓存。对共同有效股票处理并列秩，分别核对精确 Spearman 和加速路径。时序表达式带足预热，禁止把分块边界当历史起点。
- 验收已知线性暴露、重复行业列、全空、候选同义、正负号、无匹配、单候选和可恢复的合成公式。运行对应测试及 `tests/python/test_overfitting_audit.py`。

**WO-5A.3　模型与研究编排**

- 新增 `S/anon400/models.py`、`P/research/anon400_suite.py`、`T/test_anon400_models_and_suite.py`。修改 `P/cli/{data,factor,train,research}.py`、`T/test_cli.py`、`scripts/verify.sh`。
- Ridge 使用 Rank-Gauss 目标，按日块累计 XᵀX 与 Xᵀy，优先 float64 累加，记录截距、正则化、病态矩阵策略和残差检查。训练峰值小于 8 GB。对照模型为 5 个预登记种子的 ResidualMLP，逐日截面 IC 损失，零方差截面单独记数。先报告各种子，再报告等权融合。仅在训练和验证阶段选超参。
- 新增 `data build-anon400`、`factor xray`、`factor decode`、`train ridge-highdim`、`research anon400 --exp 1|2|3|4`。每次记录代码版本、数据指纹、日历、随机种子、参数、实际设备、峰值与退出状态。默认诊断不写正式库。
- 合成网格验证 Ridge 分块与直接解、MLP 损失边界、两标签、三组特征、桥接不多移一日、无真实成交额时暂停、留出集隔离和重跑幂等。运行 `pytest -q tests/python/test_anon400_*.py tests/python/test_cli.py`，禁止全量训练或回测。

<a id="phase5b"></a>

## 10. Phase 5B · 经单独批准的全量研究

**WO-5B.1　预检与冻结**　主控只读原始数据与代码，在 data/ 下生成版本化派生资产，在 runs/ 下写清单。完成 10.1 的资源和时间边界核查，逐项列出允许执行与暂停的实验。

**WO-5B.2　实跑与复核**　按 10.2–10.5 独立记录每项命令、输入指纹、结果目录、退出状态与峰值。允许写入 runs/，仅经审核的公式按 10.5 登记内部库。禁止在测量过程中修改源码或冻结参数。发现缺陷回到所属工程节点并使受影响结果失效。

**WO-5B.3　归档**　写入范围限 10.6 列明的报告、AGENTS.md、白皮书、股票手册及三份 README。执行七道门禁，确认无数据资产暂存。

### 10.1 冻结协议与运行条件

先审核数据使用记录，固化白盒池版本、公式方向、候选序列、阈值、调参范围、模型种子、训练折、成本、风险预算、指数和准入规则。保存运行清单与每次修改。若后续根据检验结果调整候选，记录新试验，不重复宣称独立验证。

| 日期 | 允许用途 |
|---|---|
| 2017–2021 | 构造候选、估计参数、拟合模型 |
| 2022 | 选择阈值、超参和融合规则 |
| 2023–2024 | 固定方案的匿名数据历史比较，单列 2024 年 1–2 月 |
| 2025-01 至 2026-11-06 | 纯 rq 公式历史留出检验。费后评价单独经 Barra 执行，按共同可用日期与标签成熟日截断 |
| 未来未观察期 | 规则冻结后再采集，才可作为前瞻验证 |

匿名包原始标签是次日盘中简单收益加随后隔夜简单收益，与 VWAP 比值收益相差两段收益乘积。包末尾标签可能引用 2025 年价格。只在 R-Exp1 诊断使用课程标签，正式训练采用平台重建的已成熟目标。对 2024 年末、各折和最终留出边界执行同一成熟日检查。匿名因子 2024 年后无观测，禁止外推或续填。

每项先执行 `free -g`、`nvidia-smi`，以小块测量 RSS、显存、读写吞吐和单轮时间。目标本地峰值 RAM <14 GB、VRAM <10 GB。预计不满足目标先缩块复测，仍超限则转云端。可用 RAM <6 GB、预计 RAM >16 GB、预计耗时 >15 分钟、出现 OOM 或 exit 137 时禁止继续本地硬跑。预估包括多种子及求解器耗时。

云端按 AGENTS.md 使用受控私有存储，超过 100 MB 禁止反复直传。GPU 首选 L4，内存密集 CPU 任务用高内存实例。4A 后使用临时作业入口安装同一版本 wheel 并调用同一 CLI，不恢复仓库旧脚本。显式设置长任务超时，手建会话绑定退出清理，结束核对 `colab sessions`。仅回收获准的汇总、图表和最终权重。云端缺少求解器许可、数据版本或资源时记录阻塞，不静默改变方法。

以下为未来运行顺序。重建或复用通过指纹校验的两源面板后，再执行研究命令。任何暂停项都必须在报告和退出状态中可识别。

```bash
uv run factorlib data validate
uv run factorlib data build-anon400
uv run factorlib research anon400 --exp 1
uv run factorlib research anon400 --exp 2
uv run factorlib research anon400 --exp 3
uv run factorlib research anon400 --exp 4
```

### 10.2 R-Exp1　测量偏差与因子画像

1. 固定同一组事前信号和成交账本，分别变更基准时钟、标签有效性筛选，形成 2×2 对照。旧错位路径只在诊断代码中显式重建，标注失效口径，禁止作为正式回测选项。
2. 分别报告日覆盖、缺失收益、极端收益分布、分组成员变化、换手、净值、年化主动收益、跟踪误差及 IR。原探针 0.0816 与 0.0726 仅为对照线索，不预设复现幅度。
3. 对 400 列分别报告总收益与特质收益的持有期谱（h=1、2、5、10、20）和单日滞后谱（k=0…20，比较 f[T] 与 y_1[T+k] 或 y_idio_1[T+k]）。仅后者估计衰减半衰期。方向以训练期冻结，信号近零、变号或不稳定则记录不可估计。重叠收益以时间分块置信区间或自相关稳健统计处理。
4. 输出 Barra 解释度、特质残差表现、对白盒池的 Spanning 增量、有效样本及失败原因。全历史描述性剖析与模型选择物理分开，不能以检验期画像筛选 R-Exp2 特征。

### 10.3 R-Exp2　统一成本与风险预算下的模型比较

白盒、匿名、融合三组特征 × y_5、y_idio_5 × Ridge、五种子 MLP，共 12 个主要实验单元。白盒表达式、方向和版本必须是当时可用的快照，禁止从全历史已接纳库反选。统一日历、事前股票池、费用、指数、真实持仓反馈及优化参数。另报各自自然覆盖率，拆出覆盖差异的影响。

输出逐折 RankIC、ICIR、预测日间秩自相关、种子离散、组合换手、费用、跟踪误差、费后 IR 与回撤。正式组合主指标为相同窗口的费后 IR。缺真实指数数据时保留已完成的信号指标，暂停依赖数据的组合判定。参数扫描结果不能反向挑选本轮胜者。

### 10.4 R-Exp3　真实指数、摩擦和容量

| 子项 | 数据要求与暂停条件 | 产出 |
|---|---|---|
| 3a 指数收益 | 000905.XSHG 与 000852.XSHG 真实日收盘、交易日一致。缺口不填零。 | 两条官方基准日收益和共同统计窗口 |
| 3b 指数增强与危机归因 | 各自满足第 1 节的历史权重、真实持仓反馈、风险数据与执行数据要求。禁止代理权重、自动等权及两指数共用同一基准。 | 双指数摩擦表，2024-01 至 02 国家、10 风格、31 行业、特质、费用与时点残差对账 |
| 3c 容量 | 真实早盘成交额，核准交易时段和公司行动后方可开跑。缺失暂停，不用 VWAP 价格推算成交额。 | 1%、3%、5%、10% 参与率 × 1,000 万至 3 亿 AUM 的成交率、阻断、净 IR 和容量敏感度 |

五阶摩擦采用同一信号与基准，逐层只增加指定约束。① 连续权重无费用参考，② 行业、风格和风险约束，③ 换手与现金约束，④ 整手、T+1 和成交阻断，⑤ 非对称费用与滑点。记录每一步增量和不可行日，额外费率与参数扫描单列。只有实际撮合和费用齐备的路径可报告正式净绩效。

容量预测只使用截止 T 日的历史早盘成交额。T+1 实际早盘成交额仅用于事后模拟成交上限。未成交订单反馈真实账本。缺冲击模型标定证据时单列情景假设，禁止给出确定性容量上限。扫描 1B 确认的有效惩罚参数，记录换手、目标项和持仓变化，区分约束饱和与配置失效。

### 10.5 R-Exp4　白盒代理与多重检验

1. 使用纯 rq 因果字段构造候选，冻结候选清单及规范化哈希。记录原始候选、别名、完全重复、数值近似重复和有效策略数量。仅以开发期确定方向、相关阈值、覆盖与符号稳定规则。
2. 比较匿名与候选公式的逐日截面 Spearman。400 × 250 至少产生 10 万对匹配比较，按匹配检验族校正并报告时间分块稳定性。高保真匹配、部分解释与未匹配分开输出。
3. 在开发期保存同一交易日历的完整可比策略收益矩阵，包括失败、淘汰及重试记录。按实际收益策略试验数和相关性估计的有效数分别做 DSR 敏感性。CSCV/PBO 使用完整矩阵和预先指定的选择统计量。匹配比较数、字典数和策略试验数各自记录。上游匿名筛选次数未知，禁止据此宣称已消除选择偏差。
4. 固定入围公式后执行一次历史留出检验。零命中、收益样本不足或仅一个策略无法计算 PBO 时标注原因，不强行生成通过率。保留多重检验结果和经济解释供人工复核。
5. 仅以可复现表达式和合法来源登记 candidate，关联运行、数据、公式及审计指纹。按 market 与 canon_hash 去重，不覆盖已有状态。人工审核后方可升为 accepted。原始匿名列和画像不入注册库。

### 10.6 报告与人工复核

每次运行在 `runs/` 记录清单、逐日指标、数据缺口和资源账。报告归档至 `docs/research/stocks_anon400_fusion_report.md`，同步 AGENTS.md、白皮书、股票手册和命令示例。逐项使用“已完成 / 数据不足暂停 / 不可估计 / 执行失败”状态。暂停项列重启条件，禁止将部分完成写成全量完成。

人工核对 R-Exp1 的时钟及掩码贡献、R-Exp2 的共同窗口与种子离散、R-Exp3 真实基准及容量成交约束、R-Exp4 的筛选记录与公式经济含义。研究报告只提交获准的汇总，不提交原始数据、数据库和模型。

<a id="checks"></a>

## 11. 验证矩阵与回滚

### 七道门禁（4B 起全部纳入 verify.sh）

| 门禁 | 阻断条件 |
|---|---|
| 1 Git | 审计暂存对象实际字节和路径，排除纯删除。禁止 exports、data、runs、QuantENV、local_backtest、密钥、许可、数据文件、压缩包、memmap、npy、npz、模型权重与超过 1,048,576 字节的单文件。 |
| 2 配置 | YAML/TOML 语法、重复键、未知字段、业务范围、配置透传、旧资产版本与 uv lock --check。 |
| 3 Rust | rust-analyzer 缺失或诊断失败即阻断。cargo check --all-targets、clippy --all-targets -- -D warnings、fmt --check、test 含性质测试。构建本次扩展并核对加载来源。 |
| 4 Python | Ruff check、format --check 与 Pyright standard 全部通过。包含存根、测试和迁移后的包。 |
| 5 自动化测试 | pytest -q tests/python，记录收集、通过及跳过。关键 CPU 求解、数值对账、数据库和接口测试不得因依赖缺失跳过。真实资产及 GPU 测试单独注明。 |
| 6 因果 | pytest -q tests/python/test_perturbation.py，覆盖双市场、跨源桥接、持仓反馈、未来标签缺失及折边界。 |
| 7 入口 | 验证 factorlib 顶层、六域与每个叶子命令帮助、错误退出及关键合成流程。5A 新命令同步纳入。 |

### 必须能定位到测试用例的验收清单

| 编号 | 节点 | 故障注入和预期 |
|---|---|---|
| T01–03 | 1A | 非周期指数、缺基准、同源日序列。逐日对齐，绝对模式无超额，Rust 与 Python IR 一致。 |
| T04–06 | 1A / 3C | 未来收益改空。组员、Top 换手、预测池不变，事后覆盖率变化。 |
| T07–08 | 1A | 短窗口、跨年和缺标签。实现日严格早于冻结时刻，缺指定标签失败。 |
| T09 | 1B / 3B | 非饱和截面改变惩罚量，求解权重或换手随之变化。 |
| T10 | 3B | 交易阻断或整手不足，下一期输入与真实账本一致。 |
| T11–12 | 1B / 3B | 缺真实权重、拼错配置、线程与路径改动。禁止静默降级和丢字段。 |
| T13 | 3C | 分块预热、并列和全空截面与参考一致。 |
| T14 | 5A | 修改留出期收益，冻结前的候选、标准化、模型参数及超参不变。 |
| T15 | 3A | 使用既有 v2 数据库副本，心跳和历史记录可继续读写。 |
| T16 | 5A | 交换键、破坏文件或中断构建，拒绝发布新立方体。 |

每个节点保留上一通过提交与产物版本。出现回归时停止后续派发，隔离失败运行，恢复上一有效清单。数据库迁移先在副本预演，失败回滚事务。代码回退通过独立反向提交完成，不覆盖用户工作区，不删除原始数据，不强推。
