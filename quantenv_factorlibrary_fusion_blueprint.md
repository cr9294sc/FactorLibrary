# QuantENV × FactorLibrary 全仓 Pragmatic 重构与高维数据融合总蓝图（v3）

> [!IMPORTANT]
> **当前分支进度基线（Phase 0 已落地验证）**
> - 工作分支：`refactor/headless-pragmatic`（首笔提交 `43aaefc` 已通过全量 `verify.sh --all`）；
> - 已完成清理：彻底移除 `python/factorlib/frontend/`、`workbench_server.py`、`core/workbench.py`、`core/closed_loop_base.py`、`markets/{stocks,futures}/closed_loop.py`、`scripts/run_web.py`、`tests/python/test_workbench.py` 及根目录前端残留文件，**净删 24,804 行代码**与 14 个 HTTP/Web 传递依赖。

---

## 一、全仓剩余架构病灶与代码规范违规总账

结合 **Pragmatic 工程准则**、**Context7 官方文档规范**（`PyO3 0.22`、`rust-numpy 0.22`、`Polars 2.0`、`Pyright`、`Ruff`）及 [`docs/quantenv_fusion_blueprint_audit.md`](docs/quantenv_fusion_blueprint_audit.md) 的实测证据，当前仓库剩余 ~7.6 万行代码存在以下 **5 大系统性债务**：

| 债务类别 | 具体定位与反模式表现 | 重构根治目标 |
| :--- | :--- | :--- |
| **1. 历史外部作业兼容垫片与双轨冲突配置** | • `stocks/custom_strategy.py`（1,242 行）手写伪 `_CompatDataFrame/_CompatSeries` 兼容外部 `factorsim` 作业；<br>• `stocks/strategy_export.py`、`futures/strategy_export.py`、`export_factorsim_strategy.py` 系原 Web 3-Tab 导出弹窗遗留；<br>• `configs/stocks/backtest.yaml` 同时存在 `portfolio.optimizer` 与 `strategy:` 两套同名异义字段（审计 §2.2 指出的混乱源头）。 | **彻底切除 ~2,500 行历史作业垫片与导出器**（保留期货自研 CTA 使用的轻量原生 NumPy `StrategyBase`），将股票回测 YAML 收敛为单一无歧义 schema。 |
| **2. 五大千行“上帝文件”与分层倒挂** | • Rust `py.rs`（2,269 行）：单文件堆砌所有绑定，内部全用 `Result<_, String>` 字符串报错；<br>• `stocks/optimizer.py`（1,971 行）：配置、信号塑形、风控守卫、凸规划、漂移追踪混于一处，且残留与 Barra 风险项互斥的死分支 `horizon_mode`；<br>• `core/registry.py`（1,705 行）：DDL 迁移、因子库、配方、原 Web 子进程心跳表混杂；<br>• `core/config.py`（1,312 行）与 `core/panel.py`：把股/期专属配置与期货字段硬编码塞在市场无关的 `core/` 中，靠 `_hooks.py` 全局可变单例打补丁。 | **按单一职责拆解五大巨石模块**；严守 `core/` 零市场知识红线，用显式冻结注册表替代 `_hooks.py` 可变全局状态；Rust 侧接入 `thiserror` 类型化错误自动映射 `PyErr`。 |
| **3. 散乱巨型 `scripts/` 与入口重叠** | • 剩余 19 个脚本普遍使用 `sys.path.insert` + `# noqa: E402`；<br>• `run_stocks_research_suite.py`（1,402 行）、`run_futures_cta_research_suite.py`（1,439 行）、`download_rq_stocks.py`（1,041 行）、`audit_data.py`（987 行）把核心算法直接写在脚本内，且回测脚本多套并存。 | **建立统一 `factorlib` 标准子命令 CLI**（`data / factor / train / backtest / audit / research`），业务逻辑 100% 入包受单测与类型门禁保护，清理合并冗余脚本。 |
| **4. 静态类型盲区、吞异常与非原子 I/O** | • 缺少 `python/factorlib_core/__init__.pyi` 跨语言类型存根，且 `verify.sh` 无 `pyright` 静态类型检查；<br>• 剩余 **44 处 `except Exception`**（含静默 `pass/continue`），未启用 Ruff `BLE001`；<br>• Parquet/JSON/CSV/报告直接覆写目标文件（崩溃即损坏）；<br>• Rust `ops/elem.rs`、`expr/parser.rs` 存在无不变量证明的 `.unwrap()`。 | **全套 Pragmatic 严格门禁**：补齐 `.pyi` + `Pyright` + Ruff `BLE001/SIM/RUF/PT/RET` 零豁免 + `core/io.py` `os.replace` 原子写 + `stderr` 结构化日志 + Rust 非测试路径 `clippy::unwrap_used` 拦截。 |
| **5. 测量与高维计算硬伤（审计坐实）** | • `backtest.py:137` 误取远期 `bench_ret` 致回测超额错位 2 天（`rq` 亦缺 `bench_c2c`）；<br>• `gp/engine.py:62` `y_idio_1` 窗口误判为 5 日；<br>• `ml/dataset.py` 与 `dl/dataset.py` 双套慢循环、120~150GB 内存膨胀及对已标准化特征二次失真归一化；<br>• `anon400` 需严防 `isfinite(label)` 前视掩码与全天 ADV 容量虚高。 | **精准修复测量与向量化数据集层**，接入 150 行 `float32 memmap` + 事前在池掩码（$T$ 日收盘 `barra.in_universe_mask`），打通 `anon400` 解剖、逆向破译与极简线性优先回测闭环。 |

---

## 二、重构后目标架构与完整目录蓝图

### 2.1 五层清晰架构拓扑

```mermaid
flowchart TD
    CLI["Layer 5: 统一命令行入口层 (factorlib.cli)\nfactorlib data | factor | train | backtest | audit | research\nstdout 纯净结构化输出 | stderr 结构化日志"]

    RES["Layer 4: 研究工作流与实证编排层 (factorlib.research)\nA股指增套件 | 期货CTA套件 | anon400 四大实证 (R-Exp1~4) | 摩擦瀑布与早盘30m容量压测"]

    subgraph MKT["Layer 3: 市场域适配层 (factorlib.markets & gp/ml/dl)"]
        FUT["markets/futures/\nconfig | etl | risk_model(14因子)\noptimizer | cta_strategies | backtest"]
        STK["markets/stocks/\nconfig | panel_loader | ares_bridge | bridge | barra(42因子)\noptimizer/{config,shaper,guard,solver,drift} | backtest\nanon400/{cube,xray,decoder}"]
        MOD["建模与挖掘引擎\ngp/ (STGP + 临时label破译)\nml/ & dl/ (共享向量化 float32 切片 | GPU Ridge + Bagged MLP)"]
    end

    CORE["Layer 2: 纯市场无关核心层 (factorlib.core)\nerrors | io (os.replace原子写) | config (基础契约) | panel | panel_utils\npreprocess (向量化截面归一化 + 事前掩码) | probe | evaluate | overfitting_audit\nregistry/{schema,factors,recipes,runs}"]

    RUST["Layer 1: Rust 极速计算内核 + 类型存根 (factorlib_core)\npanel | ops (106算子) | expr | metrics | backtest/{stocks,futures}\npy/{mod,error,array,engine,metrics,backtest} (thiserror->PyErr, 零裸unwrap)\npython/factorlib_core/__init__.pyi"]

    CLI --> RES
    CLI --> MKT
    RES --> MKT
    MKT --> CORE
    CORE --> RUST
```

---

### 2.2 旧文件删除 / 拆分 / 迁移全景对照表

| 动作 | 原路径 | 重构后目标路径与处理方式 |
| :--- | :--- | :--- |
| **彻底删除** | `python/factorlib/markets/stocks/custom_strategy.py`<br>`python/factorlib/markets/stocks/strategy_export.py`<br>`python/factorlib/markets/futures/strategy_export.py`<br>`scripts/export_factorsim_strategy.py`<br>`scripts/backtest_volume_price_factor.py`<br>`scripts/backtest_multi_factors.py` | 移除外部 `factorsim` 伪 pandas 垫片、原 Web 3-Tab 策略导出器及早期一次性手工对账巨型脚本（黄金因子算子对账保留在 `tests/python/test_rust_core.py` 与标准回测单测中）。 |
| **Rust 拆分** | `rust/factorlib_core/src/py.rs`（2,269 行） | 拆分为：<br>• `src/error.rs`（统一 `CoreError` 枚举，基于 `thiserror`）<br>• `src/py/mod.rs`（模块注册入口）<br>• `src/py/error.rs`（`impl From<CoreError> for PyErr`）<br>• `src/py/array.rs`（`PyArcMatrix` 只读零拷贝借用与 Fortran 视图转换）<br>• `src/py/engine.rs`（`PyEngine` 与算子/后处理批求值）<br>• `src/py/metrics.rs`（IC、分位数、相关性、Spanning 绑定）<br>• `src/py/backtest.rs`（股票与期货回测状态机绑定）<br>+ 新增 `python/factorlib_core/__init__.pyi` 完整静态类型存根。 |
| **Python 拆分** | `python/factorlib/core/config.py`（1,312 行） | • `core/config.py`：仅保留 `ConfigError`、基础解析器与跨市场共享配置（`GPConfig`、`MLConfig`、`WalkForwardConfig`）；<br>• `markets/futures/config.py`：下放 `DominantConfig`、`ExecPriceConfig`、`FuturesDataConfig`、`FuturesFeeConfig` 等期货专属配置；<br>• `markets/stocks/config.py`：下放 `StockDataConfig`、`StockFeeConfig`、`StockBacktestConfig`（清除 `backtest.yaml` 双轨冲突 `strategy:` 节）。 |
| **Python 拆分** | `python/factorlib/core/panel.py` + `core/_hooks.py` | 移除 `core/panel.py` 中硬编码的期货 `DEFAULT_AUX_BACKTEST_FIELDS`（改由各市场 `MarketProfile.aux_backtest_fields` 声明）；废除 `_hooks.py` 可变全局回调，改用 `markets/registry.py` 冻结描述符映射 + 启动快速校验（Fail-Fast）。 |
| **Python 拆分** | `python/factorlib/core/registry.py`（1,705 行） | 拆分为 `python/factorlib/core/registry/` 子包：<br>• `schema.py`（WAL 连接、原子事务上下文、DDL 与版本校验，清理已废弃的 Web 心跳轮询冗余逻辑）<br>• `models.py`（`slots=True` 强类型记录 dataclass）<br>• `factors.py`（因子与多周期指标仓储）<br>• `recipes.py`（`FeatureSet` 与不可变 `ResearchRecipe` 仓储）<br>• `runs.py`（实验运行追踪仓储）。 |
| **Python 拆分** | `python/factorlib/markets/stocks/optimizer.py`（1,971 行） | 拆分为 `python/factorlib/markets/stocks/optimizer/` 子包：<br>• `config.py`（单一清晰 `BarraOptimizerConfig`）<br>• `shaper.py`（`SignalShaper` 截面秩、软行业中性、低波倾斜与幂次记忆）<br>• `guard.py`（`DynamicRiskGuard` `SIZE` 异动自适应守卫）<br>• `solver.py`（单期 Barra 42 因子低秩协方差 MOSEK/CLARABEL 求解器，删除与风险项互斥的死分支 `horizon_mode`）<br>• `drift.py`（`PositionDriftTracker` 真实持仓漂移递推）。 |
| **向量化抽离** | `ml/dataset.py` + `dl/dataset.py` 重复预处理 | 抽离共享模块 `python/factorlib/core/preprocess.py`：<br>• 向量化 `float32` 截面 MAD 截断、Rank-Gauss / Z-Score 变换与因果滚动时序特征（彻底消灭三重 Python 循环与 `list-of-lists` 120GB 内存爆炸）；<br>• 原生支持 `pre_standardized=True`（跳过对已标准化特征的重复有损变换）与统一 `build_ex_ante_mask()` 事前在池掩码。 |
| **新增基础层** | （缺失项补齐） | • `python/factorlib/core/errors.py`：领域异常层级（`FactorLibError` → `ConfigError / DataAlignmentError / LookaheadViolationError / SolverError / RegistryError`）；<br>• `python/factorlib/core/io.py`：`write_text_atomic`、`write_json_atomic`、`write_csv_atomic`、`write_parquet_atomic`（统一基于同目录 `tempfile.mkstemp` + `fsync` + `os.replace`）。 |
| **新增 `anon400`** | `QuantENV/` + `scripts/probes/` | • 原始数据归仓 `data/raw/stocks/anon400/`（`QuantENV/` 已入 `.gitignore`）；<br>• 新增 `python/factorlib/markets/stocks/anon400/`：<br>  - `cube.py`（~150 行 `float32 memmap` 立方体构建、SHA256 校验与 `T_close` 事前在池掩码）<br>  - `xray.py`（Barra 42 因子批回归 $R^2$、`y_1..20` vs `y_idio_1..20` 双谱衰减、Spanning 增量，输出 sidecar `anon400_xray.parquet`）<br>  - `decoder.py`（`rq` 250+ 标准日频算子字典 GPU 极速匹配 + 轻量 STGP 临时 `label` 逆向破译与 2025–2026 双重验真入库）<br>  - `models.py`（GPU 法方程 Ridge 主力 + 5-seed 纯净截面 IC 损失 ResidualMLP 对照）。 |
| **CLI 与脚本收敛** | 散乱的 19 个 `scripts/*.py` | 新增 `python/factorlib/cli/`（注册 `[project.scripts] factorlib = "factorlib.cli:main"`）与 `python/factorlib/research/{stocks_suite,futures_suite,anon400_suite}.py`：<br>• `factorlib data {build,download-rq,audit,build-anon400}`<br>• `factorlib factor {catalog,probe,init-seeds,register-pool,xray,decode}`<br>• `factorlib train {gp,ml,dl,ridge-highdim}`<br>• `factorlib backtest {stocks,futures}`<br>• `factorlib audit {overfitting}`<br>• `factorlib research {stocks,futures,anon400}`<br>保留精简后的核心 `scripts/` 作为调用 `factorlib.cli` 的 <30 行无 `sys.path.insert` 薄转发入口（兼容既有命令习惯与 `verify.sh`）。 |

---

## 三、Pragmatic & Context7 代码规范与门禁升级细则

### 3.1 `pyproject.toml` 静态类型与 Lint 严格配置（经 Context7 官方配置核验）

1. **新增 `pyright` 开发依赖与 `[tool.pyright]` 配置**：
   ```toml
   [project.optional-dependencies]
   dev = [
       "pytest>=8",
       "hypothesis>=6",
       "maturin>=1.7",
       "ruff>=0.5",
       "pyright>=1.1.390",
   ]

   [project.scripts]
   factorlib = "factorlib.cli:main"

   [tool.pyright]
   include = ["python/factorlib", "python/factorlib_core", "tests/python", "scripts"]
   extraPaths = ["python"]
   pythonVersion = "3.12"
   pythonPlatform = "Linux"
   typeCheckingMode = "standard"
   reportMissingImports = "error"
   reportMissingTypeStubs = false
   ```
2. **升级 `[tool.ruff.lint]` 规则集并清零局部豁免**：
   - 在现有 `["E", "W", "F", "I", "UP", "B", "C4"]` 基础上新增：
     - `"BLE"`（`BLE001`：严禁盲目捕获 `except Exception:` 吞没错误）；
     - `"SIM"`（`flake8-simplify`：消除冗余分支嵌套）；
     - `"RET"`（`flake8-return`：规范卫语句提前返回）；
     - `"PT"`（`flake8-pytest-style`：规范测试断言与 fixture）；
     - `"RUF"`（Ruff 原生死代码、可变默认值与隐式拼接检查）；
   - 删除 `[tool.ruff.lint.per-file-ignores]` 中 `"scripts/audit_data.py" = ["F841", "C414"]` 豁免，直接修干净源码。

### 3.2 Pragmatic 编码纪律硬性约定（全仓统一执行）

- **函数签名与命名词法**：
  - 严格遵循动词前缀契约：`get_*`（纯同步读取/派生计算，绝不改状态，Rust 侧省略 `get_` 前缀）、`is_* / has_* / should_*`（正向布尔谓词）、`to_* / parse_*`（纯转换不原地修改输入）、`create_*`（构造富对象）、`write_*_atomic`（原子写盘）；
  - 超过 3 个参数或含布尔开关的公共函数一律使用 keyword-only 参数（`*, pre_standardized: bool = False`），消除位置布尔标志调用；
  - 单个函数保持单一抽象层级（Stepdown Rule），使用卫语句提前返回（Guard Clauses）压平嵌套。
- **错误、日志与数值安全**：
  - 严禁裸 `except:` 或吞异常；在 I/O、数据库、求解器与解析边界捕获具体异常并链式抛出 `raise DataAlignmentError(...) from exc`；
  - 库代码 `python/factorlib/` 内 **0 处 `print()`**，统一使用 `logging.getLogger(__name__)` 输出至 `stderr`，仅 `factorlib/cli/` 将结构化结果数据写往 `stdout`；
  - 所有除法必须做非零与 `isfinite` 防护；所有结果文件（Parquet / JSON / CSV / Markdown / HTML）统一走 `core/io.py` 原子写。
- **Rust 安全与整洁约定**：
  - 生产模块（非 `#[cfg(test)]`）禁止无证明的 `.unwrap()`（改用 `?` 传播 `CoreError` 或在极少数数学必然成立处使用 `.expect("invariant: ...")` 并配 `#![warn(clippy::unwrap_used)]`）；
  - 所有 `unsafe` 块（仅限 `PyArray2::borrow_from_array_bound` 零拷贝只读导出）保留完整 `// SAFETY:` 生命周期不变量证明并立即 `make_nonwriteable()`。
- **注释精简原则**：删除一切复述代码语法的废话注释与被注释掉的死代码，仅保留 *Why*（权衡原因）、一行数学/时钟公式契约与非直观边界说明。

### 3.3 `scripts/verify.sh` 升级为七道硬门禁

1. **Gate 1（数据防泄漏）**：校验暂存区无 `exports/ | data/ | runs/ | QuantENV/ | local_backtest/`、无数据二进制后缀、单文件 `< 1MB`；
2. **Gate 2（配置与锁文件）**：全量 YAML/TOML 解析 + 配置语义单测 + `uv lock --check`；
3. **Gate 3（Rust 内核门禁）**：`rust-analyzer diagnostics` + `cargo check --all-targets` + `cargo clippy --all-targets -- -D warnings` + `cargo fmt --check` + `cargo test`（含 `proptest`）；
4. **Gate 4（Python 静态分析与类型门禁）**：`ruff check`（含 `BLE001`）+ `ruff format --check` + **`pyright` 零错误**；
5. **Gate 5（Python 单元与集成测试）**：`pytest tests/python`（含基准零滞后对齐测试、事前掩码无泄漏测试、原子写测试）；
6. **Gate 6（反未来函数摄动门禁）**：`pytest tests/python/test_perturbation.py` bit 级零差异；
7. **Gate 7（统一 CLI 健全性门禁）**：`factorlib --help` 及全部 6 大子命令域 `--help` 退出码校验。

---

## 四、`QuantENV (anon400)` 深度融合与四大实证设计（无缝嵌入新框架）

在新架构 `markets/stocks/anon400/` 与 `research/anon400_suite.py` 中，严格按校准后的无漏洞口径落地 4 组实证实验（由 `factorlib research anon400` 一键驱动）：

1. **`R-Exp1`（测量排雷与 400 因子 Barra 42 因子 X 光解剖）**：
   - 定量展示修复 `bench_c2c` 2 日错位与切换 $T$ 日收盘**事前在池掩码**（剔除 `isfinite(label)` 的 `+12%` 前视虚高）前后的真实指标对比；
   - 批量回归拆解 400 因子的 Barra 42 因子风格解释度 $R^2_{\text{Barra}}$，同步对比**总收益 `y_1/5/10/20`** 与**纯特质收益 `y_idio_1/5/10/20`** 的真实半衰期衰减曲线，并输出 `anon400_xray.parquet` sidecar 画像表。
2. **`R-Exp2`（黑白融合、`y_idio_5` 特质目标与极简模型费后裁决）**：
   - 在 3 组特征集（白盒池 / `anon400` / 黑白融合）$\times$ 2 类目标（`y_5` vs `y_idio_5`）上，对比 **Rank-Gauss 目标 GPU 法方程 Ridge（主力）** 与 **5 种子纯净截面 IC 损失版 ResidualMLP（对照）** 及二者融合；
   - 不仅对比事前掩码 RankIC、ICIR 与日间秩自相关，更统一接入拆分重构后的**单期 `BarraPortfolioOptimizer`**，以**真实费后净 IR** 一锤定音裁决非线性与特质标签的实盘净贡献。
3. **`R-Exp3`（中证 500 / 中证 1000 五阶摩擦漏斗、微盘危机归因与早盘 30m 容量带）**：
   - 在 **CSI500** 与 **CSI1000** 双基准上输出五阶实盘摩擦瀑布归因（无摩擦分位 → T+1/整手 → 涨跌停阻断逆向选择 → 非对称税费滑点 → 单期 Barra QP 压降换手至 `~1.5%` 挽回净超额）及 2024.01–02 微盘流动性危机 42 因子归因；
   - 扫描 QP `turnover_penalty` 参数稳健高原，并以截至 $T$ 日的**早盘 30 分钟成交额代理**为分母，输出单票成交上限占早盘成交额 `1% / 3% / 5% / 10%` 下的 `1,000 万 ~ 3 亿` AUM 容量衰减区间。
4. **`R-Exp4`（两级白盒逆向破译收编与 `2025–2026` 唯一干净样本外验真）**：
   - 第一级用 `rq` 50+ 字段生成 250+ 标准日频算子字典做 GPU 相关性极速匹配，第二级将高纯度未破译特质簇挂为临时 `label` 跑轻量多岛 STGP 拟合；
   - 经 `2022–2024` 保真度过滤后，将破译出的显式白盒公式在 **`2025.01–2026.11` 零污染样本外真实行情**中进行 Barra QP 指增盲测与已知试验数 `DSR / PBO` 检验，合格因子正式永久入库 `factors.sqlite`。

---

## 五、分阶段原子 Commit 推进路线图（每阶段独立过 `verify.sh --all`）

> [!WARNING]
> **渐进式零破坏重构纪律**
> 每个阶段完成后立即运行 `bash scripts/verify.sh --all`，确认既有期货 CTA 与股票 Barra 全部测试 100% 绿灯后独立提交一个中文 Angular Commit，绝不攒成无法定位回归的超大批次。

```mermaid
flowchart LR
    P0["Phase 0 (已完成)\n切除前端/服务端全栈\n净删 24,804 行 (43aaefc)"]
    P1["Phase 1: 修测量硬伤与砍历史垫片\n修 bench_c2c & gp 窗口 | 删 custom_strategy/export\n建 errors.py & 原子 io.py"]
    P2["Phase 2: Rust 内核模块化与类型存根\n拆 py.rs 为 6 子模块 + thiserror->PyErr\n清理裸 unwrap + 补 __init__.pyi"]
    P3["Phase 3: Python 核心与上帝文件解耦\n拆 config/registry/optimizer | 净化 core/panel\n抽离共享向量化 float32 preprocess.py"]
    P4["Phase 4: 统一 CLI 与全仓严格门禁\n建 factorlib 六域 CLI & research/ 包\n清零 44 处吞异常 | 开 Pyright + Ruff BLE001"]
    P5["Phase 5: anon400 模块与四大实证落地\n数据归仓 + cube/xray/decoder/models\n跑通 R-Exp1~4 并归档旗舰报告与文档"]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5
```

1. **Phase 1 — 修测量硬伤、切除历史作业垫片与建立原子 I/O 基础设施**：
   - 修复 `backtest.py` + `panel_loader.py` 的 `bench_c2c` 2 日错位并补零滞后对齐单测；修复 `gp/engine.py` `y_idio` 窗口解析与支持 `y_20 / y_idio_20`；
   - 删除 `stocks/custom_strategy.py`、`stocks/strategy_export.py`、`futures/strategy_export.py`、`export_factorsim_strategy.py` 及 `configs/stocks/backtest.yaml` 双轨冗余 `strategy:` 节；
   - 新建 `core/errors.py` 与 `core/io.py`（原子落盘）。
2. **Phase 2 — Rust 计算内核绑定模块化、类型化错误与 `.pyi` 存根补齐**：
   - 将 2,269 行的 `rust/factorlib_core/src/py.rs` 拆分为 `src/error.rs` + `src/py/{mod,error,array,engine,metrics,backtest}.rs`，实现 `From<CoreError> for PyErr` 并清理非测试代码裸 `.unwrap()`；
   - 编写完整 `python/factorlib_core/__init__.pyi` 并重编译验证所有 Rust + Python 对账测试。
3. **Phase 3 — Python 五大上帝文件拆分、`core/` 分层净化与向量化预处理统一**：
   - 将股/期专属配置从 `core/config.py` 下放至 `markets/{stocks,futures}/config.py`；清理 `core/panel.py` 期货硬编码字段与 `_hooks.py` 全局可变单例；
   - 将 `core/registry.py` 拆分为 `core/registry/` 子包，将 `stocks/optimizer.py` 拆分为 `stocks/optimizer/` 子包（移除互斥死分支 `horizon_mode`）；
   - 新建 `core/preprocess.py`，重构 `ml/dataset.py` 与 `dl/dataset.py` 彻底消除 `list-of-lists`、三重循环、150GB 内存膨胀与重复归一化。
4. **Phase 4 — 统一 `factorlib` CLI 收敛、全仓清零吞异常与开启 Pyright/BLE001 门禁**：
   - 将千行研究脚本逻辑迁入 `factorlib/research/`，建成 `factorlib` 六域标准子命令 CLI，清理重叠一次性脚本；
   - 逐一整改剩余 44 处 `except Exception` 与库内 `print()`，接入 `core/io.py` 原子写；
   - 在 `pyproject.toml` 与 `scripts/verify.sh` 正式开启 `pyright` 与 Ruff `BLE001 / SIM / RET / PT / RUF` 严格门禁并全仓清零告警。
5. **Phase 5 — `anon400` 数据归仓、四大功能模块实现与 `R-Exp1 ~ R-Exp4` 全量实跑归档**：
   - 迁移 `anon400` 至 `data/raw/stocks/anon400/`，落地 `markets/stocks/anon400/{cube,xray,decoder,models}.py`；
   - 依次跑通 `R-Exp1`（Barra X 光与 1–20d 特质衰减谱）、`R-Exp2`（GPU Ridge vs 5-seed MLP 费后裁决）、`R-Exp3`（CSI500/1000 摩擦漏斗与早盘 30m 容量带）与 `R-Exp4`（两级白盒破译与 2025–2026 干净盲测 DSR），同步更新 `AGENTS.md` 与架构白皮书。
