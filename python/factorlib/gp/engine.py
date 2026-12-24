"""强类型遗传规划 (STGP) 主循环演化控制器 (gp/engine.py)。

严格遵循白皮书第 9 章与 14.2 节架构设计：
- 整合多岛演化模型 (`Island`)、环形拓扑迁移 (`RingMigrationController`)、
  强类型变异交叉管线 (`VariationPipeline`)、Rust 极速批求值 (`Engine.eval_gp_batch`)、
  名人堂 (`HallOfFame`) 以及五步正交化准入管线 (`AdmissionPipeline`)；
- 综合适应度函数严格执行：
  `F(expr) = |ICIR_train| - lambda * NodesCount - Penalty_cov - Penalty_corr`；
- 固定随机种子下 100% 确定性复现演化轨迹与挖掘结果。
"""

from __future__ import annotations

import logging
import math
import time
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, NoReturn
from zipfile import BadZipFile

import numpy as np

from factorlib.core.config import GPConfig
from factorlib.core.errors import ConfigError, FactorLibError
from factorlib.core.labels import assert_label_maturity, parse_label_horizon, validate_trading_dates
from factorlib.core.panel import Panel
from factorlib.core.protocols import resolve_panel_market
from factorlib.core.registry import FactorRegistry, FeatureSetRecord
from factorlib.core.runs import RunTracker
from factorlib.gp.admission import AdmissionPipeline, AdmissionSummary, AdmittedFactor
from factorlib.gp.canon import canonicalize_population
from factorlib.gp.islands import Island, RingMigrationController
from factorlib.gp.primitives import PrimitiveSet
from factorlib.gp.select import HallOfFame
from factorlib.gp.tree import Individual
from factorlib.gp.variation import VariationPipeline

logger = logging.getLogger(__name__)


@dataclass
class GenerationStats:
    """单代演化统计指标快照。"""

    generation: int
    pop_size: int
    unique_in_pop: int
    new_evaluated: int
    total_unique_evaluated: int
    best_fitness: float
    mean_fitness: float
    best_ic_ir: float
    best_ic_mean: float
    mean_nodes: float
    mean_depth: float
    migrated: int
    elapsed_ms: float
    best_expr: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject_fold(reason: str) -> NoReturn:
    logger.warning("跳过 GP 切分，%s", reason)
    raise ValueError(f"GP 无有效切分，{reason}")


class GPEngine:
    """强类型遗传规划 (STGP) 批量因子挖掘引擎。"""

    def __init__(
        self,
        cfg: GPConfig,
        panel: Panel,
        registry: FactorRegistry | None = None,
        pset: PrimitiveSet | None = None,
        tracker: RunTracker | None = None,
        market: str | None = None,
        recipe_id: str | None = None,
        feature_set: FeatureSetRecord | dict[str, Any] | None = None,
        register_status: str = "accepted",
    ) -> None:
        self.cfg = cfg
        self.panel = panel
        self.registry = registry
        self.tracker = tracker
        self.market = (
            str(market).strip().lower()
            if market is not None
            else resolve_panel_market(panel, default="futures")
        )
        self.recipe_id = recipe_id
        self.register_status = register_status
        self.label_name = cfg.label
        self.horizon = parse_label_horizon(self.label_name)
        if self.label_name not in panel.labels:
            raise ConfigError(f"GP 面板缺少请求的预测标签 {self.label_name!r}")

        # 解析训练/验证/测试行索引切片
        (
            self.train_slice,
            self.valid_slice,
            self.test_slice,
            self.effective_splits,
            self.effective_min_names,
            self.train_active_days,
        ) = self._resolve_splits()
        self.rust_engine = panel.to_rust_engine()

        # 短样本限制最大窗口，避免回看期超过训练集长度导致覆盖率归零。
        max_cov_win: int | None = None
        if self.train_active_days < 300:
            max_cov_win = max(
                5,
                int(self.train_slice[1] * (1.0 - self.cfg.fitness.min_coverage + 0.20)),
            )

        if pset is not None:
            self.pset = pset
        else:
            fs_dict = (
                feature_set.to_snapshot_dict()
                if isinstance(feature_set, FeatureSetRecord)
                else (dict(feature_set) if isinstance(feature_set, dict) else {})
            )
            base_fields_wl = fs_dict.get("base_fields") or None
            if base_fields_wl is not None:
                wl_list = [str(x) for x in base_fields_wl]
                for ext_item in getattr(panel, "attached_extensions", []):
                    if isinstance(ext_item, dict):
                        wl_list.extend(str(ef) for ef in ext_item.get("fields", []))
                fields_wl: Sequence[str] | None = wl_list
            else:
                fields_wl = None

            self.pset = PrimitiveSet.from_panel(
                panel,
                windows=fs_dict.get("windows") or None,
                constants=fs_dict.get("constants") or None,
                max_window=max_cov_win,
                fields_whitelist=fields_wl,
                operators_whitelist=fs_dict.get("operators") or None,
            )
        self.variation = VariationPipeline(
            pset=self.pset,
            limits=self.cfg.limits,
            variation_cfg=self.cfg.variation,
        )
        self.migration_controller = RingMigrationController(
            interval=self.cfg.migration.interval,
            k_individuals=self.cfg.migration.k_individuals,
        )

        self.islands: list[Island] = []
        self.hall_of_fame = HallOfFame(capacity=self.cfg.hall_of_fame_size)
        self.history: list[GenerationStats] = []
        self.last_admission_summary: AdmissionSummary | None = None

        # 缓存已评估过的规范化哈希结果，避免跨代重复统计
        self._fitness_cache: dict[str, dict[str, Any]] = {}
        self._library_train_mats: list[np.ndarray] = self._load_library_train_matrices()

    def _resolve_splits(
        self,
    ) -> tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        dict[str, tuple[str, str]],
        int,
        int,
    ]:
        """按交易日历构造半开区间，下一阶段首日前冻结。"""
        dates = validate_trading_dates(self.panel.dates)
        size = len(dates)
        purge = self.horizon + 1
        min_days = 3
        if size < 3 * (min_days + purge):
            _reject_fold(f"{size} 个交易日不足以隔离三段样本，{purge=}")

        splits = self.cfg.splits
        has_test = "test" in splits
        if not {"train", "valid"} <= splits.keys():
            splits = GPConfig().splits | splits
            has_test = True
        elif (
            self.recipe_id is not None
            and self.registry is not None
            and splits.get("test") == GPConfig().splits["test"]
        ):
            # gp_config_from_dict 会补齐默认 test，只有配方快照能区分省略和显式指定。
            recipe = self.registry.get_recipe(self.recipe_id)
            if recipe is not None and {"train", "valid"} <= recipe.splits.keys():
                has_test = "test" in recipe.splits

        def bounds(name: str) -> tuple[int, int]:
            start, end = splits[name]
            first, stop = (
                bisect_left(dates, date.fromisoformat(start)),
                bisect_right(dates, date.fromisoformat(end)),
            )
            if first != stop and stop - first < min_days:
                _reject_fold(f"{name} 配置区间不足 {min_days} 个交易日")
            return first, stop

        train, valid = bounds("train"), bounds("valid")
        test = bounds("test") if has_test else (0, 0)
        if train[0] == train[1] or valid[0] == valid[1]:
            # 日期不匹配时只用日历切分，避免未来标签缺失反向移动训练边界。
            usable = size - 3 * purge
            holdout = max(min_days, round(usable * 0.2))
            test = (size - holdout - purge, size)
            valid = (test[0] - holdout - purge, test[0])
            train = (0, valid[0])
            logger.info("GP 面板未覆盖配置的训练或验证日期，按交易日历比例切分")
        elif test[0] == test[1]:
            if size - valid[1] >= min_days + purge:
                test = (valid[1], size)
            else:
                # 面板止于验证期时，从验证区间尾部预留独立测试期。
                test = ((valid[0] + valid[1]) // 2, valid[1])

        def mature_slice(name: str, rows: tuple[int, int], freeze: int) -> tuple[int, int]:
            start, stop = rows
            stop = min(stop, freeze - purge)
            if stop - start < min_days:
                _reject_fold(f"{name} 在 {freeze=} 前扣除 {purge=} 后不足 {min_days} 天")
            assert_label_maturity(stop - 1, freeze, self.horizon)
            return start, stop

        train = mature_slice("train", train, valid[0])
        valid = mature_slice("valid", valid, test[0])
        test = mature_slice("test", test, size)
        periods = {"train": train, "valid": valid, "test": test}
        effective = {
            name: (str(self.panel.dates[start]), str(self.panel.dates[stop - 1]))
            for name, (start, stop) in periods.items()
        }

        max_active = int(self.panel.mask[slice(*train)].sum(axis=1).max())
        min_names = min(self.cfg.min_names, max(2, max_active))
        labels = self.panel.get_label(self.label_name)

        def active_days(name: str) -> int:
            rows = slice(*periods[name])
            counts = (np.isfinite(labels[rows]) & self.panel.mask[rows]).sum(axis=1)
            days = int(np.count_nonzero(counts >= min_names))
            if days < 2:
                _reject_fold(f"{name} 的 {self.label_name} 有效标签不足两天，{min_names=}")
            return days

        train_days = active_days("train")
        active_days("valid")
        return train, valid, test, effective, min_names, train_days

    def _load_library_train_matrices(self) -> list[np.ndarray]:
        """预加载已入库表达式和 dl_alpha 的训练集矩阵，用于计算冗余惩罚。"""
        if self.registry is None:
            return []
        lib_factors = self.registry.list_factors(
            status="accepted", market=self.market
        ) + self.registry.list_factors(status="active", market=self.market)
        if not lib_factors:
            return []

        from factorlib.core.probe import _load_dl_alpha_matrix

        exprs: list[str] = []
        mats: list[np.ndarray] = []
        s_row, e_row = self.train_slice
        seen_exprs: set[str] = set()

        for f in lib_factors:
            if f.factor_type == "expression":
                if f.canon_expr not in seen_exprs:
                    seen_exprs.add(f.canon_expr)
                    exprs.append(f.canon_expr)
            elif f.materialization_path:
                try:
                    full_mat = _load_dl_alpha_matrix(f.materialization_path, self.panel)
                    mats.append(np.asfortranarray(full_mat[s_row:e_row]))
                except (
                    OSError,
                    EOFError,
                    BadZipFile,
                    ValueError,
                    TypeError,
                    LookupError,
                    RuntimeError,
                    ArithmeticError,
                    FactorLibError,
                ):
                    logger.warning(
                        "跳过无法加载的 GP 基线因子 %s", f.materialization_path, exc_info=True
                    )

        if exprs:
            raw_mats = self.rust_engine.eval_batch_safe(exprs, use_cache=True, canonicalize=False)
            for m in raw_mats:
                if m is not None:
                    arr = np.asfortranarray(np.asarray(m)[s_row:e_row])
                    mats.append(arr)
        return mats

    @property
    def total_unique_evaluated(self) -> int:
        return len(self._fitness_cache)

    def initialize_population(self) -> None:
        """按配置构建多个岛屿并进行强类型 Ramped Half-and-Half 初始化与首代评估。"""
        self.islands.clear()
        n_islands = self.cfg.islands
        base_pop = self.cfg.population // n_islands
        remainder = self.cfg.population % n_islands

        for i in range(n_islands):
            pop_i = base_pop + (1 if i < remainder else 0)
            # 白皮书 9.1 节：各岛采用独立确定性种子 (如 base_seed + 101 + i)
            seed_i = self.cfg.seed + 101 + i
            island = Island(
                island_id=i,
                pop_size=pop_i,
                seed=seed_i,
                hof_capacity=self.cfg.hall_of_fame_size,
            )
            island.initialize(
                pset=self.pset,
                min_depth=self.cfg.limits.init_min_depth,
                max_depth=self.cfg.limits.init_max_depth,
                max_nodes=self.cfg.limits.max_nodes,
            )
            self.islands.append(island)

    def _compute_adjusted_fitness(
        self,
        raw_fitness: float,
        n_nodes: int,
        coverage: float,
        max_abs_corr: float,
    ) -> float:
        """按照白皮书 9.4 节公式计算综合适应度：
        F(expr) = |ICIR_train| - lambda * NodesCount - Penalty_cov - Penalty_corr
        """
        if not math.isfinite(raw_fitness) or coverage < self.cfg.fitness.min_coverage:
            return -10.0

        parsimony_pen = self.cfg.fitness.parsimony_penalty * float(n_nodes)
        corr_pen = (
            self.cfg.fitness.corr_penalty_factor * raw_fitness
            if max_abs_corr > self.cfg.fitness.corr_penalty_threshold
            else 0.0
        )
        return raw_fitness - parsimony_pen - corr_pen

    def evaluate_individuals(self, individuals: Sequence[Individual]) -> int:
        """对一批个体进行批量规范化、Rust 并行求值与综合适应度指派。返回新求值的唯一表达式数。"""
        if not individuals:
            return 0

        # 收集尚未在 _fitness_cache 中评估过的唯一非退化表达式
        pending_by_hash: dict[str, str] = {}
        for ind in individuals:
            if ind.is_degenerate or not ind.canon_hash:
                ind.raw_fitness = 0.0
                ind.adjusted_fitness = -10.0
                ind.evaluated = True
                continue
            if ind.depth > self.cfg.limits.max_depth or ind.n_nodes > self.cfg.limits.max_nodes:
                ind.raw_fitness = 0.0
                ind.adjusted_fitness = -10.0
                ind.evaluated = True
                continue
            if ind.canon_hash not in self._fitness_cache:
                pending_by_hash[ind.canon_hash] = ind.canon_expr

        new_eval_count = len(pending_by_hash)
        if new_eval_count > 0:
            hashes_list = list(pending_by_hash.keys())
            exprs_list = [pending_by_hash[h] for h in hashes_list]
            s_row, e_row = self.train_slice

            batch_res = self.rust_engine.eval_gp_batch(
                exprs_list,
                label_name=self.label_name,
                start_row=s_row,
                end_row=e_row,
                min_names=self.effective_min_names,
                horizon=self.horizon,
                library_factors=self._library_train_mats if self._library_train_mats else None,
                use_cache=True,
            )

            for h_key, res_dict in zip(hashes_list, batch_res, strict=True):
                self._fitness_cache[h_key] = dict(res_dict)

        # 将缓存指标回填至所有个体并计算综合适应度
        train_total_days = max(1, self.train_active_days)
        min_valid_days = max(2, math.floor(train_total_days * self.cfg.fitness.min_coverage))

        for ind in individuals:
            if ind.is_degenerate or not ind.canon_hash:
                continue
            if ind.depth > self.cfg.limits.max_depth or ind.n_nodes > self.cfg.limits.max_nodes:
                continue

            cached = self._fitness_cache.get(ind.canon_hash)
            valid_days = int(cached.get("valid_days", 0)) if cached is not None else 0
            if cached is None or not cached.get("valid", False) or valid_days == 0:
                ind.raw_fitness = 0.0
                ind.adjusted_fitness = -10.0
                ind.evaluated = True
                continue

            ind.ic_mean = float(cached["ic_mean"])
            ind.ic_std = float(cached["ic_std"])
            ind.ic_ir = float(cached["ic_ir"])
            cell_cov = float(cached["coverage"])
            day_cov = float(valid_days) / float(train_total_days)
            ind.coverage = min(cell_cov, day_cov) if valid_days < min_valid_days else cell_cov
            ind.max_lib_corr = float(cached["max_abs_corr"])
            ind.mean_lib_corr = float(cached["mean_abs_corr"])

            raw_metric = abs(ind.ic_ir) if self.cfg.fitness.metric == "ic_ir" else abs(ind.ic_mean)
            if not math.isfinite(raw_metric):
                raw_metric = 0.0

            ind.raw_fitness = raw_metric
            ind.adjusted_fitness = self._compute_adjusted_fitness(
                raw_fitness=raw_metric,
                n_nodes=ind.n_nodes,
                coverage=ind.coverage,
                max_abs_corr=ind.max_lib_corr,
            )
            ind.evaluated = True

        return new_eval_count

    def _collect_all_population(self) -> list[Individual]:
        all_pop: list[Individual] = []
        for isl in self.islands:
            all_pop.extend(isl.population)
        return all_pop

    def _record_generation_stats(
        self,
        gen_idx: int,
        new_eval_count: int,
        migrated_count: int,
        elapsed_ms: float,
    ) -> GenerationStats:
        all_pop = self._collect_all_population()
        for isl in self.islands:
            isl.update_hall_of_fame()
        self.hall_of_fame.update(all_pop)

        valid_inds = [
            ind
            for ind in all_pop
            if not ind.is_degenerate
            and math.isfinite(ind.adjusted_fitness)
            and ind.adjusted_fitness > -5.0
        ]
        if not valid_inds:
            valid_inds = all_pop

        best_ind = max(
            valid_inds,
            key=lambda x: (
                x.adjusted_fitness if math.isfinite(x.adjusted_fitness) else -1e18,
                -x.n_nodes,
            ),
        )
        mean_fit = float(np.mean([x.adjusted_fitness for x in valid_inds])) if valid_inds else -10.0
        mean_nodes = float(np.mean([x.n_nodes for x in all_pop])) if all_pop else 0.0
        mean_depth = float(np.mean([x.depth for x in all_pop])) if all_pop else 0.0
        unique_hashes = len({x.canon_hash for x in all_pop if x.canon_hash})

        stats = GenerationStats(
            generation=gen_idx,
            pop_size=len(all_pop),
            unique_in_pop=unique_hashes,
            new_evaluated=new_eval_count,
            total_unique_evaluated=self.total_unique_evaluated,
            best_fitness=float(best_ind.adjusted_fitness),
            mean_fitness=mean_fit,
            best_ic_ir=float(best_ind.ic_ir),
            best_ic_mean=float(best_ind.ic_mean),
            mean_nodes=mean_nodes,
            mean_depth=mean_depth,
            migrated=migrated_count,
            elapsed_ms=round(elapsed_ms, 2),
            best_expr=best_ind.canon_expr,
        )
        self.history.append(stats)
        if self.tracker is not None:
            self.tracker.log_generation(stats)
        return stats

    def evolve_one_generation(self, gen_idx: int) -> GenerationStats:
        """单代演化：变异交叉 -> 规范化去重 -> 下发 Rust 批求值 -> 适应度指派 -> 环形迁移。"""
        t0 = time.perf_counter()

        if not self.islands:
            self.initialize_population()

        # 第 0 代：直接评估初始种群；后续代：先执行繁衍变异再评估
        if gen_idx > 0:
            for isl in self.islands:
                isl.breed_next_generation(
                    variation=self.variation,
                    tournament_size=self.cfg.tournament_size,
                    elitism=self.cfg.elitism,
                )
            # 批量规范化同步
            for isl in self.islands:
                isl.population = canonicalize_population(
                    isl.population,
                    pset=self.pset,
                    engine=self.rust_engine,
                    sync_tree=True,
                )

        all_pop = self._collect_all_population()
        new_eval_count = self.evaluate_individuals(all_pop)

        # 检查是否触发多岛环形迁移
        migrated_count = 0
        if self.migration_controller.should_migrate(gen_idx, len(self.islands)):
            migrated_count = self.migration_controller.migrate(self.islands)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._record_generation_stats(
            gen_idx=gen_idx,
            new_eval_count=new_eval_count,
            migrated_count=migrated_count,
            elapsed_ms=elapsed_ms,
        )

    def run(
        self,
        run_id: str | None = None,
        register_to_db: bool = True,
    ) -> list[AdmittedFactor]:
        """执行完整多代演化循环，收敛后调用五步准入管线进行筛选与落库。"""
        effective_run_id = run_id or (
            self.tracker.run_id if self.tracker is not None else f"gp_seed_{self.cfg.seed}"
        )
        data_version = str(self.panel.meta.get("panel_version", "v1"))

        if not self.islands:
            self.initialize_population()

        self.history.clear()

        # Gen 0 (初始种群评估) + Gen 1..generations 演化
        for gen_idx in range(self.cfg.generations + 1):
            stats = self.evolve_one_generation(gen_idx)
            if self.tracker is not None and (
                gen_idx == 0 or gen_idx % 5 == 0 or gen_idx == self.cfg.generations
            ):
                self.tracker.update_heartbeat(
                    progress={
                        "stage": "evolve",
                        "generation": gen_idx,
                        "total_generations": self.cfg.generations,
                        "best_ic_ir": stats.best_ic_ir,
                        "best_fitness": stats.best_fitness,
                        "unique_evaluated": stats.total_unique_evaluated,
                    }
                )
            if gen_idx == 0 or gen_idx % 5 == 0 or gen_idx == self.cfg.generations:
                logger.info(
                    "[Gen %02d/%02d] BestFit=%.4f | BestICIR=%+.3f | Unique=%d/%d "
                    "| NewEval=%d | Nodes=%.1f | %.1fms | %s",
                    gen_idx,
                    self.cfg.generations,
                    stats.best_fitness,
                    stats.best_ic_ir,
                    stats.unique_in_pop,
                    stats.pop_size,
                    stats.new_evaluated,
                    stats.mean_nodes,
                    stats.elapsed_ms,
                    stats.best_expr,
                )

        # 合并所有岛屿的名人堂与全局名人堂
        for isl in self.islands:
            self.hall_of_fame.update(list(isl.hall_of_fame))

        candidates = self.hall_of_fame.top_k(self.cfg.admission.top_k_candidates)

        # 执行五步准入管线
        admission_pipe = AdmissionPipeline(
            cfg=self.cfg.admission,
            label_name=self.label_name,
            horizon=self.horizon,
            min_names=self.effective_min_names,
            mode=self.cfg.mode,
            data_version=data_version,
            splits=self.effective_splits,
            market=self.market,
            recipe_id=self.recipe_id,
            register_status=self.register_status,
        )
        corr_slice = (self.train_slice[0], self.valid_slice[1])
        summary = admission_pipe.run(
            candidates=candidates,
            engine=self.rust_engine,
            panel=self.panel,
            valid_slice=self.valid_slice,
            corr_slice=corr_slice,
            registry=self.registry,
            run_id=effective_run_id,
            register_to_db=register_to_db,
        )
        self.last_admission_summary = summary

        if self.tracker is not None:
            self.tracker.save_json(
                "hall_of_fame.json",
                [ind.to_dict() for ind in candidates],
            )
            self.tracker.save_json("admission_summary.json", summary.to_dict())
            self.tracker.finish(status="completed", n_evaluated=self.total_unique_evaluated)

        return summary.admitted
