from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from factorlib.core.io import write_npz_atomic

from .models import (
    VALID_STATUSES,
    FactorMetricsRecord,
    FactorRecord,
    FactorVersionRecord,
    _canonical_json,
    _normalize_market,
)
from .schema import RegistrySchema


class FactorMixin(RegistrySchema):
    def register_factor(
        self,
        factor: FactorRecord,
        run_id: str | None = None,
        upsert: bool = False,
    ) -> int:
        """原子化插入新因子及其全量评估指标，返回 factor_id（按 `(market, canon_hash)` 隔离）。"""
        source_run = run_id or factor.source_run
        now_str = dt.datetime.now(dt.UTC).isoformat()

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, draft_revision FROM factor WHERE market = ? AND canon_hash = ?",
                (factor.market, factor.canon_hash),
            )
            row = cur.fetchone()

            if row is not None:
                if not upsert:
                    raise ValueError(
                        f"因子指纹 '{factor.canon_hash}' (market={factor.market}) "
                        f"已存在于库中 (id={row['id']})"
                    )
                factor_id = int(row["id"])
                next_rev = int(row["draft_revision"] or 1) + 1
                cur.execute(
                    """
                    UPDATE factor
                    SET canon_expr = ?, mode = ?, sign = ?, n_nodes = ?, depth = ?,
                        source = ?, source_run = ?, recipe_id = COALESCE(?, recipe_id),
                        data_version = ?, status = ?, updated_at = ?,
                        name = COALESCE(?, name), factor_type = ?,
                        definition_json = COALESCE(?, definition_json),
                        draft_revision = ?,
                        materialization_path = COALESCE(?, materialization_path)
                    WHERE id = ?
                    """,
                    (
                        factor.canon_expr,
                        factor.mode,
                        factor.sign,
                        factor.n_nodes,
                        factor.depth,
                        factor.source,
                        source_run,
                        factor.recipe_id,
                        factor.data_version,
                        factor.status,
                        now_str,
                        factor.name,
                        factor.factor_type,
                        factor.definition_json,
                        next_rev,
                        factor.materialization_path,
                        factor_id,
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO factor (
                        market, canon_expr, canon_hash, mode, sign, n_nodes, depth,
                        source, source_run, recipe_id, data_version, status, created_at, updated_at,
                        name, factor_type, definition_json, draft_revision, materialization_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        factor.market,
                        factor.canon_expr,
                        factor.canon_hash,
                        factor.mode,
                        factor.sign,
                        factor.n_nodes,
                        factor.depth,
                        factor.source,
                        source_run,
                        factor.recipe_id,
                        factor.data_version,
                        factor.status,
                        factor.created_at or now_str,
                        now_str,
                        factor.name,
                        factor.factor_type,
                        factor.definition_json,
                        factor.draft_revision,
                        factor.materialization_path,
                    ),
                )
                row_id = cur.lastrowid
                if row_id is None:
                    raise sqlite3.DatabaseError("INSERT did not return a row ID")
                factor_id = row_id

            # 插入指标明细
            for m in factor.metrics:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO factor_metrics (
                        factor_id, split, horizon, ic_mean, ic_std, ic_ir, ic_t,
                        ic_win_rate, coverage, turnover, ls_sharpe, ls_annual_ret,
                        ls_max_dd, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        factor_id,
                        m.split,
                        m.horizon,
                        m.ic_mean,
                        m.ic_std,
                        m.ic_ir,
                        m.ic_t,
                        m.ic_win_rate,
                        m.coverage,
                        m.turnover,
                        m.ls_sharpe,
                        m.ls_annual_ret,
                        m.ls_max_dd,
                        m.computed_at or now_str,
                    ),
                )

        return factor_id

    def register_dl_alpha(
        self,
        *,
        name: str,
        market: str,
        matrix: np.ndarray,
        dates: Sequence[Any],
        symbols: Sequence[str],
        recipe_id: str,
        run_id: str | None = None,
        data_version: str = "v1",
        sign: int = 1,
        mode: str = "cs",
        status: str = "candidate",
        postprocess: list[dict[str, Any]] | None = None,
        fold_diagnostics: list[dict[str, Any]] | None = None,
        metrics: Sequence[FactorMetricsRecord] = (),
        model_meta: dict[str, Any] | None = None,
        mat_dir: str | Path | None = None,
    ) -> int:
        """`dl_alpha` 统一物化与入库契约：登记 OOS 矩阵、`.npz` 落盘并锁定初始版本。"""
        norm_market = _normalize_market(market)
        canon_expr = f"dl_alpha({recipe_id}:{name})"
        hash_payload = {
            "kind": "dl_alpha",
            "market": norm_market,
            "recipe_id": recipe_id,
            "name": name,
        }
        canon_hash = hashlib.sha256(_canonical_json(hash_payload).encode("utf-8")).hexdigest()[:16]
        def_payload = {
            "name": name,
            "factor_type": "dl_alpha",
            "market": norm_market,
            "recipe_id": recipe_id,
            "postprocess": postprocess or [],
            "model_meta": model_meta or {},
            "fold_diagnostics": fold_diagnostics or [],
        }

        rec = FactorRecord(
            market=norm_market,
            canon_expr=canon_expr,
            canon_hash=canon_hash,
            mode=mode,
            sign=sign,
            n_nodes=1,
            depth=1,
            source="dl_alpha",
            source_run=run_id,
            recipe_id=recipe_id,
            data_version=data_version,
            status=status,
            name=name,
            factor_type="dl_alpha",
            definition_json=json.dumps(def_payload, ensure_ascii=False, sort_keys=True),
            metrics=list(metrics),
        )
        fid = self.register_factor(rec, run_id=run_id, upsert=True)
        self.materialize_factor(fid, matrix, dates, symbols, mat_dir=mat_dir)
        self.lock_factor_version(
            fid,
            eval_summary={
                "recipe_id": recipe_id,
                "fold_diagnostics": fold_diagnostics or [],
                "model_meta": model_meta or {},
            },
        )
        return fid

    # =========================================================================
    # 草稿管理、因子物化与不可变版本锁定 (Stage 2/4/5)
    # =========================================================================

    def save_draft(
        self,
        definition: Any,
        probe_report: dict[str, Any] | None = None,
        mode: str = "cs",
        sign: int = 1,
        source: str = "manual",
        data_version: str = "v1",
        market: str | None = None,
    ) -> int:
        """创建或更新因子草稿记录 (Stage 2: factor_create / factor_update_draft)。"""
        from factorlib.core.probe import FactorDefinition, probe_factor

        defn = (
            definition
            if isinstance(definition, FactorDefinition)
            else FactorDefinition.from_dict(definition)
            if isinstance(definition, dict)
            else FactorDefinition(name="draft_factor", expression=str(definition))
        )
        rep = probe_report if probe_report is not None else probe_factor(defn)
        if rep["status"] != "ok":
            raise ValueError(f"草稿静态探针校验失败: {rep['errors']}")

        eff_market = _normalize_market(market or getattr(defn, "market", "futures"))
        rec = FactorRecord(
            market=eff_market,
            canon_expr=rep["canon_expr"],
            canon_hash=rep["canon_hash"],
            mode=mode,
            sign=sign,
            n_nodes=int(rep.get("n_nodes", 1)),
            depth=int(rep.get("depth", 1)),
            source="dl_alpha" if defn.factor_type == "dl_alpha" else source,
            recipe_id=getattr(defn, "recipe_id", None),
            data_version=data_version,
            status="candidate",
            name=defn.name,
            factor_type=defn.factor_type,
            definition_json=defn.to_json(),
            materialization_path=getattr(defn, "materialization_path", None),
        )
        return self.register_factor(rec, upsert=True)

    def materialize_factor(
        self,
        factor_id: int,
        factor_matrix: np.ndarray,
        dates: Sequence[Any] | np.ndarray,
        symbols: Sequence[str],
        mat_dir: str | Path | None = None,
    ) -> Path:
        """将计算完成的 `[T x N]` 因子矩阵物化落盘 (`.npz` 压缩格式) 并绑定至注册表记录。"""
        rec = self.get_factor(factor_id, include_metrics=False)
        if rec is None:
            raise ValueError(f"factor_id={factor_id} 不存在")

        base_dir = (
            Path(mat_dir)
            if mat_dir is not None
            else (self.db_path.parent / "materialized" / rec.market)
        )
        out_path = base_dir / f"factor_{factor_id}_{rec.canon_hash}.npz"

        write_npz_atomic(
            out_path,
            matrix=np.asarray(factor_matrix, dtype=np.float64),
            dates=np.array([str(d) for d in dates]),
            symbols=np.array([str(s) for s in symbols]),
        )

        now_str = dt.datetime.now(dt.UTC).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                "UPDATE factor SET materialization_path = ?, updated_at = ? WHERE id = ?",
                (str(out_path), now_str, factor_id),
            )
        return out_path

    def load_materialized_factor(
        self, factor_id: int
    ) -> tuple[np.ndarray, list[str], list[str]] | None:
        """加载已物化落盘的因子矩阵 `(matrix, dates, symbols)`。"""
        rec = self.get_factor(factor_id, include_metrics=False)
        if rec is None or not rec.materialization_path:
            return None
        p = Path(rec.materialization_path)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as data:
            mat = np.asfortranarray(data["matrix"], dtype=np.float64)
            dates = [str(x) for x in data["dates"].tolist()]
            symbols = [str(x) for x in data["symbols"].tolist()]
        return mat, dates, symbols

    def lock_factor_version(
        self,
        factor_id: int,
        probe_report: dict[str, Any] | None = None,
        eval_summary: dict[str, Any] | None = None,
    ) -> FactorVersionRecord:
        """在物化或回测时为当前因子生成不可变版本号快照 (v1, v2, ...)。"""
        rec = self.get_factor(factor_id, include_metrics=False)
        if rec is None:
            raise ValueError(f"factor_id={factor_id} 不存在")

        now_str = dt.datetime.now(dt.UTC).isoformat()
        probe_str = (
            json.dumps(probe_report, ensure_ascii=False) if probe_report is not None else None
        )
        eval_str = (
            json.dumps(eval_summary, ensure_ascii=False) if eval_summary is not None else None
        )

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM factor_version WHERE factor_id = ?",
                (factor_id,),
            )
            next_v = int(cur.fetchone()["max_v"]) + 1
            defn_json = rec.definition_json or json.dumps(
                {"name": rec.name or f"factor_{factor_id}", "expression": rec.canon_expr}
            )
            cur.execute(
                """
                INSERT INTO factor_version (
                    factor_id, version, canon_expr, canon_hash, definition_json,
                    materialization_path, probe_json, eval_summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    factor_id,
                    next_v,
                    rec.canon_expr,
                    rec.canon_hash,
                    defn_json,
                    rec.materialization_path,
                    probe_str,
                    eval_str,
                    now_str,
                ),
            )
        return FactorVersionRecord(
            factor_id=factor_id,
            version=next_v,
            canon_expr=rec.canon_expr,
            canon_hash=rec.canon_hash,
            definition_json=defn_json,
            materialization_path=rec.materialization_path,
            probe_json=probe_str,
            eval_summary_json=eval_str,
            created_at=now_str,
        )

    def list_factor_versions(self, factor_id: int) -> list[FactorVersionRecord]:
        """查询指定因子的全部历史不可变版本快照。"""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM factor_version WHERE factor_id = ? ORDER BY version ASC",
                (factor_id,),
            )
            return [
                FactorVersionRecord(
                    factor_id=int(r["factor_id"]),
                    version=int(r["version"]),
                    canon_expr=r["canon_expr"],
                    canon_hash=r["canon_hash"],
                    definition_json=r["definition_json"],
                    materialization_path=r["materialization_path"],
                    probe_json=r["probe_json"],
                    eval_summary_json=r["eval_summary_json"],
                    created_at=r["created_at"],
                )
                for r in cur.fetchall()
            ]

    def add_metrics(
        self,
        factor_id: int,
        metrics: FactorMetricsRecord | Sequence[FactorMetricsRecord],
    ) -> None:
        """为已有因子补充或刷新评估指标。"""
        metrics_list = [metrics] if isinstance(metrics, FactorMetricsRecord) else list(metrics)

        now_str = dt.datetime.now(dt.UTC).isoformat()
        with self._get_connection() as conn:
            cur = conn.cursor()
            for m in metrics_list:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO factor_metrics (
                        factor_id, split, horizon, ic_mean, ic_std, ic_ir, ic_t,
                        ic_win_rate, coverage, turnover, ls_sharpe, ls_annual_ret,
                        ls_max_dd, computed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        factor_id,
                        m.split,
                        m.horizon,
                        m.ic_mean,
                        m.ic_std,
                        m.ic_ir,
                        m.ic_t,
                        m.ic_win_rate,
                        m.coverage,
                        m.turnover,
                        m.ls_sharpe,
                        m.ls_annual_ret,
                        m.ls_max_dd,
                        m.computed_at or now_str,
                    ),
                )
            conn.execute(
                "UPDATE factor SET updated_at = ? WHERE id = ?",
                (now_str, factor_id),
            )

    def get_factor(self, factor_id: int, include_metrics: bool = True) -> FactorRecord | None:
        """按主键 ID 查询因子详情。"""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM factor WHERE id = ?", (factor_id,))
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_factor(row, conn if include_metrics else None)

    def get_factor_by_hash(
        self,
        canon_hash: str,
        include_metrics: bool = True,
        market: str | None = None,
    ) -> FactorRecord | None:
        """按代数指纹 `canon_hash`（可选按 `market` 隔离）查询因子详情。"""
        with self._get_connection() as conn:
            cur = conn.cursor()
            if market is not None:
                norm_m = _normalize_market(market)
                cur.execute(
                    "SELECT * FROM factor WHERE market = ? AND canon_hash = ?",
                    (norm_m, canon_hash),
                )
            else:
                cur.execute(
                    "SELECT * FROM factor WHERE canon_hash = ? ORDER BY id ASC LIMIT 1",
                    (canon_hash,),
                )
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_factor(row, conn if include_metrics else None)

    def list_factors(
        self,
        status: str | None = None,
        mode: str | None = None,
        source: str | None = None,
        min_icir: float | None = None,
        split: str = "train",
        horizon: int = 5,
        limit: int | None = None,
        market: str | None = None,
        factor_type: str | None = None,
        source_run: str | None = None,
        recipe_id: str | None = None,
    ) -> list[FactorRecord]:
        """按市场、因子类型、来源运行和配方等条件检索因子列表。"""
        conditions = []
        params: list[Any] = []

        if market is not None:
            conditions.append("f.market = ?")
            params.append(_normalize_market(market))
        if status is not None:
            conditions.append("f.status = ?")
            params.append(status)
        if mode is not None:
            conditions.append("f.mode = ?")
            params.append(mode)
        if source is not None:
            conditions.append("f.source = ?")
            params.append(source)
        if factor_type is not None:
            conditions.append("f.factor_type = ?")
            params.append(factor_type)
        if source_run is not None:
            conditions.append("f.source_run = ?")
            params.append(source_run)
        if recipe_id is not None:
            conditions.append("f.recipe_id = ?")
            params.append(recipe_id)

        query = "SELECT DISTINCT f.* FROM factor f"

        if min_icir is not None:
            query += " JOIN factor_metrics m ON f.id = m.factor_id"
            conditions.append("m.split = ?")
            params.append(split)
            conditions.append("m.horizon = ?")
            params.append(horizon)
            conditions.append("ABS(m.ic_ir) >= ?")
            params.append(min_icir)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY f.id ASC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(query, params)
            rows = cur.fetchall()
            return [self._row_to_factor(r, conn) for r in rows]

    def get_accepted_factors(self, market: str | None = None) -> list[FactorRecord]:
        """获取准入合格的因子列表 (status = 'accepted')。"""
        return self.list_factors(status="accepted", market=market)

    def get_active_factors(self, market: str | None = None) -> list[FactorRecord]:
        """获取当前生产回测与 ML 特征池生效的因子列表 (status = 'active')。"""
        return self.list_factors(status="active", market=market)

    def update_factor_status(
        self,
        factor_id: int,
        status: str,
        sign: int | None = None,
    ) -> None:
        """更新因子的生命周期状态与方向。"""
        if status not in VALID_STATUSES:
            raise ValueError(f"无效的状态: {status!r}, 必须在 {VALID_STATUSES} 中")
        now_str = dt.datetime.now(dt.UTC).isoformat()

        with self._get_connection() as conn:
            if sign is not None:
                if sign not in (-1, 1):
                    raise ValueError(f"无效的方向: {sign}")
                conn.execute(
                    "UPDATE factor SET status = ?, sign = ?, updated_at = ? WHERE id = ?",
                    (status, sign, now_str, factor_id),
                )
            else:
                conn.execute(
                    "UPDATE factor SET status = ?, updated_at = ? WHERE id = ?",
                    (status, now_str, factor_id),
                )

    def delete_factor(self, factor_id: int) -> bool:
        """物理删除因子（级联删除 metrics 与 version 明细）。"""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM factor WHERE id = ?", (factor_id,))
            return cur.rowcount > 0

    def _row_to_factor(
        self,
        row: sqlite3.Row,
        conn: sqlite3.Connection | None = None,
    ) -> FactorRecord:
        metrics: list[FactorMetricsRecord] = []
        factor_id = int(row["id"])
        if conn is not None:
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM factor_metrics WHERE factor_id = ? ORDER BY split, horizon",
                (factor_id,),
            )
            for m_row in cur.fetchall():
                metrics.append(
                    FactorMetricsRecord(
                        factor_id=factor_id,
                        split=m_row["split"],
                        horizon=int(m_row["horizon"]),
                        ic_mean=float(m_row["ic_mean"]),
                        ic_std=float(m_row["ic_std"]),
                        ic_ir=float(m_row["ic_ir"]),
                        ic_t=float(m_row["ic_t"]),
                        ic_win_rate=float(m_row["ic_win_rate"]),
                        coverage=float(m_row["coverage"]),
                        turnover=float(m_row["turnover"]),
                        ls_sharpe=float(m_row["ls_sharpe"]),
                        ls_annual_ret=float(m_row["ls_annual_ret"]),
                        ls_max_dd=float(m_row["ls_max_dd"]),
                        computed_at=m_row["computed_at"],
                    )
                )

        row_keys = set(row.keys())
        return FactorRecord(
            id=factor_id,
            market=row["market"] if "market" in row_keys and row["market"] else "futures",
            canon_expr=row["canon_expr"],
            canon_hash=row["canon_hash"],
            mode=row["mode"],
            sign=int(row["sign"]),
            n_nodes=int(row["n_nodes"]),
            depth=int(row["depth"]),
            source=row["source"],
            source_run=row["source_run"],
            recipe_id=row["recipe_id"] if "recipe_id" in row_keys else None,
            data_version=row["data_version"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metrics=metrics,
            name=row["name"] if "name" in row_keys else None,
            factor_type=row["factor_type"]
            if "factor_type" in row_keys and row["factor_type"]
            else "expression",
            definition_json=row["definition_json"] if "definition_json" in row_keys else None,
            draft_revision=int(row["draft_revision"])
            if "draft_revision" in row_keys and row["draft_revision"]
            else 1,
            materialization_path=row["materialization_path"]
            if "materialization_path" in row_keys
            else None,
        )
