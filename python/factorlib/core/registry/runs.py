from __future__ import annotations

import datetime as dt
import sqlite3
from typing import Any

from .models import (
    VALID_RUN_STATUSES,
    ExperimentRunRecord,
    _canonical_json,
    _normalize_market,
)
from .schema import RegistrySchema


class RunMixin(RegistrySchema):
    def record_run(self, run: ExperimentRunRecord) -> None:
        """记录新的实验运行上下文（含 `market`, `recipe_id`, `pid`, `run_dir`）。"""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_run (
                    run_id, market, kind, recipe_id, config_yaml, data_version, git_sha,
                    n_evaluated, started_at, finished_at, status,
                    pid, progress_json, heartbeat_at, run_dir, log_tail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.market,
                    run.kind,
                    run.recipe_id,
                    run.config_yaml,
                    run.data_version,
                    run.git_sha,
                    run.n_evaluated,
                    run.started_at,
                    run.finished_at,
                    run.status,
                    run.pid,
                    run.progress_json,
                    run.heartbeat_at,
                    run.run_dir,
                    run.log_tail,
                ),
            )

    def update_run_heartbeat(
        self,
        run_id: str,
        progress: dict[str, Any] | None = None,
        log_tail: str | None = None,
        pid: int | None = None,
    ) -> None:
        """更新实验运行的进度快照与最新心跳时间。"""
        now_str = dt.datetime.now(dt.UTC).isoformat()
        prog_str = _canonical_json(progress) if progress is not None else None
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE experiment_run
                SET heartbeat_at = ?,
                    progress_json = COALESCE(?, progress_json),
                    log_tail = COALESCE(?, log_tail),
                    pid = COALESCE(?, pid)
                WHERE run_id = ?
                """,
                (now_str, prog_str, log_tail, pid, run_id),
            )

    def finish_run(
        self,
        run_id: str,
        status: str = "completed",
        n_evaluated: int | None = None,
    ) -> None:
        """更新实验运行状态与结束时间。"""
        if status not in VALID_RUN_STATUSES:
            raise ValueError(f"无效的运行状态: {status!r}, 必须在 {VALID_RUN_STATUSES} 中")
        now_str = dt.datetime.now(dt.UTC).isoformat()
        with self._get_connection() as conn:
            if n_evaluated is not None:
                conn.execute(
                    """
                    UPDATE experiment_run
                    SET status = ?, finished_at = ?, heartbeat_at = ?, n_evaluated = ?
                    WHERE run_id = ?
                    """,
                    (status, now_str, now_str, n_evaluated, run_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE experiment_run
                    SET status = ?, finished_at = ?, heartbeat_at = ?
                    WHERE run_id = ?
                    """,
                    (status, now_str, now_str, run_id),
                )

    def get_run(self, run_id: str) -> ExperimentRunRecord | None:
        """获取指定实验运行信息。"""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM experiment_run WHERE run_id = ?", (run_id,))
            row = cur.fetchone()
            return self._row_to_run(row) if row is not None else None

    def list_runs(
        self,
        kind: str | None = None,
        status: str | None = None,
        market: str | None = None,
    ) -> list[ExperimentRunRecord]:
        """查询实验运行列表（支持按 `market`, `kind`, `status` 过滤）。"""
        conditions = []
        params: list[Any] = []
        if market is not None:
            conditions.append("market = ?")
            params.append(_normalize_market(market))
        if kind is not None:
            conditions.append("kind = ?")
            params.append(kind)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)

        query = "SELECT * FROM experiment_run"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY started_at DESC"

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(query, params)
            return [self._row_to_run(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> ExperimentRunRecord:
        keys = set(row.keys())
        return ExperimentRunRecord(
            run_id=row["run_id"],
            kind=row["kind"],
            config_yaml=row["config_yaml"],
            data_version=row["data_version"],
            git_sha=row["git_sha"],
            n_evaluated=row["n_evaluated"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            status=row["status"],
            market=row["market"] if "market" in keys and row["market"] else "futures",
            recipe_id=row["recipe_id"] if "recipe_id" in keys else None,
            pid=row["pid"] if "pid" in keys else None,
            progress_json=row["progress_json"] if "progress_json" in keys else None,
            heartbeat_at=row["heartbeat_at"] if "heartbeat_at" in keys else None,
            run_dir=row["run_dir"] if "run_dir" in keys else None,
            log_tail=row["log_tail"] if "log_tail" in keys else None,
        )
