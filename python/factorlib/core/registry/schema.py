"""SQLite 连接、表结构与单市场旧库迁移。"""

from __future__ import annotations

import datetime as dt
import shutil
import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2


SCHEMA_SQL = """
-- 因子元数据主表（支持多市场隔离与 dl_alpha）
CREATE TABLE IF NOT EXISTS factor (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    market                  TEXT NOT NULL DEFAULT 'futures',
    canon_expr              TEXT NOT NULL,
    canon_hash              TEXT NOT NULL,
    mode                    TEXT NOT NULL CHECK (mode IN ('cs', 'ts')),
    sign                    INTEGER NOT NULL CHECK (sign IN (-1, 1)),
    n_nodes                 INTEGER NOT NULL,
    depth                   INTEGER NOT NULL,
    source                  TEXT NOT NULL CHECK (source IN ('gp', 'manual', 'seed', 'dl_alpha')),
    source_run              TEXT,
    recipe_id               TEXT,
    data_version            TEXT NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'candidate'
                            CHECK (status IN ('candidate', 'accepted', 'active', 'deprecated')),
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    name                    TEXT,
    factor_type             TEXT NOT NULL DEFAULT 'expression'
                            CHECK (factor_type IN ('expression', 'code', 'dl_alpha')),
    definition_json         TEXT,
    draft_revision          INTEGER NOT NULL DEFAULT 1,
    materialization_path    TEXT,
    UNIQUE(market, canon_hash)
);

-- 因子多时段评估指标明细表
CREATE TABLE IF NOT EXISTS factor_metrics (
    factor_id       INTEGER NOT NULL REFERENCES factor(id) ON DELETE CASCADE,
    split           TEXT NOT NULL CHECK (split IN ('train', 'valid', 'test', 'full')),
    horizon         INTEGER NOT NULL,
    ic_mean         REAL NOT NULL,
    ic_std          REAL NOT NULL,
    ic_ir           REAL NOT NULL,
    ic_t            REAL NOT NULL,
    ic_win_rate     REAL NOT NULL,
    coverage        REAL NOT NULL,
    turnover        REAL NOT NULL,
    ls_sharpe       REAL NOT NULL,
    ls_annual_ret   REAL NOT NULL,
    ls_max_dd       REAL NOT NULL,
    computed_at     TEXT NOT NULL,
    PRIMARY KEY (factor_id, split, horizon)
);

-- 因子不可变历史版本锁定表
CREATE TABLE IF NOT EXISTS factor_version (
    factor_id               INTEGER NOT NULL REFERENCES factor(id) ON DELETE CASCADE,
    version                 INTEGER NOT NULL,
    canon_expr              TEXT NOT NULL,
    canon_hash              TEXT NOT NULL,
    definition_json         TEXT NOT NULL,
    materialization_path    TEXT,
    probe_json              TEXT,
    eval_summary_json       TEXT,
    created_at              TEXT NOT NULL,
    PRIMARY KEY (factor_id, version)
);

-- 命名特征池表
CREATE TABLE IF NOT EXISTS feature_set (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    market                  TEXT NOT NULL DEFAULT 'futures',
    name                    TEXT NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    base_fields_json        TEXT NOT NULL DEFAULT '[]',
    extensions_json         TEXT NOT NULL DEFAULT '[]',
    operators_json          TEXT,
    windows_json            TEXT,
    constants_json          TEXT,
    aux_factor_ids_json     TEXT NOT NULL DEFAULT '[]',
    default_postprocess_json TEXT NOT NULL DEFAULT '[]',
    version                 INTEGER NOT NULL DEFAULT 1,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    UNIQUE(market, name)
);

-- 不可变实验配方快照表
CREATE TABLE IF NOT EXISTS research_recipe (
    recipe_id               TEXT PRIMARY KEY,
    content_hash            TEXT NOT NULL,
    market                  TEXT NOT NULL DEFAULT 'futures',
    kind                    TEXT NOT NULL CHECK (kind IN ('gp', 'dl', 'ml', 'backtest')),
    name                    TEXT NOT NULL DEFAULT '',
    feature_set_id          INTEGER,
    feature_set_json        TEXT NOT NULL,
    target_label            TEXT NOT NULL DEFAULT 'y_5',
    splits_json             TEXT NOT NULL DEFAULT '{}',
    params_json             TEXT NOT NULL DEFAULT '{}',
    extensions_json         TEXT NOT NULL DEFAULT '[]',
    data_version            TEXT NOT NULL DEFAULT 'v1',
    seed                    INTEGER NOT NULL DEFAULT 42,
    created_at              TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_research_recipe_immutable_update
BEFORE UPDATE ON research_recipe
BEGIN
    SELECT RAISE(ABORT, 'research_recipe is immutable');
END;

-- 实验运行元数据与心跳追踪表
CREATE TABLE IF NOT EXISTS experiment_run (
    run_id          TEXT PRIMARY KEY,
    market          TEXT NOT NULL DEFAULT 'futures',
    kind            TEXT NOT NULL,
    recipe_id       TEXT,
    config_yaml     TEXT NOT NULL,
    data_version    TEXT NOT NULL,
    git_sha         TEXT NOT NULL,
    n_evaluated     INTEGER DEFAULT 0,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL
                    CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    pid             INTEGER,
    progress_json   TEXT,
    heartbeat_at    TEXT,
    run_dir         TEXT,
    log_tail        TEXT
);

CREATE INDEX IF NOT EXISTS idx_factor_status ON factor(status);
CREATE INDEX IF NOT EXISTS idx_factor_hash ON factor(canon_hash);
CREATE INDEX IF NOT EXISTS idx_factor_market_status ON factor(market, status);
CREATE INDEX IF NOT EXISTS idx_factor_market_hash ON factor(market, canon_hash);
CREATE INDEX IF NOT EXISTS idx_metrics_lookup ON factor_metrics(split, horizon);
CREATE INDEX IF NOT EXISTS idx_feature_set_market ON feature_set(market);
CREATE INDEX IF NOT EXISTS idx_recipe_market_kind ON research_recipe(market, kind);
CREATE INDEX IF NOT EXISTS idx_run_market_status ON experiment_run(market, status);
"""


class RegistrySchema:
    def __init__(self, db_path: str | Path = "data/registry/factors.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def journal_mode(self) -> str:
        """返回当前 SQLite 日志模式（正常应为 `'wal'`）。"""
        with self._get_connection() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row is not None else ""

    def _backup_before_migration(self) -> None:
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            ts = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
            bak_path = Path(f"{self.db_path}.bak.{ts}")
            shutil.copy2(self.db_path, bak_path)

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='factor'")
            has_factor_table = cur.fetchone() is not None

            if has_factor_table:
                cur.execute("PRAGMA table_info(factor)")
                factor_cols = {row["name"] for row in cur.fetchall()}
                cur.execute("PRAGMA table_info(experiment_run)")
                run_cols = {row["name"] for row in cur.fetchall()}

                needs_factor_rebuild = "market" not in factor_cols
                needs_run_rebuild = "market" not in run_cols

                if needs_factor_rebuild or needs_run_rebuild:
                    self._backup_before_migration()

                # 先确保缺失列（供非重建迁移）
                if not needs_factor_rebuild:
                    migrations = [
                        ("name", "ALTER TABLE factor ADD COLUMN name TEXT"),
                        (
                            "factor_type",
                            "ALTER TABLE factor ADD COLUMN factor_type "
                            "TEXT NOT NULL DEFAULT 'expression'",
                        ),
                        ("definition_json", "ALTER TABLE factor ADD COLUMN definition_json TEXT"),
                        (
                            "draft_revision",
                            "ALTER TABLE factor ADD COLUMN draft_revision "
                            "INTEGER NOT NULL DEFAULT 1",
                        ),
                        (
                            "materialization_path",
                            "ALTER TABLE factor ADD COLUMN materialization_path TEXT",
                        ),
                        ("recipe_id", "ALTER TABLE factor ADD COLUMN recipe_id TEXT"),
                    ]
                    for col_name, ddl in migrations:
                        if col_name not in factor_cols:
                            conn.execute(ddl)
                else:
                    # 旧库须重建表才能将唯一约束改为 (market, canon_hash)。
                    conn.execute("PRAGMA foreign_keys = OFF;")
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        conn.execute(
                            """
                            CREATE TABLE factor_new (
                                id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                                market                  TEXT NOT NULL DEFAULT 'futures',
                                canon_expr              TEXT NOT NULL,
                                canon_hash              TEXT NOT NULL,
                                mode                    TEXT NOT NULL CHECK (mode IN ('cs', 'ts')),
                                sign                    INTEGER NOT NULL CHECK (sign IN (-1, 1)),
                                n_nodes                 INTEGER NOT NULL,
                                depth                   INTEGER NOT NULL,
                                source TEXT NOT NULL
                                    CHECK (source IN ('gp', 'manual', 'seed', 'dl_alpha')),
                                source_run              TEXT,
                                recipe_id               TEXT,
                                data_version            TEXT NOT NULL,
                                status                  TEXT NOT NULL DEFAULT 'candidate'
                                    CHECK (status IN (
                                        'candidate', 'accepted', 'active', 'deprecated'
                                    )),
                                created_at              TEXT NOT NULL,
                                updated_at              TEXT NOT NULL,
                                name                    TEXT,
                                factor_type             TEXT NOT NULL DEFAULT 'expression'
                                    CHECK (factor_type IN ('expression', 'code', 'dl_alpha')),
                                definition_json         TEXT,
                                draft_revision          INTEGER NOT NULL DEFAULT 1,
                                materialization_path    TEXT,
                                UNIQUE(market, canon_hash)
                            );
                            """
                        )
                        name_expr = "name" if "name" in factor_cols else "NULL"
                        ftype_expr = (
                            "COALESCE(factor_type, 'expression')"
                            if "factor_type" in factor_cols
                            else "'expression'"
                        )
                        def_expr = "definition_json" if "definition_json" in factor_cols else "NULL"
                        rev_expr = (
                            "COALESCE(draft_revision, 1)"
                            if "draft_revision" in factor_cols
                            else "1"
                        )
                        mat_expr = (
                            "materialization_path"
                            if "materialization_path" in factor_cols
                            else "NULL"
                        )
                        conn.execute(
                            f"""
                            INSERT INTO factor_new (
                                id, market, canon_expr, canon_hash, mode, sign, n_nodes, depth,
                                source, source_run, recipe_id, data_version, status,
                                created_at, updated_at, name, factor_type, definition_json,
                                draft_revision, materialization_path
                            )
                            SELECT
                                id, 'futures', canon_expr, canon_hash, mode, sign, n_nodes, depth,
                                source, source_run, NULL, data_version, status,
                                created_at, updated_at,
                                {name_expr}, {ftype_expr}, {def_expr}, {rev_expr}, {mat_expr}
                            FROM factor;
                            """
                        )
                        conn.execute("DROP TABLE factor;")
                        conn.execute("ALTER TABLE factor_new RENAME TO factor;")
                        conn.commit()
                    except sqlite3.Error as exc:
                        exc.add_note(f"重建 {self.db_path} 的 factor 表失败")
                        conn.rollback()
                        raise
                    finally:
                        conn.execute("PRAGMA foreign_keys = ON;")

                if needs_run_rebuild:
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        conn.execute(
                            """
                            CREATE TABLE experiment_run_new (
                                run_id          TEXT PRIMARY KEY,
                                market          TEXT NOT NULL DEFAULT 'futures',
                                kind            TEXT NOT NULL,
                                recipe_id       TEXT,
                                config_yaml     TEXT NOT NULL,
                                data_version    TEXT NOT NULL,
                                git_sha         TEXT NOT NULL,
                                n_evaluated     INTEGER DEFAULT 0,
                                started_at      TEXT NOT NULL,
                                finished_at     TEXT,
                                status          TEXT NOT NULL CHECK (status IN (
                                    'queued', 'running', 'completed', 'failed', 'cancelled'
                                )),
                                pid             INTEGER,
                                progress_json   TEXT,
                                heartbeat_at    TEXT,
                                run_dir         TEXT,
                                log_tail        TEXT
                            );
                            """
                        )
                        conn.execute(
                            """
                            INSERT INTO experiment_run_new (
                                run_id, market, kind, recipe_id, config_yaml, data_version,
                                git_sha, n_evaluated, started_at, finished_at, status
                            )
                            SELECT
                                run_id, 'futures', kind, NULL, config_yaml, data_version,
                                git_sha, n_evaluated, started_at, finished_at, status
                            FROM experiment_run;
                            """
                        )
                        conn.execute("DROP TABLE experiment_run;")
                        conn.execute("ALTER TABLE experiment_run_new RENAME TO experiment_run;")
                        conn.commit()
                    except sqlite3.Error as exc:
                        exc.add_note(f"重建 {self.db_path} 的 experiment_run 表失败")
                        conn.rollback()
                        raise

            conn.executescript(SCHEMA_SQL)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
