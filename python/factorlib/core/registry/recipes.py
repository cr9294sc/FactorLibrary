from __future__ import annotations

import copy
import datetime as dt
import json
import sqlite3
from collections.abc import Sequence
from typing import Any

from .models import (
    FeatureSetRecord,
    ResearchRecipeRecord,
    _canonical_json,
    _normalize_market,
)
from .schema import RegistrySchema


class RecipeMixin(RegistrySchema):
    def save_feature_set(self, fs: FeatureSetRecord, upsert: bool = True) -> int:
        """创建或更新命名特征池记录（按 `(market, name)` 唯一），返回 `feature_set.id`。"""
        now_str = dt.datetime.now(dt.UTC).isoformat()
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, version FROM feature_set WHERE market = ? AND name = ?",
                (fs.market, fs.name),
            )
            row = cur.fetchone()
            op_json = _canonical_json(fs.operators) if fs.operators is not None else None
            win_json = _canonical_json(fs.windows) if fs.windows is not None else None
            const_json = _canonical_json(fs.constants) if fs.constants is not None else None

            if row is not None:
                if not upsert:
                    raise ValueError(
                        f"特征池 '{fs.name}' 已存在于市场 '{fs.market}' 中 (id={row['id']})"
                    )
                fs_id = int(row["id"])
                next_ver = int(row["version"] or 1) + 1
                cur.execute(
                    """
                    UPDATE feature_set
                    SET description = ?, base_fields_json = ?, extensions_json = ?,
                        operators_json = ?, windows_json = ?, constants_json = ?,
                        aux_factor_ids_json = ?, default_postprocess_json = ?,
                        version = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        fs.description,
                        _canonical_json(fs.base_fields),
                        _canonical_json(fs.extensions),
                        op_json,
                        win_json,
                        const_json,
                        _canonical_json(fs.aux_factor_ids),
                        _canonical_json(fs.default_postprocess),
                        next_ver,
                        now_str,
                        fs_id,
                    ),
                )
                return fs_id

            cur.execute(
                """
                INSERT INTO feature_set (
                    market, name, description, base_fields_json, extensions_json,
                    operators_json, windows_json, constants_json,
                    aux_factor_ids_json, default_postprocess_json,
                    version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fs.market,
                    fs.name,
                    fs.description,
                    _canonical_json(fs.base_fields),
                    _canonical_json(fs.extensions),
                    op_json,
                    win_json,
                    const_json,
                    _canonical_json(fs.aux_factor_ids),
                    _canonical_json(fs.default_postprocess),
                    fs.version,
                    fs.created_at or now_str,
                    now_str,
                ),
            )
            row_id = cur.lastrowid
            if row_id is None:
                raise sqlite3.DatabaseError("INSERT did not return a row ID")
            return row_id

    def get_feature_set(self, fs_id: int) -> FeatureSetRecord | None:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM feature_set WHERE id = ?", (fs_id,))
            row = cur.fetchone()
            return self._row_to_feature_set(row) if row is not None else None

    def get_feature_set_by_name(
        self, name: str, market: str = "futures"
    ) -> FeatureSetRecord | None:
        norm_m = _normalize_market(market)
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM feature_set WHERE market = ? AND name = ?",
                (norm_m, name.strip()),
            )
            row = cur.fetchone()
            return self._row_to_feature_set(row) if row is not None else None

    def list_feature_sets(self, market: str | None = None) -> list[FeatureSetRecord]:
        query = "SELECT * FROM feature_set"
        params: list[Any] = []
        if market is not None:
            query += " WHERE market = ?"
            params.append(_normalize_market(market))
        query += " ORDER BY id ASC"
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(query, params)
            return [self._row_to_feature_set(r) for r in cur.fetchall()]

    def delete_feature_set(self, fs_id: int) -> bool:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM feature_set WHERE id = ?", (fs_id,))
            return cur.rowcount > 0

    # =========================================================================
    # 不可变实验配方快照 (ResearchRecipe) 管理
    # =========================================================================

    def create_recipe(
        self,
        recipe: ResearchRecipeRecord | None = None,
        *,
        market: str = "futures",
        kind: str = "gp",
        feature_set: FeatureSetRecord | dict[str, Any] | None = None,
        feature_set_id: int | None = None,
        target_label: str = "y_5",
        splits: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        extensions: Sequence[str] | None = None,
        data_version: str = "v1",
        seed: int = 42,
        name: str = "",
    ) -> ResearchRecipeRecord:
        """创建并冻结不可变实验配方快照（同内容哈希自动幂等复用已有 `recipe_id`）。"""
        if recipe is None:
            fs_snapshot: dict[str, Any]
            resolved_fs_id = feature_set_id
            if isinstance(feature_set, FeatureSetRecord):
                fs_snapshot = feature_set.to_snapshot_dict()
                if resolved_fs_id is None:
                    resolved_fs_id = feature_set.id
            elif isinstance(feature_set, dict):
                fs_snapshot = copy.deepcopy(feature_set)
            elif feature_set_id is not None:
                loaded_fs = self.get_feature_set(feature_set_id)
                if loaded_fs is None:
                    raise ValueError(f"feature_set_id={feature_set_id} 不存在")
                fs_snapshot = loaded_fs.to_snapshot_dict()
                market = loaded_fs.market
            else:
                fs_snapshot = {}

            ext_list = (
                list(extensions)
                if extensions is not None
                else list(fs_snapshot.get("extensions", []))
            )
            recipe = ResearchRecipeRecord(
                market=market,
                kind=kind,
                feature_set=fs_snapshot,
                target_label=target_label,
                splits=splits or {},
                params=params or {},
                extensions=ext_list,
                data_version=data_version,
                seed=seed,
                name=name,
                feature_set_id=resolved_fs_id,
            )

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM research_recipe WHERE recipe_id = ?",
                (recipe.recipe_id,),
            )
            existing = cur.fetchone()
            if existing is not None:
                return self._row_to_recipe(existing)

            cur.execute(
                """
                INSERT INTO research_recipe (
                    recipe_id, content_hash, market, kind, name,
                    feature_set_id, feature_set_json, target_label,
                    splits_json, params_json, extensions_json,
                    data_version, seed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recipe.recipe_id,
                    recipe.content_hash,
                    recipe.market,
                    recipe.kind,
                    recipe.name,
                    recipe.feature_set_id,
                    _canonical_json(recipe.feature_set),
                    recipe.target_label,
                    _canonical_json(recipe.splits),
                    _canonical_json(recipe.params),
                    _canonical_json(recipe.extensions),
                    recipe.data_version,
                    recipe.seed,
                    recipe.created_at,
                ),
            )
        return recipe

    def get_recipe(self, recipe_id: str) -> ResearchRecipeRecord | None:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM research_recipe WHERE recipe_id = ?", (recipe_id,))
            row = cur.fetchone()
            return self._row_to_recipe(row) if row is not None else None

    def list_recipes(
        self,
        market: str | None = None,
        kind: str | None = None,
        limit: int | None = None,
    ) -> list[ResearchRecipeRecord]:
        conditions: list[str] = []
        params: list[Any] = []
        if market is not None:
            conditions.append("market = ?")
            params.append(_normalize_market(market))
        if kind is not None:
            conditions.append("kind = ?")
            params.append(kind.strip().lower())

        query = "SELECT * FROM research_recipe"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(query, params)
            return [self._row_to_recipe(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_feature_set(row: sqlite3.Row) -> FeatureSetRecord:
        op_raw = row["operators_json"]
        win_raw = row["windows_json"]
        const_raw = row["constants_json"]
        return FeatureSetRecord(
            id=int(row["id"]),
            market=row["market"],
            name=row["name"],
            description=row["description"] or "",
            base_fields=json.loads(row["base_fields_json"] or "[]"),
            extensions=json.loads(row["extensions_json"] or "[]"),
            operators=json.loads(op_raw) if op_raw is not None else None,
            windows=json.loads(win_raw) if win_raw is not None else None,
            constants=json.loads(const_raw) if const_raw is not None else None,
            aux_factor_ids=json.loads(row["aux_factor_ids_json"] or "[]"),
            default_postprocess=json.loads(row["default_postprocess_json"] or "[]"),
            version=int(row["version"] or 1),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_recipe(row: sqlite3.Row) -> ResearchRecipeRecord:
        return ResearchRecipeRecord(
            recipe_id=row["recipe_id"],
            content_hash=row["content_hash"],
            market=row["market"],
            kind=row["kind"],
            name=row["name"] or "",
            feature_set_id=row["feature_set_id"],
            feature_set=json.loads(row["feature_set_json"] or "{}"),
            target_label=row["target_label"],
            splits=json.loads(row["splits_json"] or "{}"),
            params=json.loads(row["params_json"] or "{}"),
            extensions=json.loads(row["extensions_json"] or "[]"),
            data_version=row["data_version"],
            seed=int(row["seed"]),
            created_at=row["created_at"],
        )
