"""因子双模态定义、静态探针 (probe_factor) 与声明式后处理执行管线 (core/probe.py)。

对标 FactorLab MCP 的 Stage 2 (Authoring)、Stage 3 (Static Probe)
与 Stage 4 (Materialization Compute)。
- 支持 `expression` (Rust DSL 向量化表达式) 与 `code` (Python `def compute(context):` 因果沙箱)。
- 支持 12 个声明式后处理算子 (`baseUniMask`, `trdMask`, `dropNewStock`, `MAD`, `winsor`,
  `indNeut`, `riskNeut`, `riskNeutMulti`, `zScore`, `rank`, `decay`, `emadecay`)；
- 静态探针 `probe_factor()` 在不运行全量回测的前提下，静态提取显式与隐式依赖、校验无未来函数、
  推导 4 级预热回看窗口 (`expression_lookback`, `postprocess_lookback`,
  `total_required_lookback`, `warmup_bars`)，
  并精确复现隐式依赖在时序平滑算子 (`decay`/`emadecay`) 下的窗口放大效应。
"""

from __future__ import annotations

import ast as py_ast
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import factorlib_core
import numpy as np

from factorlib.core.catalog import POSTPROCESS_SPECS, RECOMMENDED_POSTPROCESS_PRESETS
from factorlib.core.errors import FactorLibError
from factorlib.core.panel import Panel, compute_limit_mask
from factorlib.core.protocols import require_profile
from factorlib.core.styles import STYLE_DEFINITIONS, STYLE_NAMES
from factorlib.core.variable_aliases import (
    UNMAPPED_MCP_VARIABLES,
    resolve_expression_aliases,
)

VALID_POSTPROCESS_OPS: dict[str, dict[str, Any]] = {
    spec["name"]: spec for spec in POSTPROCESS_SPECS
}
STYLE_LOOKBACK_MAP: dict[str, int] = {s["name"]: int(s["lookback"]) for s in STYLE_DEFINITIONS}


@dataclass
class PostprocessStep:
    """单个声明式后处理步骤规格。"""

    op: str
    param: float | None = None
    window: int | None = None
    field: str | None = None
    fields: list[str] | None = None
    group_by: str | None = None

    def __post_init__(self) -> None:
        if self.op not in VALID_POSTPROCESS_OPS:
            raise ValueError(
                f"未知的后处理算子: {self.op!r}，有效算子为: {sorted(VALID_POSTPROCESS_OPS.keys())}"
            )
        spec = VALID_POSTPROCESS_OPS[self.op]
        defaults = spec.get("default_args", {})
        if self.op == "dropNewStock" and self.window is None:
            self.window = int(defaults.get("window", 60))
        elif self.op in ("MAD", "winsor") and self.param is None:
            self.param = float(defaults.get("param", 3.0 if self.op == "MAD" else 0.025))
        elif self.op == "indNeut" and self.group_by is None:
            self.group_by = str(defaults.get("group_by", "sector"))
        elif self.op == "riskNeut" and self.field is None:
            self.field = str(defaults.get("field", "SIZE"))
        elif self.op == "riskNeutMulti" and not self.fields:
            self.fields = list(defaults.get("fields", ["SIZE", "VOLATILITY", "CARRY"]))
        elif self.op in ("decay", "emadecay") and self.window is None:
            if self.param is not None:
                self.window = int(self.param)
            else:
                self.window = int(defaults.get("window", 5))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": self.op}
        if self.param is not None and self.op in ("MAD", "winsor"):
            d["param"] = float(self.param)
        if self.window is not None and self.op in ("dropNewStock", "decay", "emadecay"):
            d["window"] = int(self.window)
        if self.group_by is not None and self.op == "indNeut":
            d["group_by"] = self.group_by
        if self.field is not None and self.op == "riskNeut":
            d["field"] = self.field
        if self.fields is not None and self.op == "riskNeutMulti":
            d["fields"] = list(self.fields)
        return d

    def canonical_str(self) -> str:
        """生成确定性的后处理步骤签名字符串。"""
        if self.op in ("baseUniMask", "trdMask", "zScore", "rank"):
            return f"{self.op}()"
        if self.op in ("MAD", "winsor"):
            return f"{self.op}({float(self.param or 0.0):.6g})"
        if self.op in ("dropNewStock", "decay", "emadecay"):
            return f"{self.op}({int(self.window or 1)})"
        if self.op == "indNeut":
            return f"indNeut({self.group_by or 'sector'})"
        if self.op == "riskNeut":
            return f"riskNeut({self.field or 'SIZE'})"
        if self.op == "riskNeutMulti":
            f_str = ",".join(self.fields or [])
            return f"riskNeutMulti([{f_str}])"
        return f"{self.op}()"

    @classmethod
    def from_any(cls, item: str | dict[str, Any] | PostprocessStep) -> PostprocessStep:
        if isinstance(item, PostprocessStep):
            return item
        if isinstance(item, dict):
            op = str(item.get("op") or item.get("name") or "")
            return cls(
                op=op,
                param=float(item["param"])
                if "param" in item and item["param"] is not None
                else None,
                window=int(item["window"])
                if "window" in item and item["window"] is not None
                else None,
                field=str(item["field"]) if "field" in item and item["field"] is not None else None,
                fields=list(item["fields"])
                if "fields" in item and item["fields"] is not None
                else None,
                group_by=str(item["group_by"])
                if "group_by" in item and item["group_by"] is not None
                else None,
            )
        if isinstance(item, str):
            s = item.strip()
            if ":" in s:
                op_part, arg_part = s.split(":", 1)
                op_part = op_part.strip()
                arg_part = arg_part.strip()
                if op_part in ("MAD", "winsor"):
                    return cls(op=op_part, param=float(arg_part))
                if op_part in ("dropNewStock", "decay", "emadecay"):
                    return cls(op=op_part, window=int(float(arg_part)))
                if op_part == "indNeut":
                    return cls(op=op_part, group_by=arg_part)
                if op_part == "riskNeut":
                    return cls(op=op_part, field=arg_part)
                if op_part == "riskNeutMulti":
                    fields = [x.strip() for x in arg_part.replace("+", ",").split(",") if x.strip()]
                    return cls(op=op_part, fields=fields)
            return cls(op=s)
        raise TypeError(f"无法解析后处理步骤: {item!r}")


PostprocessSpec = str | Sequence[str | dict[str, Any] | PostprocessStep]


def parse_postprocess_pipeline(
    spec: PostprocessSpec | None,
) -> list[PostprocessStep]:
    """将预设名、JSON 字符串、逗号分隔简写或字典列表统一解析为 PostprocessStep 列表。"""
    if spec is None:
        return []
    if isinstance(spec, str):
        s = spec.strip()
        if not s or s.lower() == "none":
            return []
        if s in RECOMMENDED_POSTPROCESS_PRESETS:
            return [PostprocessStep.from_any(d) for d in RECOMMENDED_POSTPROCESS_PRESETS[s]]
        if s.startswith("["):
            loaded = json.loads(s)
            return [PostprocessStep.from_any(d) for d in loaded]
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return [PostprocessStep.from_any(p) for p in parts]
    return [PostprocessStep.from_any(it) for it in spec]


@dataclass
class FactorDefinition:
    """统一定义 DSL 表达式、Python `compute(context)`、`dl_alpha` 物化因子及其后处理管线。"""

    name: str = "unnamed_factor"
    factor_type: str = "expression"  # "expression" | "code" | "dl_alpha"
    expression: str = ""
    code: str = ""
    postprocess: list[PostprocessStep] = field(default_factory=list)
    description: str = ""
    market: str = "futures"
    recipe_id: str | None = None
    materialization_path: str | None = None

    def __post_init__(self) -> None:
        self.factor_type = self.factor_type.strip().lower()
        if self.factor_type not in ("expression", "code", "dl_alpha"):
            raise ValueError(
                f"factor_type 必须为 'expression'、'code' 或 'dl_alpha', 收到: {self.factor_type!r}"
            )
        self.market = str(self.market).strip().lower() or "futures"
        self.postprocess = parse_postprocess_pipeline(self.postprocess)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "factor_type": self.factor_type,
            "expression": self.expression,
            "code": self.code,
            "postprocess": [s.to_dict() for s in self.postprocess],
            "description": self.description,
            "market": self.market,
        }
        if self.recipe_id is not None:
            out["recipe_id"] = self.recipe_id
        if self.materialization_path is not None:
            out["materialization_path"] = self.materialization_path
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactorDefinition:
        f_type = str(data.get("factor_type") or ("code" if data.get("code") else "expression"))
        return cls(
            name=str(data.get("name", "unnamed_factor")),
            factor_type=f_type,
            expression=str(data.get("expression") or data.get("expr") or ""),
            code=str(data.get("code") or ""),
            postprocess=parse_postprocess_pipeline(data.get("postprocess")),
            description=str(data.get("description") or ""),
            market=str(data.get("market") or "futures"),
            recipe_id=str(data["recipe_id"]) if data.get("recipe_id") is not None else None,
            materialization_path=(
                str(data["materialization_path"])
                if data.get("materialization_path") is not None
                else None
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> FactorDefinition:
        p = Path(path)
        content = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".py":
            return cls(
                name=p.stem,
                factor_type="code",
                code=content,
            )
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(content)
            return cls.from_dict(data)
        data = json.loads(content)
        return cls.from_dict(data)


# ==============================================================================
# Stage 3: 静态探针 (probe_factor)
# ==============================================================================


_PROBE_ERRORS = (
    SyntaxError,
    NameError,
    AttributeError,
    TypeError,
    ValueError,
    LookupError,
    ArithmeticError,
    RuntimeError,
    ImportError,
    OSError,
    FactorLibError,
)


def _extract_python_code_dependencies(code: str) -> tuple[list[tuple[str, int]], list[str]]:
    """通过 AST 检查 `compute(context)` 的安全性与 `context.history(field, window)` 调用。"""
    errors: list[str] = []
    field_windows: dict[str, int] = {}

    try:
        tree = py_ast.parse(code)
    except SyntaxError as exc:
        return [], [f"Python 语法错误 (line {exc.lineno}): {type(exc).__name__}: {exc.msg}"]

    forbidden_io_attrs = {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "fromfile",
        "tofile",
        "loadtxt",
        "genfromtxt",
        "savetxt",
        "memmap",
        "ctypeslib",
        "DataSource",
    }

    has_compute = False
    for node in py_ast.walk(tree):
        if isinstance(node, py_ast.FunctionDef) and node.name == "compute":
            has_compute = True
            if len(node.args.args) < 1:
                errors.append("函数 `def compute(context):` 必须接受至少 1 个参数 `context`")
        # 阻断危险系统调用与沙箱逃逸 (P0-08)
        if isinstance(node, (py_ast.Import, py_ast.ImportFrom)):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in {"numpy", "np", "math"}:
                    errors.append(f"因子沙箱禁止导入外部模块: {alias.name!r} (仅允许 numpy / math)")
        if isinstance(node, py_ast.Attribute):
            if node.attr.startswith("_"):
                errors.append(f"因子沙箱禁止访问私有或双下划线属性: {node.attr!r}")
            elif node.attr in forbidden_io_attrs:
                errors.append(f"因子沙箱禁止访问文件或内存 I/O 接口: {node.attr!r}")
        if isinstance(node, py_ast.Name) and node.id.startswith("__"):
            errors.append(f"因子沙箱禁止引用双下划线内置名称: {node.id!r}")
        if (
            isinstance(node, py_ast.Call)
            and isinstance(node.func, py_ast.Attribute)
            and node.func.attr == "history"
            and len(node.args) >= 1
        ):
            arg0 = node.args[0]
            f_name = (
                arg0.value
                if isinstance(arg0, py_ast.Constant) and isinstance(arg0.value, str)
                else None
            )
            win = 1
            if len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, py_ast.Constant) and isinstance(arg1.value, (int, float)):
                    win = int(arg1.value)
            for kw in node.keywords:
                if kw.arg == "window" and isinstance(kw.value, py_ast.Constant):
                    value = kw.value.value
                    if not isinstance(value, (int, float, str, bytes)):
                        raise TypeError(f"invalid window constant: {value!r}")
                    win = int(value)
            if win <= 0:
                errors.append(f"context.history 窗口参数必须 > 0, 收到: {win}")
            if f_name:
                field_windows[f_name] = max(field_windows.get(f_name, 0), max(1, win))

    if not has_compute:
        errors.append("Python 因子代码必须定义入口函数 `def compute(context):`")

    return sorted(field_windows.items()), errors


def probe_factor(
    definition: FactorDefinition | dict[str, Any] | str,
    panel: Panel | None = None,
    available_fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """静态探针：校验因子语法、提取显式与隐式依赖、计算 4 级预热回看窗口与代数指纹。

    严格遵循 FactorLab Schema v1 探针输出格式，并在毫秒级内完成零样本接触校验。
    """
    if isinstance(definition, str):
        defn = FactorDefinition(name="inline_expr", factor_type="expression", expression=definition)
    elif isinstance(definition, dict):
        defn = FactorDefinition.from_dict(definition)
    else:
        defn = definition

    # 汇总可用字段集合
    caps = (
        panel.meta.get("capabilities")
        if (panel is not None and isinstance(panel.meta, dict))
        else None
    )
    has_listed_days = not (isinstance(caps, dict) and caps.get("has_listed_days") is False)
    known_fields: set[str] = set()
    if panel is not None:
        known_fields.update(panel.fields.keys())
    if available_fields is not None:
        known_fields.update(available_fields)
    if not known_fields:
        from factorlib.core.catalog import FactorCatalog

        cat = FactorCatalog()
        known_fields.update(v["name"] for v in cat.variables)
    known_fields.update({"in_universe_mask", "limit_mask", "sector"})
    if has_listed_days:
        known_fields.add("listed_days")
    known_fields.update(STYLE_NAMES)
    if panel is not None and any(k.startswith("barra_") for k in panel.fields):
        known_fields.update(
            {
                "BETA",
                "BTOP",
                "EARNYILD",
                "GROWTH",
                "LEVERAGE",
                "LIQUIDTY",
                "LIQUIDITY",
                "MOMENTUM",
                "RESVOL",
                "SIZE",
                "SIZENL",
            }
        )

    errors: list[str] = []
    stage_warnings: list[str] = []
    expr_warnings: list[str] = []
    explicit_vars: list[dict[str, Any]] = []
    used_functions: list[str] = []
    expr_lookback = 1
    base_canon_expr = ""
    base_canon_hash = ""
    n_nodes = 1
    depth = 1

    # 0. FactorLab MCP 变量别名归一（在静态检查与规范化之前完成，
    #    确保 canon_expr 全程使用真实字段名，下游 ML/DL/回测无需二次解析）
    alias_report: dict[str, Any] | None = None
    if defn.factor_type == "expression" and defn.expression.strip():
        alias_fields = set(panel.fields.keys()) if panel is not None else known_fields
        resolved_expr, alias_rep = resolve_expression_aliases(defn.expression, alias_fields)
        alias_report = alias_rep.to_dict()
        if resolved_expr != defn.expression:
            defn.expression = resolved_expr
            stage_warnings.append(
                "变量别名归一: " + ", ".join(f"{k}->{v}" for k, v in alias_rep.applied.items())
            )
        for token in alias_rep.unmapped_used:
            stage_warnings.append(
                f"变量 {token!r} 无本地面板等价字段: {UNMAPPED_MCP_VARIABLES.get(token, '')}"
            )

    # 1. 解析主因子表达式或 Python 代码
    if defn.factor_type == "expression":
        if not defn.expression.strip():
            errors.append("DSL 表达式不能为空")
        else:
            try:
                v_info = factorlib_core.check_expr(defn.expression, sorted(known_fields))
                if v_info["valid"] is False:
                    errors.append(str(v_info.get("error", "DSL 表达式静态检查未通过")))
                else:
                    base_canon_expr = str(v_info["canon_expr"])
                    base_canon_hash = str(v_info["canon_hash"])
                    n_nodes = int(v_info["n_nodes"])
                    depth = int(v_info["depth"])
                    expr_lookback = max(1, int(v_info.get("lookback", 1)))
                    used_functions = list(v_info.get("operators", []))
                    expr_warnings.extend(str(w) for w in v_info.get("warnings", []))
                    fw_raw = v_info.get("field_windows", {})
                    fw_items = fw_raw.items() if isinstance(fw_raw, dict) else fw_raw
                    for f_name, f_win in sorted(fw_items):
                        explicit_vars.append({"name": str(f_name), "window": int(f_win)})
            except _PROBE_ERRORS as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
    elif defn.factor_type == "code":
        try:
            fw_list, code_errs = _extract_python_code_dependencies(defn.code)
        except _PROBE_ERRORS as exc:
            fw_list, code_errs = [], [f"{type(exc).__name__}: {exc}"]
        errors.extend(code_errs)
        for f_name, f_win in fw_list:
            if f_name not in known_fields:
                errors.append(f"未知的面板字段依赖: {f_name!r}")
            explicit_vars.append({"name": f_name, "window": int(f_win)})
            expr_lookback = max(expr_lookback, int(f_win))
        normalized_code = "\n".join(
            line.rstrip() for line in defn.code.strip().splitlines() if line.strip()
        )
        base_canon_expr = (
            f"py_compute({hashlib.sha256(normalized_code.encode('utf-8')).hexdigest()[:12]})"
        )
        base_canon_hash = hashlib.sha256(normalized_code.encode("utf-8")).hexdigest()[:16]
        n_nodes = max(1, len(normalized_code.splitlines()))
        depth = 2
    else:
        # dl_alpha 契约：基于已物化的纯样本外 (T, N) 矩阵进行相同后处理与准入评估
        if not defn.recipe_id and not defn.materialization_path:
            errors.append("dl_alpha 因子必须关联 `recipe_id` 或 `materialization_path`")
        if defn.materialization_path and not Path(defn.materialization_path).exists():
            errors.append(f"dl_alpha 物化矩阵文件不存在: {defn.materialization_path}")
        dl_key = f"{defn.market}:{defn.recipe_id or ''}:{defn.name}"
        base_canon_expr = f"dl_alpha({defn.recipe_id or defn.name})"
        base_canon_hash = hashlib.sha256(dl_key.encode("utf-8")).hexdigest()[:16]
        n_nodes = 1
        depth = 1

    # 2. 分析后处理管线：阶段顺序检查、时序平滑回看窗口与隐式依赖窗口放大
    prev_stage = 0
    for idx, step in enumerate(defn.postprocess):
        spec = VALID_POSTPROCESS_OPS[step.op]
        st_order = int(spec["stage_order"])
        if st_order < prev_stage:
            stage_warnings.append(
                f"后处理步骤 #{idx + 1} `{step.op}` (阶段 {st_order}) 位于阶段 {prev_stage} 之后，"
                "推荐顺序为: mask(1) -> outlier(2) -> neutralize(3) -> normalize(4) -> smooth(5)"
            )
        prev_stage = max(prev_stage, st_order)

    # 逆向扫描后处理链，计算每个步骤之后的累积平滑窗口放大增量
    n_steps = len(defn.postprocess)
    downstream_smooth_extra: list[int] = [0] * n_steps
    acc_smooth = 0
    for i in range(n_steps - 1, -1, -1):
        downstream_smooth_extra[i] = acc_smooth
        step = defn.postprocess[i]
        if step.op in ("decay", "emadecay"):
            w = max(1, int(step.window or 1))
            acc_smooth += max(0, w - 1)

    postprocess_lookback = 1 + acc_smooth if acc_smooth > 0 else 0

    postprocess_vars: list[dict[str, Any]] = []
    max_style_extra = 0
    for i, step in enumerate(defn.postprocess):
        amp_extra = downstream_smooth_extra[i]
        if step.op == "baseUniMask":
            postprocess_vars.append(
                {
                    "name": "in_universe_mask",
                    "window": 1 + amp_extra,
                    "source_op": "baseUniMask",
                }
            )
        elif step.op == "trdMask":
            postprocess_vars.append(
                {
                    "name": "limit_mask",
                    "window": 1 + amp_extra,
                    "source_op": "trdMask",
                }
            )
        elif step.op == "dropNewStock":
            if not has_listed_days:
                ds_name = (
                    caps.get("dataset_id", "当前数据集") if isinstance(caps, dict) else "当前数据集"
                )
                errors.append(
                    f"数据集 {ds_name!r} 缺少上市天数字段，不支持 'dropNewStock' 算子"
                    "（建议在 rq 域求值后通过 SignalBridge 桥接）"
                )
            postprocess_vars.append(
                {
                    "name": "listed_days",
                    "window": 1 + amp_extra,
                    "source_op": "dropNewStock",
                }
            )
        elif step.op == "indNeut":
            g_col = step.group_by or "sector"
            postprocess_vars.append(
                {
                    "name": g_col,
                    "window": 1 + amp_extra,
                    "source_op": "indNeut",
                }
            )
        elif step.op == "riskNeut":
            r_field = step.field or "SIZE"
            if r_field not in known_fields:
                errors.append(f"riskNeut 引用了未知的风险/风格变量: {r_field!r}")
            style_lb = STYLE_LOOKBACK_MAP.get(r_field, 1)
            max_style_extra = max(max_style_extra, style_lb + amp_extra)
            postprocess_vars.append(
                {
                    "name": r_field,
                    "window": style_lb + amp_extra,
                    "source_op": "riskNeut",
                }
            )
        elif step.op == "riskNeutMulti":
            for r_field in step.fields or []:
                if r_field not in known_fields:
                    errors.append(f"riskNeutMulti 引用了未知的风险/风格变量: {r_field!r}")
                style_lb = STYLE_LOOKBACK_MAP.get(r_field, 1)
                max_style_extra = max(max_style_extra, style_lb + amp_extra)
                postprocess_vars.append(
                    {
                        "name": r_field,
                        "window": style_lb + amp_extra,
                        "source_op": "riskNeutMulti",
                    }
                )

    # 3. 合成完整 canon_expr 与 canon_hash
    if defn.postprocess:
        pp_chain_str = " |> ".join(s.canonical_str() for s in defn.postprocess)
        full_canon_expr = f"{base_canon_expr} |> {pp_chain_str}"
        full_canon_hash = hashlib.sha256(full_canon_expr.encode("utf-8")).hexdigest()[:16]
    else:
        full_canon_expr = base_canon_expr
        full_canon_hash = base_canon_hash

    total_required_lookback = max(expr_lookback + acc_smooth, max_style_extra)
    warmup_bars = max(0, total_required_lookback - 1)

    return {
        "schema_version": "v1",
        "status": "ok" if not errors else "error",
        "name": defn.name,
        "factor_type": defn.factor_type,
        "canon_expr": full_canon_expr,
        "canon_hash": full_canon_hash,
        "variable_alias_report": alias_report,
        "n_nodes": n_nodes,
        "depth": depth,
        "dependencies": {
            "variables": explicit_vars,
            "functions": used_functions,
        },
        "postprocess_dependencies": {
            "variables": postprocess_vars,
            "steps": [s.to_dict() for s in defn.postprocess],
        },
        "execution_requirements": {
            "expression_lookback": int(expr_lookback),
            "postprocess_lookback": int(postprocess_lookback),
            "total_required_lookback": int(total_required_lookback),
            "warmup_bars": int(warmup_bars),
        },
        "stage_order_warnings": stage_warnings,
        "warnings": expr_warnings,
        "errors": errors,
    }


# ==============================================================================
# Stage 4: 因子双模态求值与声明式后处理执行 (evaluate_factor_definition)
# ==============================================================================


class PythonFactorContext:
    """严格因果的 Python 自定义因子运行时上下文 (`def compute(context):`)。

    在每个交易日截面步 `t` 上，`context.history(field, window)` 仅能读取 `[max(0, t-window+1) .. t]`
    的历史切片。不足 `window` 行时顶部填充 NaN，保持 `(window, N)` 形状，
    从物理内存视图上阻断未来数据访问。
    """

    __slots__ = ("_dates", "_history_fn", "_n_symbols", "_symbols", "_t")

    def __init__(
        self,
        fields: dict[str, np.ndarray],
        dates: Sequence[Any] | np.ndarray,
        symbols: Sequence[str],
        current_t: int,
    ) -> None:
        self._dates = dates
        self._symbols = list(symbols)
        self._t = int(current_t)
        self._n_symbols = len(self._symbols)

        # P0-08: 通过闭包隔离底层全量 fields 引用，不在实例属性上暴露原字典，彻底阻断未来行读取
        t_idx = self._t
        n_sym = self._n_symbols

        def _fetch_history(field_name: str, window: int = 1) -> np.ndarray:
            if window <= 0:
                raise ValueError(f"history window 必须为正整数, 收到: {window}")
            if field_name not in fields:
                raise KeyError(f"面板中不存在字段: {field_name!r}")

            mat = fields[field_name]
            end_idx = t_idx + 1
            start_idx = max(0, end_idx - window)
            avail = mat[start_idx:end_idx, :]

            if avail.shape[0] < window:
                pad_rows = window - avail.shape[0]
                out = np.full((window, n_sym), np.nan, dtype=np.float64)
                out[pad_rows:, :] = avail
            else:
                out = avail.copy()

            out.flags.writeable = False
            return out

        self._history_fn = _fetch_history

    @property
    def t(self) -> int:
        return self._t

    @property
    def current_date(self) -> str:
        return str(self._dates[self._t])

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def history(self, field_name: str, window: int = 1) -> np.ndarray:
        """返回截至交易日 t 的 `window` 日历史切片，形状为 `(window, N)`，只读。"""
        return self._history_fn(field_name, window)


def _execute_python_factor(code: str, panel: Panel) -> np.ndarray:
    """在因果沙箱中按时间步执行 `def compute(context):` 并组装 `(T, N)` 因子矩阵。"""
    import math

    _, ast_errors = _extract_python_code_dependencies(code)
    if ast_errors:
        raise ValueError(f"Python 因子未通过静态沙箱安全检查: {'; '.join(ast_errors)}")

    safe_globals: dict[str, Any] = {
        "__builtins__": {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "pow": pow,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "ValueError": ValueError,
            "KeyError": KeyError,
        },
        "np": np,
        "numpy": np,
        "math": math,
    }
    local_ns: dict[str, Any] = {}
    exec(compile(code, "<factor_code>", "exec"), safe_globals, local_ns)

    compute_fn = local_ns.get("compute") or safe_globals.get("compute")
    if not callable(compute_fn):
        raise ValueError("Python 因子代码未定义可调用的 `def compute(context):` 函数")

    T, N = panel.shape
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")

    for t in range(T):
        ctx = PythonFactorContext(panel.fields, panel.dates, panel.symbols, current_t=t)
        row_val = compute_fn(ctx)
        if row_val is None:
            continue
        arr = np.asarray(row_val, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (1, N):
            arr = arr[0]
        if arr.shape != (N,):
            raise ValueError(
                f"`compute(context)` 在 t={t} 必须返回长度为 N={N} 的一维截面向量，"
                f"实际形状: {arr.shape}"
            )
        out[t, :] = arr

    return out


def _resolve_implicit_field(
    field_name: str,
    panel: Panel,
    styles_cache: dict[str, np.ndarray] | None,
    profile: Any | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
    """解析后处理隐式依赖矩阵（支持面板字段、隐式掩码与市场风格因子）。"""
    T, N = panel.shape
    if field_name in panel.fields:
        return np.asfortranarray(panel.fields[field_name], dtype=np.float64), styles_cache

    if field_name == "in_universe_mask":
        mask_arr = np.where(panel.valid_mask, 1.0, np.nan)
        return np.asfortranarray(mask_arr, dtype=np.float64), styles_cache

    if field_name == "limit_mask":
        return (
            compute_limit_mask(panel.valid_mask, aux_fields=panel.aux_fields, fields=panel.fields),
            styles_cache,
        )

    if field_name == "listed_days":
        # 若合成测试面板无 listed_days，默认视为已过上市期 (999.0)
        return np.asfortranarray(np.full((T, N), 999.0, dtype=np.float64)), styles_cache

    if field_name == "sector":
        # 若合成测试面板无 sector，默认赋同一板块编码 1.0
        return np.asfortranarray(np.ones((T, N), dtype=np.float64)), styles_cache

    _extra_stock_styles = {
        "BETA",
        "BTOP",
        "EARNYILD",
        "GROWTH",
        "LEVERAGE",
        "LIQUIDTY",
        "LIQUIDITY",
        "RESVOL",
        "SIZENL",
    }
    if (
        field_name in STYLE_NAMES
        or field_name in _extra_stock_styles
        or (styles_cache is not None and field_name in styles_cache)
    ):
        if styles_cache is None:
            styles_cache = require_profile(profile).style_factors(panel)
        if styles_cache is not None and field_name in styles_cache:
            return np.asfortranarray(styles_cache[field_name], dtype=np.float64), styles_cache

    raise KeyError(f"无法解析后处理依赖字段或风格因子: {field_name!r}")


def apply_postprocess_pipeline(
    raw_factor: np.ndarray,
    steps: PostprocessSpec | None,
    panel: Panel,
    profile: Any | None = None,
) -> np.ndarray:
    """在 Rust 内核中按序执行声明式后处理算子链。"""
    parsed_steps = parse_postprocess_pipeline(steps)
    if not parsed_steps:
        return np.asfortranarray(raw_factor, dtype=np.float64)

    curr = np.asfortranarray(raw_factor, dtype=np.float64)
    # 累积有效掩码：默认继承面板 valid_mask，并在 Stage 1 掩码算子执行时同步收缩；
    # 在 decay/emadecay 平滑后重施该掩码，避免退市/不在池/停牌窗口内渗出历史衰减残值。
    active_mask = np.asfortranarray(panel.valid_mask, dtype=bool)
    styles_cache: dict[str, np.ndarray] | None = None

    for step in parsed_steps:
        op = step.op
        if op == "baseUniMask":
            mask_mat, styles_cache = _resolve_implicit_field(
                "in_universe_mask", panel, styles_cache, profile=profile
            )
            active_mask &= np.isfinite(mask_mat) & (mask_mat > 0.0)
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("baseUniMask", curr, x2=mask_mat)
            )
        elif op == "trdMask":
            mask_mat, styles_cache = _resolve_implicit_field(
                "limit_mask", panel, styles_cache, profile=profile
            )
            active_mask &= np.isfinite(mask_mat) & (mask_mat > 0.0)
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("trdMask", curr, x2=mask_mat)
            )
        elif op == "dropNewStock":
            min_days = float(step.window or 60)
            ld_mat, styles_cache = _resolve_implicit_field(
                "listed_days", panel, styles_cache, profile=profile
            )
            active_mask &= np.isfinite(ld_mat) & (ld_mat >= min_days)
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("dropNewStock", curr, x2=ld_mat, param=min_days)
            )
        elif op in ("MAD", "winsor"):
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op(op, curr, param=float(step.param or 3.0))
            )
        elif op == "indNeut":
            grp_col = step.group_by or "sector"
            grp_mat, styles_cache = _resolve_implicit_field(
                grp_col, panel, styles_cache, profile=profile
            )
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("indNeut", curr, x2=grp_mat)
            )
        elif op == "riskNeut":
            r_col = step.field or "SIZE"
            r_mat, styles_cache = _resolve_implicit_field(
                r_col, panel, styles_cache, profile=profile
            )
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("riskNeut", curr, x2=r_mat)
            )
        elif op == "riskNeutMulti":
            exp_list: list[np.ndarray] = []
            for r_col in step.fields or ["SIZE", "VOLATILITY", "CARRY"]:
                r_mat, styles_cache = _resolve_implicit_field(
                    r_col, panel, styles_cache, profile=profile
                )
                exp_list.append(r_mat)
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op("riskNeutMulti", curr, exposures=exp_list)
            )
        elif op in ("zScore", "rank"):
            curr = np.asfortranarray(factorlib_core.apply_postprocess_op(op, curr))
        elif op in ("decay", "emadecay"):
            curr = np.asfortranarray(
                factorlib_core.apply_postprocess_op(op, curr, param=float(step.window or 5))
            )
            curr = np.asfortranarray(np.where(active_mask, curr, np.nan), dtype=np.float64)
        else:
            raise ValueError(f"不支持的后处理算子: {op!r}")

    return curr


def _load_dl_alpha_matrix(mat_path: str | Path, panel: Panel) -> np.ndarray:
    """从 `.npz` 物化文件加载 `dl_alpha` 原始样本外矩阵并严格对齐到当前 `Panel` 坐标轴。"""
    p = Path(mat_path)
    if not p.exists():
        raise FileNotFoundError(f"dl_alpha 物化文件不存在: {p}")
    with np.load(p, allow_pickle=False) as data:
        src_mat = np.asarray(data["matrix"], dtype=np.float64)
        src_dates = [str(d)[:10] for d in data["dates"].tolist()]
        src_syms = [str(s) for s in data["symbols"].tolist()]

    T, N = panel.shape
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")
    p_date_map = {str(d)[:10]: i for i, d in enumerate(panel.dates)}
    p_sym_map = {str(s): j for j, s in enumerate(panel.symbols)}

    row_pairs = [(i, p_date_map[d]) for i, d in enumerate(src_dates) if d in p_date_map]
    col_pairs = [(j, p_sym_map[s]) for j, s in enumerate(src_syms) if s in p_sym_map]
    if row_pairs and col_pairs:
        src_r = np.array([rp[0] for rp in row_pairs], dtype=np.int32)
        dst_r = np.array([rp[1] for rp in row_pairs], dtype=np.int32)
        src_c = np.array([cp[0] for cp in col_pairs], dtype=np.int32)
        dst_c = np.array([cp[1] for cp in col_pairs], dtype=np.int32)
        out[np.ix_(dst_r, dst_c)] = src_mat[np.ix_(src_r, src_c)]
    return out


def evaluate_factor_definition(
    definition: FactorDefinition | dict[str, Any] | str,
    panel: Panel,
    engine: factorlib_core.Engine | None = None,
    profile: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """执行静态探针校验、主因子求值与声明式后处理管线，返回 `(factor_matrix, probe_report)`。"""
    if isinstance(definition, str):
        defn = FactorDefinition(name="inline_expr", factor_type="expression", expression=definition)
    elif isinstance(definition, dict):
        defn = FactorDefinition.from_dict(definition)
    else:
        defn = definition

    probe_rep = probe_factor(defn, panel=panel)
    if probe_rep["status"] != "ok":
        err_msg = "; ".join(probe_rep["errors"])
        raise ValueError(f"因子静态探针校验未通过 ({defn.name}): {err_msg}")

    if defn.factor_type == "expression":
        rust_engine = engine if engine is not None else panel.to_rust_engine()
        raw_mat = np.asfortranarray(rust_engine.eval(defn.expression), dtype=np.float64)
    elif defn.factor_type == "code":
        raw_mat = _execute_python_factor(defn.code, panel)
    else:
        if not defn.materialization_path:
            raise ValueError(f"dl_alpha 因子 ({defn.name}) 缺少 materialization_path，无法加载求值")
        raw_mat = _load_dl_alpha_matrix(defn.materialization_path, panel)

    final_mat = apply_postprocess_pipeline(raw_mat, defn.postprocess, panel, profile=profile)
    return final_mat, probe_rep
