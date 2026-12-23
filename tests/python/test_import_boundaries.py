"""核心层依赖边界和市场注册表保护。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

CORE_DIR = Path(__file__).resolve().parents[2] / "python" / "factorlib" / "core"


def _collect_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[str] = []
    loaders = {"import_module", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            found.append(mod)
            for alias in node.names:
                found.append(mod + ("." if node.module else "") + alias.name)
                if alias.name in loaders and alias.asname:
                    loaders.add(alias.asname)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in loaders:
            target = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            )
            assert isinstance(target, ast.Constant) and isinstance(target.value, str), (
                f"{py_file}:{node.lineno} 无法核验动态导入目标"
            )
            found.append(target.value)
    return found


def test_core_never_imports_markets() -> None:
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files
    violations: list[str] = []
    for path in py_files:
        for mod in _collect_imports(path):
            absolute = mod == "factorlib.markets" or mod.startswith("factorlib.markets.")
            relative = mod.startswith(".") and mod.lstrip(".").split(".")[0] == "markets"
            if absolute or relative:
                violations.append(f"{path.relative_to(CORE_DIR.parent.parent)}: imports {mod!r}")

    assert not violations, "检测到 core/ 越界导入 factorlib.markets:\n" + "\n".join(violations)


def test_core_hooks_removed() -> None:
    assert not (CORE_DIR / "_hooks.py").exists()


def test_core_config_excludes_market_symbols() -> None:
    from factorlib.core import config
    from factorlib.markets.futures import config as futures
    from factorlib.markets.stocks import config as stocks

    for module in (futures, stocks):
        for name, value in vars(module).items():
            if name.startswith("_"):
                continue
            if name.isupper() or getattr(value, "__module__", None) == module.__name__:
                assert not hasattr(config, name), name


@pytest.mark.parametrize("market", ["futures", "stocks"])
def test_builtin_profiles_cannot_be_overwritten(market: str) -> None:
    from factorlib.markets.registry import PROFILES, register_profile

    factory = PROFILES[market]
    with pytest.raises(TypeError):
        PROFILES[market] = factory
    with pytest.raises(ValueError):
        register_profile(f" {market.upper()} ", factory)
    assert PROFILES[market] is factory
