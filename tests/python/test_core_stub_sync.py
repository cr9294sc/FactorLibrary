"""核对源码存根与当前加载的 PyO3 扩展。"""

import ast
import inspect
import tomllib
from pathlib import Path

import factorlib_core as core
import numpy as np

_ROOT = Path(__file__).parents[2]
_STUB = _ROOT / "python/factorlib_core/__init__.pyi"
_TREE = ast.parse(_STUB.read_text(encoding="utf-8"))
_CLASSES = {node.name: node for node in _TREE.body if isinstance(node, ast.ClassDef)}
_FUNCTIONS = {node.name: node for node in _TREE.body if isinstance(node, ast.FunctionDef)}
_MEMBERS = {
    node.name: node for node in _CLASSES["Engine"].body if isinstance(node, ast.FunctionDef)
}


def test_type_metadata_is_packaged() -> None:
    assert _STUB.is_file()
    packages = {"factorlib", "factorlib_core"}
    for package in packages:
        assert (_ROOT / "python" / package / "py.typed").is_file()
    with (_ROOT / "pyproject.toml").open("rb") as stream:
        maturin = tomllib.load(stream)["tool"]["maturin"]
    assert packages <= set(maturin["python-packages"])


def _assert_signature(node: ast.FunctionDef, runtime: object) -> None:
    args = node.args
    assert args.vararg is None and args.kwarg is None
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults + args.kw_defaults
    param = inspect.Parameter
    kinds = (
        [param.POSITIONAL_ONLY] * len(args.posonlyargs)
        + [param.POSITIONAL_OR_KEYWORD] * len(args.args)
        + [param.KEYWORD_ONLY] * len(args.kwonlyargs)
    )
    expected = list(inspect.signature(runtime).parameters.values())
    # PyO3 在类上公开 #[new] 的调用签名，__init__ 本身只有通用签名。
    if node.name == "__init__":
        expected.insert(0, param("self", param.POSITIONAL_ONLY))
    assert node.returns is not None
    for arg, kind, default, actual in zip(
        positional + args.kwonlyargs, kinds, defaults, expected, strict=True
    ):
        assert arg.arg == "self" or arg.annotation is not None
        value = param.empty if default is None else ast.literal_eval(default)
        assert (arg.arg, kind, type(value), value) == (
            actual.name,
            actual.kind,
            type(actual.default),
            actual.default,
        ), node.name


def test_public_api() -> None:
    exports = next(
        ast.literal_eval(node.value)
        for node in _TREE.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__"
    )
    assert len(exports) == len(core.__all__) == 17
    assert (
        set(exports)
        == set(core.__all__)
        == set(_FUNCTIONS) | {n for n in _CLASSES if not n.startswith("_")}
    )
    for name, node in _FUNCTIONS.items():
        _assert_signature(node, getattr(core, name))

    public = {name for name in dir(core.Engine) if not name.startswith("_")}
    assert len(public) == 23
    assert set(_MEMBERS) == public | {"__init__"}
    _assert_signature(_MEMBERS["__init__"], core.Engine)
    for name in public:
        member = getattr(core.Engine, name)
        node = _MEMBERS[name]
        if inspect.isdatadescriptor(member):
            assert [ast.unparse(d) for d in node.decorator_list] == ["property"]
            assert ast.unparse(node.args) == "self"
            assert node.returns is not None
        else:
            assert not node.decorator_list
            _assert_signature(node, member)


def _fields(name: str) -> dict[str, ast.expr]:
    cls = _CLASSES[name]
    (base,) = cls.bases
    assert isinstance(base, ast.Name)
    fields = {} if base.id == "TypedDict" else _fields(base.id)
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            fields[node.target.id] = node.annotation
    return fields


def _assert_result(annotation: ast.expr, result: object) -> None:
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        # 表达式校验通过 valid 区分成功和失败，其他联合类型均为 T | None。
        if isinstance(result, dict):
            branch = annotation.left if result["valid"] else annotation.right
        else:
            branch = annotation.right if result is None else annotation.left
        _assert_result(branch, result)
    elif isinstance(annotation, ast.Name) and annotation.id in _CLASSES:
        fields = _fields(annotation.id)
        assert isinstance(result, dict)
        assert result.keys() == fields.keys(), annotation.id
        for key, field in fields.items():
            _assert_result(field, result[key])
    elif isinstance(annotation, ast.Subscript):
        match ast.unparse(annotation.value):
            case "list":
                assert isinstance(result, list)
                for item in result:
                    _assert_result(annotation.slice, item)
            case "tuple":
                assert isinstance(result, tuple) and isinstance(annotation.slice, ast.Tuple)
                for item_type, item in zip(annotation.slice.elts, result, strict=True):
                    _assert_result(item_type, item)
            case "NDArray":
                assert isinstance(result, np.ndarray)
                assert ast.unparse(annotation.slice) == f"np.{result.dtype.name}"
            case "Literal":
                assert result == ast.literal_eval(annotation.slice)
            case "dict":
                assert isinstance(result, dict) and isinstance(annotation.slice, ast.Tuple)
                key_type, value_type = annotation.slice.elts
                for key, value in result.items():
                    _assert_result(key_type, key)
                    _assert_result(value_type, value)
            case _:
                raise AssertionError(ast.unparse(annotation))
    else:
        assert ast.unparse(annotation) == ("None" if result is None else type(result).__name__)


def test_result_schemas() -> None:
    x = np.arange(1, 101, dtype=np.float64).reshape(10, 10)
    mask = x > 0
    weights = np.full_like(x, 0.05)
    returns = x / 10000
    engine = core.Engine({"close": x}, mask, {"y_5": returns, "y_1": returns})
    expr = "ts_mean(close, 3)"
    results = {
        "apply_postprocess_op": core.apply_postprocess_op("rank", x),
        "build_forward_labels": core.build_forward_labels(x, x, mask, mask, [1, 2]),
        "compound_forward_labels": core.compound_forward_labels(returns, [1, 2]),
        "calc_pairwise_correlation": core.calc_pairwise_correlation(x, returns, mask),
        "calc_correlation_matrix": core.calc_correlation_matrix([x, returns], mask),
        "parse_and_canonicalize": core.parse_and_canonicalize(expr),
        "check_expr": core.check_expr(expr),
        "list_operators": core.list_operators(),
        "calc_ic": core.calc_ic(x, returns, mask),
        "calc_quantile_returns": core.calc_quantile_returns(x, returns, mask),
        "calc_top_quantile_turnover": core.calc_top_quantile_turnover(x, mask),
        "calc_turnover": core.calc_turnover(x, mask),
        "calc_spanning_test": core.calc_spanning_test(x, [x * x], returns, mask),
        "run_fast_backtest": core.run_fast_backtest(weights, returns),
        "run_stock_backtest": core.run_stock_backtest(
            weights, x, x, mask, mask, ~mask, returns[:, 0]
        ),
        "run_futures_backtest": core.run_futures_backtest(
            weights, x, x, x, x * 2, x / 2, ~mask, ~mask, [{} for _ in range(x.shape[1])]
        ),
        "shape": engine.shape,
        "dates": engine.dates,
        "symbols": engine.symbols,
        "n_threads": engine.n_threads,
        "field_names": engine.field_names,
        "label_names": engine.label_names,
        "eval": engine.eval(expr),
        "eval_batch": engine.eval_batch([expr]),
        "eval_batch_safe": engine.eval_batch_safe([expr, "("]),
        "cross_correlation": engine.cross_correlation(x, returns),
        "factor_correlation_matrix": engine.factor_correlation_matrix([x, returns]),
        "canonicalize": engine.canonicalize(expr),
        "canonicalize_batch": engine.canonicalize_batch([expr]),
        "validate_expr": engine.validate_expr(expr),
        "eval_gp_batch": engine.eval_gp_batch([expr, "("]),
        "cache_stats": engine.cache_stats(),
        "factor_metrics": engine.factor_metrics(x),
        "rank_ic": engine.rank_ic(x),
        "quantile_returns": engine.quantile_returns(x),
        "factor_turnover": engine.factor_turnover(x),
        "top_quantile_turnover": engine.top_quantile_turnover(x),
        "spanning_test": engine.spanning_test(x, [x * x]),
        "clear_cache": engine.clear_cache(),
    }
    signatures = _FUNCTIONS | _MEMBERS
    assert results.keys() == signatures.keys() - {"__init__"}
    for name, result in results.items():
        annotation = signatures[name].returns
        assert annotation is not None
        _assert_result(annotation, result)
    for check in (core.check_expr, engine.validate_expr):
        annotation = signatures[check.__name__].returns
        assert annotation is not None
        _assert_result(annotation, check("("))
