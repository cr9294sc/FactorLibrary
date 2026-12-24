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
    name: {node.name: node for node in _CLASSES[name].body if isinstance(node, ast.FunctionDef)}
    for name in ("Engine", "StockLedger")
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
    assert args.vararg is None
    assert args.kwarg is None
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults + args.kw_defaults
    param = inspect.Parameter
    kinds = (
        [param.POSITIONAL_ONLY] * len(args.posonlyargs)
        + [param.POSITIONAL_OR_KEYWORD] * len(args.args)
        + [param.KEYWORD_ONLY] * len(args.kwonlyargs)
    )
    assert callable(runtime)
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
    assert len(exports) == len(core.__all__) == 18
    assert (
        set(exports)
        == set(core.__all__)
        == set(_FUNCTIONS) | {n for n in _CLASSES if not n.startswith("_")}
    )
    for name, node in _FUNCTIONS.items():
        _assert_signature(node, getattr(core, name))

    for cls, count in ((core.Engine, 23), (core.StockLedger, 9)):
        public = {name for name in dir(cls) if not name.startswith("_")}
        members = _MEMBERS[cls.__name__]
        assert len(public) == count
        assert set(members) == public | {"__init__"}
        _assert_signature(members["__init__"], cls)
        for name in public:
            member = getattr(cls, name)
            node = members[name]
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
                assert isinstance(result, tuple)
                assert isinstance(annotation.slice, ast.Tuple)
                for item_type, item in zip(annotation.slice.elts, result, strict=True):
                    _assert_result(item_type, item)
            case "NDArray":
                assert isinstance(result, np.ndarray)
                assert ast.unparse(annotation.slice) == f"np.{result.dtype.name}"
            case "Literal":
                choices = ast.literal_eval(annotation.slice)
                if isinstance(annotation.slice, ast.Tuple):
                    assert result in choices
                else:
                    assert result == choices
            case "dict":
                assert isinstance(result, dict)
                assert isinstance(annotation.slice, ast.Tuple)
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
    signatures = _FUNCTIONS | _MEMBERS["Engine"]
    assert results.keys() == signatures.keys() - {"__init__"}
    for name, result in results.items():
        annotation = signatures[name].returns
        assert annotation is not None
        _assert_result(annotation, result)
    for check in (core.check_expr, engine.validate_expr):
        annotation = signatures[check.__name__].returns
        assert annotation is not None
        _assert_result(annotation, check("("))


def test_stock_ledger_schemas() -> None:
    prices = np.array([[20.0, 10.0], [20.0, 10.0], [9.0, 10.0]], order="F")
    weights = np.array([[0.5, 0.5], [np.nan, 0.0], [0.0, 0.0]])
    buy = np.ones_like(prices, dtype=bool)
    buy[1, 1] = False
    sell = np.ones_like(buy)
    suspended = ~sell
    split = np.ones_like(prices)
    split[2, 0] = 2.0
    dividend = np.zeros_like(prices)
    dividend[2, 0] = 2.0
    ledger = core.StockLedger(prices[0], prices[0], suspended[0])
    initial_shares = ledger.shares
    step = ledger.step(weights[0], prices[1], prices[1], buy[1], sell[1], suspended[1])
    assert step["unfilled_orders"][0]["reason"] == "limit_up"
    assert ledger.day_index == 1
    assert ledger.shares[0] > 0
    assert initial_shares[0] == 0
    ledger.step(
        weights[1], prices[2], prices[2], buy[2], sell[2], suspended[2], split[2], dividend[2]
    )
    final = ledger.finalize()
    results = {
        "n_symbols": ledger.n_symbols,
        "day_index": ledger.day_index,
        "cash": ledger.cash,
        "equity": ledger.equity,
        "shares": ledger.shares,
        "actual_weights": ledger.actual_weights,
        "valuation_prices": ledger.valuation_prices,
        "step": step,
        "finalize": final,
    }
    members = _MEMBERS["StockLedger"]
    assert results.keys() == members.keys() - {"__init__"}
    for name, result in results.items():
        annotation = members[name].returns
        assert annotation is not None
        _assert_result(annotation, result)
        if isinstance(result, np.ndarray):
            assert not result.flags.writeable

    batch = core.run_stock_backtest(
        weights, prices, prices, buy, sell, suspended, split_ratio=split, cash_dividend=dividend
    )
    for name, values in final.items():
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(values, batch[name])
    assert batch["unfilled_orders"] == final["unfilled_orders"] == step["unfilled_orders"]
    assert final["positions"][2, 0] == 2 * step["shares"][0]
    assert final["equity"][2] == step["equity"]
    for name in ("actual_weights", "valuation_prices"):
        assert batch[name].flags.f_contiguous
