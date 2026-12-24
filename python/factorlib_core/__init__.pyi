from collections.abc import Iterable, Sequence
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Engine",
    "StockLedger",
    "apply_postprocess_op",
    "build_forward_labels",
    "check_expr",
    "compound_forward_labels",
    "list_operators",
    "parse_and_canonicalize",
    "calc_ic",
    "calc_quantile_returns",
    "calc_top_quantile_turnover",
    "calc_turnover",
    "calc_pairwise_correlation",
    "calc_correlation_matrix",
    "calc_spanning_test",
    "run_fast_backtest",
    "run_futures_backtest",
    "run_stock_backtest",
]

class _FuturesSpec(TypedDict, total=False):
    symbol: str
    multiplier: float
    margin_rate: float
    fee_type: str
    open_fee: float
    close_fee: float
    close_today_fee: float
    tick_size: float
    slip_ticks: float

class _InvalidExpr(TypedDict):
    valid: Literal[False]
    return_type: None
    error: str
    warnings: list[str]

class _InvalidEngineExpr(_InvalidExpr):
    n_nodes: int
    depth: int

class _Canonical(TypedDict):
    canon_expr: str
    canon_hash: str
    hash_u64: int
    is_degenerate: bool
    degenerate_reason: str | None
    n_nodes: int
    depth: int
    return_type: str

class _ValidExpr(TypedDict):
    valid: Literal[True]
    return_type: str
    error: None
    warnings: list[str]
    n_nodes: int
    depth: int
    canon_expr: str
    canon_hash: str
    is_degenerate: bool
    lookback: int
    field_windows: dict[str, int]
    operators: list[str]

class _Operator(TypedDict):
    name: str
    category: str
    arg_types: list[str]
    return_type: str
    commutative: bool
    variadic: bool

class _CacheStats(TypedDict):
    entries: int
    memory_bytes: int
    max_memory_bytes: int
    hits: int
    misses: int

class _GP(TypedDict):
    valid: bool
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_t: float
    ic_win_rate: float
    coverage: float
    valid_days: int
    max_abs_corr: float
    mean_abs_corr: float
    error: str | None

class _IC(TypedDict):
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_t: float
    ic_win_rate: float
    coverage: float
    valid_days: int
    daily_ic: NDArray[np.float64]

class _Turnover(TypedDict):
    turnover: float
    rank_autocorr: float
    rank_autocorr_turnover: float
    valid_days: int
    daily_autocorr: NDArray[np.float64]

class _TopTurnover(TypedDict):
    turnover: float
    mean_top_turnover: float
    valid_days: int
    daily_turnover: NDArray[np.float64]

class _Quantile(TypedDict):
    n_quantiles: int
    group_returns: list[float]
    group_annual_returns: list[float]
    ls_mean: float
    ls_std: float
    ls_annual_ret: float
    ls_sharpe: float
    ls_max_dd: float
    monotonicity: float
    valid_days: int
    ls_daily_returns: NDArray[np.float64]
    group_daily_returns: list[NDArray[np.float64]]
    top_turnover: float
    mean_top_turnover: float
    top_turnover_valid_days: int
    top_turnover_series: NDArray[np.float64]

class _Spanning(TypedDict):
    valid_days: int
    n_days: int
    effective_n: float
    mean_ic: float
    mean: float
    std_ic: float
    std: float
    icir: float
    t_stat: float
    t_stat_adj: float
    daily_ic: NDArray[np.float64]
    cum_ic: NDArray[np.float64]
    row_indices: list[int]

class _FactorMetrics(TypedDict):
    ic: _IC
    quantile: _Quantile
    turnover: _Turnover
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_t: float
    ic_win_rate: float
    coverage: float
    turnover_val: float
    top_turnover: float
    rank_autocorr_turnover: float
    ls_sharpe: float
    ls_annual_ret: float
    ls_max_dd: float
    monotonicity: float

class _FastMetrics(TypedDict):
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_days: int
    win_rate: float
    daily_turnover_mean: float
    annual_turnover: float

class _Fast(TypedDict):
    equity: NDArray[np.float64]
    daily_returns: NDArray[np.float64]
    turnover: NDArray[np.float64]
    fees: NDArray[np.float64]
    slippage: NDArray[np.float64]
    metrics: _FastMetrics

class _MetricAliases(TypedDict):
    annual_excess_return: Literal["annualized_active_return"]
    excess_sharpe: Literal["information_ratio"]

class _StockMetrics(TypedDict):
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_days: int
    win_rate: float
    profit_loss_ratio: float
    daily_turnover_mean: float
    annual_turnover: float
    total_fees: float
    total_slippage: float
    total_tax: float
    total_blocked_orders: int
    total_blocked_t1: int
    total_blocked_susp: int
    total_blocked_limit: int
    max_leverage: float
    stat_start: int
    n_active_days: int
    metrics_schema_version: Literal["active_v1"]
    metric_aliases: _MetricAliases
    benchmark_available: bool
    annualized_active_return: float
    annualized_relative_return: float
    tracking_error: float
    information_ratio: float
    active_max_drawdown: float
    additive_max_drawdown: float
    bench_total_return: float
    bench_annual_return: float
    annual_excess_return: float
    excess_sharpe: float

class _UnfilledOrder(TypedDict):
    day: int
    symbol_idx: int
    side: Literal["buy", "sell"]
    requested_shares: int
    filled_shares: int
    unfilled_shares: int
    reason: Literal[
        "suspended",
        "invalid_price",
        "limit_up",
        "limit_down",
        "t_plus_one",
        "insufficient_cash",
        "lot_rounding",
    ]

class _StockStep(TypedDict):
    day: int
    equity: float
    returns: float
    cash: float
    leverage: float
    gross_pnl: float
    holding_pnl: float
    trading_pnl: float
    trading_timing_gap: float
    net_pnl: float
    fee: float
    slippage: float
    tax: float
    turnover: float
    blocked_orders: int
    blocked_t1: int
    blocked_susp: int
    blocked_limit: int
    shares: NDArray[np.int64]
    actual_weights: NDArray[np.float64]
    valuation_prices: NDArray[np.float64]
    unfilled_orders: list[_UnfilledOrder]

class _Stock(TypedDict):
    equity: NDArray[np.float64]
    returns: NDArray[np.float64]
    cash: NDArray[np.float64]
    leverage: NDArray[np.float64]
    gross_pnl: NDArray[np.float64]
    net_pnl: NDArray[np.float64]
    fee: NDArray[np.float64]
    slippage: NDArray[np.float64]
    tax: NDArray[np.float64]
    turnover: NDArray[np.float64]
    blocked_orders: NDArray[np.int64]
    blocked_t1: NDArray[np.int64]
    blocked_susp: NDArray[np.int64]
    blocked_limit: NDArray[np.int64]
    excess_returns: NDArray[np.float64]
    positions: NDArray[np.int64]
    actual_weights: NDArray[np.float64]
    valuation_prices: NDArray[np.float64]
    holding_pnl: NDArray[np.float64]
    trading_pnl: NDArray[np.float64]
    trading_timing_gap: NDArray[np.float64]
    unfilled_orders: list[_UnfilledOrder]
    metrics: _StockMetrics

class _FuturesMetrics(TypedDict):
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_days: int
    win_rate: float
    profit_loss_ratio: float
    daily_turnover_mean: float
    annual_turnover: float
    total_fees: float
    total_slippage: float
    total_roll_cost: float
    max_margin_utilization: float
    max_leverage: float
    avg_margin_utilization: float
    avg_leverage: float
    total_trades: int
    total_rolls: int
    total_blocked_orders: int
    total_blocked_limit_up: int
    total_blocked_limit_down: int
    total_blocked_unilateral: int
    total_blocked_no_volume: int
    total_blocked_roll: int
    forced_deleverage_days: int
    is_bankrupt: bool

class _Futures(TypedDict):
    equity: NDArray[np.float64]
    returns: NDArray[np.float64]
    cash: NDArray[np.float64]
    margin_used: NDArray[np.float64]
    leverage: NDArray[np.float64]
    gross_pnl: NDArray[np.float64]
    net_pnl: NDArray[np.float64]
    fee: NDArray[np.float64]
    slippage: NDArray[np.float64]
    roll_cost: NDArray[np.float64]
    turnover: NDArray[np.float64]
    positions: NDArray[np.int64]
    pending_roll_positions: NDArray[np.int64]
    blocked_orders: NDArray[np.int64]
    blocked_limit_up: NDArray[np.int64]
    blocked_limit_down: NDArray[np.int64]
    blocked_unilateral: NDArray[np.int64]
    blocked_no_volume: NDArray[np.int64]
    blocked_roll: NDArray[np.int64]
    trade_count: NDArray[np.int64]
    roll_count: NDArray[np.int64]
    long_notional: NDArray[np.float64]
    short_notional: NDArray[np.float64]
    net_exposure: NDArray[np.float64]
    metrics: _FuturesMetrics

class StockLedger:
    def __init__(
        self,
        /,
        init_close_price: NDArray[np.float64],
        init_exec_price: NDArray[np.float64],
        init_is_suspended: NDArray[np.bool_],
        init_cash: float = 10000000.0,
        lot_size: int = 100,
        t_plus_one: bool = True,
        allow_short: bool = False,
        commission_rate: float = 0.0001,
        min_commission: float = 5.0,
        stamp_duty_rate: float = 0.0005,
        transfer_fee_rate: float = 1e-05,
        slip_ticks: float = 1.0,
        tick_size: float = 0.01,
        slip_bps: float = 0.0,
        flat_fee_rate: float = 0.0,
        init_shares: NDArray[np.int64] | None = None,
        init_locked_shares: NDArray[np.int64] | None = None,
    ) -> None: ...
    @property
    def n_symbols(self) -> int: ...
    @property
    def day_index(self) -> int: ...
    @property
    def cash(self) -> float: ...
    @property
    def equity(self) -> float: ...
    @property
    def shares(self) -> NDArray[np.int64]: ...
    @property
    def actual_weights(self) -> NDArray[np.float64]: ...
    @property
    def valuation_prices(self) -> NDArray[np.float64]: ...
    def step(
        self,
        /,
        target_weights: NDArray[np.float64],
        exec_price: NDArray[np.float64],
        close_price: NDArray[np.float64],
        can_buy_mask: NDArray[np.bool_],
        can_sell_mask: NDArray[np.bool_],
        is_suspended: NDArray[np.bool_],
        split_ratio: NDArray[np.float64] | None = None,
        cash_dividend: NDArray[np.float64] | None = None,
        same_day: bool = False,
    ) -> _StockStep: ...
    def finalize(self, /, benchmark_returns: NDArray[np.float64] | None = None) -> _Stock: ...

class Engine:
    def __init__(
        self,
        /,
        fields: dict[str, NDArray[np.float64]],
        mask: NDArray[np.bool_],
        labels: dict[str, NDArray[np.float64]] | None = None,
        dates: Iterable[object] | None = None,
        symbols: Sequence[str] | None = None,
        cache_mb: int = 4096,
        n_threads: int = 0,
    ) -> None: ...
    def cache_stats(self, /) -> _CacheStats: ...
    def canonicalize(self, /, expr: str) -> _Canonical: ...
    def canonicalize_batch(self, /, exprs: Sequence[str]) -> list[_Canonical]: ...
    def clear_cache(self, /) -> None: ...
    def cross_correlation(
        self,
        /,
        factor_a: str | NDArray[np.float64],
        factor_b: str | NDArray[np.float64],
        min_names: int = 5,
        rank: bool = True,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> float: ...
    @property
    def dates(self) -> list[str]: ...
    def eval(
        self, /, expr: str, use_cache: bool = True, canonicalize: bool = False
    ) -> NDArray[np.float64]: ...
    def eval_batch(
        self, /, exprs: Sequence[str], use_cache: bool = True, canonicalize: bool = False
    ) -> list[NDArray[np.float64]]: ...
    def eval_batch_safe(
        self, /, exprs: Sequence[str], use_cache: bool = True, canonicalize: bool = True
    ) -> list[NDArray[np.float64] | None]: ...
    def eval_gp_batch(
        self,
        /,
        exprs: Sequence[str],
        label_name: str = "y_5",
        start_row: int = 0,
        end_row: int | None = None,
        min_names: int = 5,
        horizon: int = 5,
        library_factors: Sequence[NDArray[np.float64]] | None = None,
        use_cache: bool = True,
    ) -> list[_GP]: ...
    def factor_correlation_matrix(
        self,
        /,
        factors: Sequence[NDArray[np.float64]],
        min_names: int = 5,
        rank: bool = True,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> NDArray[np.float64]: ...
    def factor_metrics(
        self,
        /,
        factor: str | NDArray[np.float64],
        label_name: str = "y_5",
        ret_name: str | None = None,
        horizon: int = 5,
        n_quantiles: int = 5,
        min_names: int = 5,
        sign: int = 1,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _FactorMetrics: ...
    def factor_turnover(
        self,
        /,
        factor: str | NDArray[np.float64],
        min_names: int = 5,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _Turnover: ...
    @property
    def field_names(self) -> list[str]: ...
    @property
    def label_names(self) -> list[str]: ...
    @property
    def n_threads(self) -> int: ...
    def quantile_returns(
        self,
        /,
        factor: str | NDArray[np.float64],
        ret_name: str | None = None,
        n_quantiles: int = 5,
        min_names: int = 5,
        sign: int = 1,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _Quantile: ...
    def rank_ic(
        self,
        /,
        factor: str | NDArray[np.float64],
        label_name: str = "y_5",
        min_names: int = 5,
        rank: bool = True,
        horizon: int = 1,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _IC: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    def spanning_test(
        self,
        /,
        target: str | NDArray[np.float64],
        benchmarks: Sequence[NDArray[np.float64]],
        label_name: str = "y_5",
        min_names: int = 5,
        horizon: int = 5,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _Spanning: ...
    @property
    def symbols(self) -> list[str]: ...
    def top_quantile_turnover(
        self,
        /,
        factor: str | NDArray[np.float64],
        n_quantiles: int = 5,
        min_names: int = 5,
        sign: int = 1,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> _TopTurnover: ...
    def validate_expr(self, /, expr: str) -> _ValidExpr | _InvalidEngineExpr: ...

def apply_postprocess_op(
    op_name: str,
    x1: NDArray[np.float64],
    x2: NDArray[np.float64] | None = None,
    exposures: Sequence[NDArray[np.float64]] | None = None,
    param: float | None = None,
) -> NDArray[np.float64]: ...
def build_forward_labels(
    entry_price: NDArray[np.float64],
    exit_price: NDArray[np.float64],
    entry_ok: NDArray[np.bool_],
    exit_ok: NDArray[np.bool_],
    horizons: Sequence[int],
    strict: bool = True,
) -> dict[int, NDArray[np.float64]]: ...
def check_expr(
    expr: str, available_fields: Sequence[str] | None = None, require_series_root: bool = True
) -> _ValidExpr | _InvalidExpr: ...
def compound_forward_labels(
    step_returns: NDArray[np.float64], horizons: Sequence[int]
) -> dict[str, NDArray[np.float64]]: ...
def list_operators() -> list[_Operator]: ...
def parse_and_canonicalize(
    expr: str, available_fields: Sequence[str] | None = None
) -> _Canonical: ...
def calc_ic(
    factor: NDArray[np.float64],
    label: NDArray[np.float64],
    mask: NDArray[np.bool_],
    min_names: int = 5,
    rank: bool = True,
    horizon: int = 1,
) -> _IC: ...
def calc_quantile_returns(
    factor: NDArray[np.float64],
    forward_ret: NDArray[np.float64],
    mask: NDArray[np.bool_],
    n_quantiles: int = 5,
    min_names: int = 5,
    sign: int = 1,
) -> _Quantile: ...
def calc_top_quantile_turnover(
    factor: NDArray[np.float64],
    mask: NDArray[np.bool_],
    n_quantiles: int = 5,
    min_names: int = 5,
    sign: int = 1,
) -> _TopTurnover: ...
def calc_turnover(
    factor: NDArray[np.float64], mask: NDArray[np.bool_], min_names: int = 5
) -> _Turnover: ...
def calc_pairwise_correlation(
    factor_a: NDArray[np.float64],
    factor_b: NDArray[np.float64],
    mask: NDArray[np.bool_],
    min_names: int = 5,
    rank: bool = True,
) -> float: ...
def calc_correlation_matrix(
    factors: Sequence[NDArray[np.float64]],
    mask: NDArray[np.bool_],
    min_names: int = 5,
    rank: bool = True,
) -> NDArray[np.float64]: ...
def calc_spanning_test(
    target: NDArray[np.float64],
    benchmarks: Sequence[NDArray[np.float64]],
    label: NDArray[np.float64],
    mask: NDArray[np.bool_],
    min_names: int = 5,
    horizon: int = 5,
) -> _Spanning: ...
def run_fast_backtest(
    weights: NDArray[np.float64],
    returns: NDArray[np.float64],
    fee_rate: float = 0.0001,
    slippage_bps: float = 1.0,
    init_cash: float = 10000000.0,
) -> _Fast: ...
def run_futures_backtest(
    target_weights: NDArray[np.float64],
    exec_price: NDArray[np.float64],
    exec_price_old: NDArray[np.float64],
    settle_price: NDArray[np.float64],
    limit_up: NDArray[np.float64],
    limit_down: NDArray[np.float64],
    is_unilateral: NDArray[np.bool_],
    is_roll: NDArray[np.bool_],
    specs: Sequence[_FuturesSpec],
    init_cash: float = 10000000.0,
    max_margin_ratio: float = 0.5,
    margin_safety_multiplier: float = 1.1,
    lot_rounding: str = "round",
    multiplier_mat: NDArray[np.float64] | None = None,
    prev_multiplier_mat: NDArray[np.float64] | None = None,
    margin_rate_mat: NDArray[np.float64] | None = None,
    settle_price_old: NDArray[np.float64] | None = None,
    limit_up_old: NDArray[np.float64] | None = None,
    limit_down_old: NDArray[np.float64] | None = None,
    is_unilateral_old: NDArray[np.bool_] | None = None,
    flat_fee_rate: float = 0.0,
    slip_bps: float = 0.0,
) -> _Futures: ...
def run_stock_backtest(
    target_weights: NDArray[np.float64],
    exec_price: NDArray[np.float64],
    close_price: NDArray[np.float64],
    can_buy_mask: NDArray[np.bool_],
    can_sell_mask: NDArray[np.bool_],
    is_suspended: NDArray[np.bool_],
    benchmark_returns: NDArray[np.float64] | None = None,
    init_cash: float = 10000000.0,
    lot_size: int = 100,
    t_plus_one: bool = True,
    allow_short: bool = False,
    commission_rate: float = 0.0001,
    min_commission: float = 5.0,
    stamp_duty_rate: float = 0.0005,
    transfer_fee_rate: float = 1e-05,
    slip_ticks: float = 1.0,
    tick_size: float = 0.01,
    slip_bps: float = 0.0,
    flat_fee_rate: float = 0.0,
    split_ratio: NDArray[np.float64] | None = None,
    cash_dividend: NDArray[np.float64] | None = None,
) -> _Stock: ...
