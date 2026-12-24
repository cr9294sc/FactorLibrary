use super::array::{view_to_fortran_bool, view_to_fortran_f64};
use crate::backtest::fast::{run_fast_backtest as run_fast_backtest_impl, FastBacktestConfig};
use crate::backtest::futures::{
    run_futures_backtest_v2 as run_futures_backtest_v2_impl, FeeType, FuturesBacktestConfig,
    FuturesDynamicInputs, RoundingMode, SymbolSpec,
};
use crate::backtest::stocks::{
    run_stock_backtest_with_actions, StockBacktestConfig, StockBacktestResult, StockLedger,
    StockStepResult, UnfilledOrder,
};
use crate::error::CoreError;
use ndarray::Array2;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// 快速连续权重回测函数。
#[pyfunction]
#[pyo3(signature = (weights, returns, fee_rate=0.0001, slippage_bps=1.0, init_cash=10000000.0))]
pub fn run_fast_backtest<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<'_, f64>,
    returns: PyReadonlyArray2<'_, f64>,
    fee_rate: f64,
    slippage_bps: f64,
    init_cash: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_mat = view_to_fortran_f64(weights.as_array());
    let r_mat = view_to_fortran_f64(returns.as_array());
    if w_mat.dim() != r_mat.dim() {
        return Err(CoreError::Shape("weights 与 returns 维度必须一致".into()).into());
    }

    let cfg = FastBacktestConfig {
        fee_rate,
        slippage_bps,
        init_cash,
    };

    let res = py.allow_threads(move || run_fast_backtest_impl(&w_mat, &r_mat, &cfg));

    let out = PyDict::new_bound(py);
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item(
        "daily_returns",
        PyArray1::from_vec_bound(py, res.daily_returns),
    )?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item("fees", PyArray1::from_vec_bound(py, res.fees))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.total_return)?;
    m.set_item("annual_return", res.annual_return)?;
    m.set_item("annual_volatility", res.annual_volatility)?;
    m.set_item("sharpe", res.sharpe)?;
    m.set_item("sortino", res.sortino)?;
    m.set_item("calmar", res.calmar)?;
    m.set_item("max_drawdown", res.max_drawdown)?;
    m.set_item("max_drawdown_days", res.max_drawdown_days)?;
    m.set_item("win_rate", res.win_rate)?;
    m.set_item("daily_turnover_mean", res.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.annual_turnover)?;
    out.set_item("metrics", m)?;

    Ok(out)
}

/// 期货实盘离散手数与逐日盯市回测函数 (支持动态 2D 规格、延迟换月与平费率对账)。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    target_weights,
    exec_price,
    exec_price_old,
    settle_price,
    limit_up,
    limit_down,
    is_unilateral,
    is_roll,
    specs,
    init_cash=10000000.0,
    max_margin_ratio=0.50,
    margin_safety_multiplier=1.1,
    lot_rounding="round",
    multiplier_mat=None,
    prev_multiplier_mat=None,
    margin_rate_mat=None,
    settle_price_old=None,
    limit_up_old=None,
    limit_down_old=None,
    is_unilateral_old=None,
    flat_fee_rate=0.0,
    slip_bps=0.0
))]
pub fn run_futures_backtest<'py>(
    py: Python<'py>,
    target_weights: PyReadonlyArray2<'_, f64>,
    exec_price: PyReadonlyArray2<'_, f64>,
    exec_price_old: PyReadonlyArray2<'_, f64>,
    settle_price: PyReadonlyArray2<'_, f64>,
    limit_up: PyReadonlyArray2<'_, f64>,
    limit_down: PyReadonlyArray2<'_, f64>,
    is_unilateral: PyReadonlyArray2<'_, bool>,
    is_roll: PyReadonlyArray2<'_, bool>,
    specs: Vec<Bound<'py, PyDict>>,
    init_cash: f64,
    max_margin_ratio: f64,
    margin_safety_multiplier: f64,
    lot_rounding: &str,
    multiplier_mat: Option<PyReadonlyArray2<'_, f64>>,
    prev_multiplier_mat: Option<PyReadonlyArray2<'_, f64>>,
    margin_rate_mat: Option<PyReadonlyArray2<'_, f64>>,
    settle_price_old: Option<PyReadonlyArray2<'_, f64>>,
    limit_up_old: Option<PyReadonlyArray2<'_, f64>>,
    limit_down_old: Option<PyReadonlyArray2<'_, f64>>,
    is_unilateral_old: Option<PyReadonlyArray2<'_, bool>>,
    flat_fee_rate: f64,
    slip_bps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if flat_fee_rate < 0.0 || slip_bps < 0.0 {
        return Err(CoreError::Backtest("flat_fee_rate 与 slip_bps 不得为负数".into()).into());
    }

    let w_mat = view_to_fortran_f64(target_weights.as_array());
    let ep_mat = view_to_fortran_f64(exec_price.as_array());
    let epo_mat = view_to_fortran_f64(exec_price_old.as_array());
    let sp_mat = view_to_fortran_f64(settle_price.as_array());
    let lu_mat = view_to_fortran_f64(limit_up.as_array());
    let ld_mat = view_to_fortran_f64(limit_down.as_array());
    let iu_mat = view_to_fortran_bool(is_unilateral.as_array());
    let ir_mat = view_to_fortran_bool(is_roll.as_array());

    let (t, n) = w_mat.dim();
    if ep_mat.dim() != (t, n)
        || epo_mat.dim() != (t, n)
        || sp_mat.dim() != (t, n)
        || lu_mat.dim() != (t, n)
        || ld_mat.dim() != (t, n)
        || iu_mat.dim() != (t, n)
        || ir_mat.dim() != (t, n)
    {
        return Err(CoreError::Shape("所有行情与执行矩阵维度必须完全一致 (T, N)".into()).into());
    }

    let convert_opt_f64 =
        |opt: Option<PyReadonlyArray2<'_, f64>>, name: &str| -> PyResult<Option<Array2<f64>>> {
            match opt {
                Some(arr) => {
                    let mat = view_to_fortran_f64(arr.as_array());
                    if mat.dim() != (t, n) {
                        return Err(CoreError::Shape(format!(
                            "可选矩阵 {name} 维度 {:?} 必须与主矩阵 ({t}, {n}) 一致",
                            mat.dim()
                        ))
                        .into());
                    }
                    Ok(Some(mat))
                }
                None => Ok(None),
            }
        };

    let mult_opt = convert_opt_f64(multiplier_mat, "multiplier_mat")?;
    let prev_mult_opt = convert_opt_f64(prev_multiplier_mat, "prev_multiplier_mat")?;
    let margin_opt = convert_opt_f64(margin_rate_mat, "margin_rate_mat")?;
    let settle_old_opt = convert_opt_f64(settle_price_old, "settle_price_old")?;
    let lu_old_opt = convert_opt_f64(limit_up_old, "limit_up_old")?;
    let ld_old_opt = convert_opt_f64(limit_down_old, "limit_down_old")?;
    let iu_old_opt = match is_unilateral_old {
        Some(arr) => {
            let mat = view_to_fortran_bool(arr.as_array());
            if mat.dim() != (t, n) {
                return Err(CoreError::Shape(format!(
                    "可选矩阵 is_unilateral_old 维度 {:?} 必须与主矩阵 ({t}, {n}) 一致",
                    mat.dim()
                ))
                .into());
            }
            Some(mat)
        }
        None => None,
    };

    if specs.len() != n {
        return Err(CoreError::Backtest(format!(
            "specs 长度 ({}) 必须与标的列数 N ({}) 严格相等",
            specs.len(),
            n
        ))
        .into());
    }

    let mut rust_specs = Vec::with_capacity(n);
    for d in specs {
        let symbol: String = d
            .get_item("symbol")?
            .map(|v| v.extract())
            .unwrap_or(Ok("".to_string()))?;
        let multiplier: f64 = d
            .get_item("multiplier")?
            .map(|v| v.extract())
            .unwrap_or(Ok(10.0))?;
        let margin_rate: f64 = d
            .get_item("margin_rate")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.10))?;
        let fee_type_str: String = d
            .get_item("fee_type")?
            .map(|v| v.extract())
            .unwrap_or(Ok("rate".to_string()))?;
        let open_fee: f64 = d
            .get_item("open_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.00005))?;
        let close_fee: f64 = d
            .get_item("close_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.00005))?;
        let close_today_fee: f64 = d
            .get_item("close_today_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(close_fee))?;
        let tick_size: f64 = d
            .get_item("tick_size")?
            .map(|v| v.extract())
            .unwrap_or(Ok(1.0))?;
        let slip_ticks: f64 = d
            .get_item("slip_ticks")?
            .map(|v| v.extract())
            .unwrap_or(Ok(1.0))?;

        rust_specs.push(SymbolSpec {
            symbol,
            multiplier,
            margin_rate,
            fee_type: FeeType::parse(&fee_type_str),
            open_fee,
            close_fee,
            close_today_fee,
            tick_size,
            slip_ticks,
        });
    }

    let cfg = FuturesBacktestConfig {
        init_cash,
        max_margin_ratio,
        margin_safety_multiplier,
        lot_rounding: RoundingMode::parse(lot_rounding),
        flat_fee_rate,
        slip_bps,
    };

    let res = py.allow_threads(move || {
        let dyn_inputs = FuturesDynamicInputs {
            multiplier: mult_opt.as_ref(),
            prev_multiplier: prev_mult_opt.as_ref(),
            margin_rate: margin_opt.as_ref(),
            settle_price_old: settle_old_opt.as_ref(),
            limit_up_old: lu_old_opt.as_ref(),
            limit_down_old: ld_old_opt.as_ref(),
            is_unilateral_old: iu_old_opt.as_ref(),
        };
        run_futures_backtest_v2_impl(
            &w_mat,
            &ep_mat,
            &epo_mat,
            &sp_mat,
            &lu_mat,
            &ld_mat,
            &iu_mat,
            &ir_mat,
            &rust_specs,
            &cfg,
            &dyn_inputs,
        )
    });

    let out = PyDict::new_bound(py);
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item("returns", PyArray1::from_vec_bound(py, res.returns))?;
    out.set_item("cash", PyArray1::from_vec_bound(py, res.cash))?;
    out.set_item("margin_used", PyArray1::from_vec_bound(py, res.margin_used))?;
    out.set_item("leverage", PyArray1::from_vec_bound(py, res.leverage))?;
    out.set_item("gross_pnl", PyArray1::from_vec_bound(py, res.gross_pnl))?;
    out.set_item("net_pnl", PyArray1::from_vec_bound(py, res.net_pnl))?;
    out.set_item("fee", PyArray1::from_vec_bound(py, res.fee))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;
    out.set_item("roll_cost", PyArray1::from_vec_bound(py, res.roll_cost))?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item(
        "positions",
        PyArray2::from_owned_array_bound(py, res.positions),
    )?;
    out.set_item(
        "pending_roll_positions",
        PyArray2::from_owned_array_bound(py, res.pending_roll_positions),
    )?;
    out.set_item(
        "blocked_orders",
        PyArray1::from_vec_bound(py, res.blocked_orders),
    )?;
    out.set_item(
        "blocked_limit_up",
        PyArray1::from_vec_bound(py, res.blocked_limit_up),
    )?;
    out.set_item(
        "blocked_limit_down",
        PyArray1::from_vec_bound(py, res.blocked_limit_down),
    )?;
    out.set_item(
        "blocked_unilateral",
        PyArray1::from_vec_bound(py, res.blocked_unilateral),
    )?;
    out.set_item(
        "blocked_no_volume",
        PyArray1::from_vec_bound(py, res.blocked_no_volume),
    )?;
    out.set_item(
        "blocked_roll",
        PyArray1::from_vec_bound(py, res.blocked_roll),
    )?;
    out.set_item("trade_count", PyArray1::from_vec_bound(py, res.trade_count))?;
    out.set_item("roll_count", PyArray1::from_vec_bound(py, res.roll_count))?;
    out.set_item(
        "long_notional",
        PyArray1::from_vec_bound(py, res.long_notional),
    )?;
    out.set_item(
        "short_notional",
        PyArray1::from_vec_bound(py, res.short_notional),
    )?;
    out.set_item(
        "net_exposure",
        PyArray1::from_vec_bound(py, res.net_exposure),
    )?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.metrics.total_return)?;
    m.set_item("annual_return", res.metrics.annual_return)?;
    m.set_item("annual_volatility", res.metrics.annual_volatility)?;
    m.set_item("sharpe", res.metrics.sharpe)?;
    m.set_item("sortino", res.metrics.sortino)?;
    m.set_item("calmar", res.metrics.calmar)?;
    m.set_item("max_drawdown", res.metrics.max_drawdown)?;
    m.set_item("max_drawdown_days", res.metrics.max_drawdown_days)?;
    m.set_item("win_rate", res.metrics.win_rate)?;
    m.set_item("profit_loss_ratio", res.metrics.profit_loss_ratio)?;
    m.set_item("daily_turnover_mean", res.metrics.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.metrics.annual_turnover)?;
    m.set_item("total_fees", res.metrics.total_fees)?;
    m.set_item("total_slippage", res.metrics.total_slippage)?;
    m.set_item("total_roll_cost", res.metrics.total_roll_cost)?;
    m.set_item("max_margin_utilization", res.metrics.max_margin_utilization)?;
    m.set_item("max_leverage", res.metrics.max_leverage)?;
    m.set_item("avg_margin_utilization", res.metrics.avg_margin_utilization)?;
    m.set_item("avg_leverage", res.metrics.avg_leverage)?;
    m.set_item("total_trades", res.metrics.total_trades)?;
    m.set_item("total_rolls", res.metrics.total_rolls)?;
    m.set_item("total_blocked_orders", res.metrics.total_blocked_orders)?;
    m.set_item("total_blocked_limit_up", res.metrics.total_blocked_limit_up)?;
    m.set_item(
        "total_blocked_limit_down",
        res.metrics.total_blocked_limit_down,
    )?;
    m.set_item(
        "total_blocked_unilateral",
        res.metrics.total_blocked_unilateral,
    )?;
    m.set_item(
        "total_blocked_no_volume",
        res.metrics.total_blocked_no_volume,
    )?;
    m.set_item("total_blocked_roll", res.metrics.total_blocked_roll)?;
    m.set_item("forced_deleverage_days", res.metrics.forced_deleverage_days)?;
    m.set_item("is_bankrupt", res.metrics.is_bankrupt)?;
    out.set_item("metrics", m)?;

    Ok(out)
}

/// 执行 A 股持仓级向量化回测状态机（T+1、100 股整手买入/清仓零股、涨跌停阻断、停牌盯市、非对称税费）。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    target_weights,
    exec_price,
    close_price,
    can_buy_mask,
    can_sell_mask,
    is_suspended,
    benchmark_returns=None,
    init_cash=10000000.0,
    lot_size=100,
    t_plus_one=true,
    allow_short=false,
    commission_rate=0.0001,
    min_commission=5.0,
    stamp_duty_rate=0.0005,
    transfer_fee_rate=0.00001,
    slip_ticks=1.0,
    tick_size=0.01,
    slip_bps=0.0,
    flat_fee_rate=0.0,
    split_ratio=None,
    cash_dividend=None
))]
pub fn run_stock_backtest<'py>(
    py: Python<'py>,
    target_weights: PyReadonlyArray2<'_, f64>,
    exec_price: PyReadonlyArray2<'_, f64>,
    close_price: PyReadonlyArray2<'_, f64>,
    can_buy_mask: PyReadonlyArray2<'_, bool>,
    can_sell_mask: PyReadonlyArray2<'_, bool>,
    is_suspended: PyReadonlyArray2<'_, bool>,
    benchmark_returns: Option<PyReadonlyArray1<'_, f64>>,
    init_cash: f64,
    lot_size: i64,
    t_plus_one: bool,
    allow_short: bool,
    commission_rate: f64,
    min_commission: f64,
    stamp_duty_rate: f64,
    transfer_fee_rate: f64,
    slip_ticks: f64,
    tick_size: f64,
    slip_bps: f64,
    flat_fee_rate: f64,
    split_ratio: Option<PyReadonlyArray2<'_, f64>>,
    cash_dividend: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let w_mat = view_to_fortran_f64(target_weights.as_array());
    let ep_mat = view_to_fortran_f64(exec_price.as_array());
    let cp_mat = view_to_fortran_f64(close_price.as_array());
    let cb_mat = view_to_fortran_bool(can_buy_mask.as_array());
    let cs_mat = view_to_fortran_bool(can_sell_mask.as_array());
    let sp_mat = view_to_fortran_bool(is_suspended.as_array());
    let split = split_ratio.map(|v| v.as_array().to_owned());
    let dividend = cash_dividend.map(|v| v.as_array().to_owned());
    let bench_vec: Option<Vec<f64>> = benchmark_returns.map(|b| b.as_array().to_vec());

    let cfg = StockBacktestConfig {
        init_cash,
        lot_size,
        t_plus_one,
        allow_short,
        commission_rate,
        min_commission,
        stamp_duty_rate,
        transfer_fee_rate,
        slip_ticks,
        tick_size,
        slip_bps,
        flat_fee_rate,
    };

    let res = py
        .allow_threads(move || {
            run_stock_backtest_with_actions(
                &w_mat,
                &ep_mat,
                &cp_mat,
                &cb_mat,
                &cs_mat,
                &sp_mat,
                bench_vec.as_deref(),
                &cfg,
                split.as_ref(),
                dividend.as_ref(),
            )
        })
        .map_err(CoreError::Backtest)?;

    stock_result_dict(py, res)
}

fn stock_result_dict(py: Python<'_>, res: StockBacktestResult) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new_bound(py);
    out.set_item(
        "actual_weights",
        PyArray2::from_owned_array_bound(py, res.actual_weights),
    )?;
    out.set_item(
        "valuation_prices",
        PyArray2::from_owned_array_bound(py, res.valuation_prices),
    )?;
    out.set_item("holding_pnl", PyArray1::from_vec_bound(py, res.holding_pnl))?;
    out.set_item("trading_pnl", PyArray1::from_vec_bound(py, res.trading_pnl))?;
    out.set_item(
        "trading_timing_gap",
        PyArray1::from_vec_bound(py, res.trading_timing_gap),
    )?;
    out.set_item("unfilled_orders", order_dicts(py, res.unfilled_orders)?)?;
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item("returns", PyArray1::from_vec_bound(py, res.returns))?;
    out.set_item("cash", PyArray1::from_vec_bound(py, res.cash))?;
    out.set_item("leverage", PyArray1::from_vec_bound(py, res.leverage))?;
    out.set_item("gross_pnl", PyArray1::from_vec_bound(py, res.gross_pnl))?;
    out.set_item("net_pnl", PyArray1::from_vec_bound(py, res.net_pnl))?;
    out.set_item("fee", PyArray1::from_vec_bound(py, res.fee))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;
    out.set_item("tax", PyArray1::from_vec_bound(py, res.tax))?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item(
        "blocked_orders",
        PyArray1::from_vec_bound(py, res.blocked_orders),
    )?;
    out.set_item("blocked_t1", PyArray1::from_vec_bound(py, res.blocked_t1))?;
    out.set_item(
        "blocked_susp",
        PyArray1::from_vec_bound(py, res.blocked_susp),
    )?;
    out.set_item(
        "blocked_limit",
        PyArray1::from_vec_bound(py, res.blocked_limit),
    )?;
    out.set_item(
        "excess_returns",
        PyArray1::from_vec_bound(py, res.excess_returns),
    )?;
    out.set_item(
        "positions",
        PyArray2::from_owned_array_bound(py, res.positions),
    )?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.metrics.total_return)?;
    m.set_item("annual_return", res.metrics.annual_return)?;
    m.set_item("annual_volatility", res.metrics.annual_volatility)?;
    m.set_item("sharpe", res.metrics.sharpe)?;
    m.set_item("sortino", res.metrics.sortino)?;
    m.set_item("calmar", res.metrics.calmar)?;
    m.set_item("max_drawdown", res.metrics.max_drawdown)?;
    m.set_item("max_drawdown_days", res.metrics.max_drawdown_days)?;
    m.set_item("win_rate", res.metrics.win_rate)?;
    m.set_item("profit_loss_ratio", res.metrics.profit_loss_ratio)?;
    m.set_item("daily_turnover_mean", res.metrics.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.metrics.annual_turnover)?;
    m.set_item("total_fees", res.metrics.total_fees)?;
    m.set_item("total_slippage", res.metrics.total_slippage)?;
    m.set_item("total_tax", res.metrics.total_tax)?;
    m.set_item("total_blocked_orders", res.metrics.total_blocked_orders)?;
    m.set_item("total_blocked_t1", res.metrics.total_blocked_t1)?;
    m.set_item("total_blocked_susp", res.metrics.total_blocked_susp)?;
    m.set_item("total_blocked_limit", res.metrics.total_blocked_limit)?;
    m.set_item("max_leverage", res.metrics.max_leverage)?;
    m.set_item("stat_start", res.metrics.stat_start)?;
    m.set_item("n_active_days", res.metrics.n_active_days)?;
    m.set_item("metrics_schema_version", "active_v1")?;
    let aliases = PyDict::new_bound(py);
    aliases.set_item("annual_excess_return", "annualized_active_return")?;
    aliases.set_item("excess_sharpe", "information_ratio")?;
    m.set_item("metric_aliases", aliases)?;
    m.set_item("benchmark_available", res.metrics.benchmark_available)?;
    m.set_item(
        "annualized_active_return",
        res.metrics.annualized_active_return,
    )?;
    m.set_item(
        "annualized_relative_return",
        res.metrics.annualized_relative_return,
    )?;
    m.set_item("tracking_error", res.metrics.tracking_error)?;
    m.set_item("information_ratio", res.metrics.information_ratio)?;
    m.set_item("active_max_drawdown", res.metrics.active_max_drawdown)?;
    m.set_item("additive_max_drawdown", res.metrics.additive_max_drawdown)?;
    m.set_item("bench_total_return", res.metrics.bench_total_return)?;
    m.set_item("bench_annual_return", res.metrics.bench_annual_return)?;
    m.set_item("annual_excess_return", res.metrics.annual_excess_return)?;
    m.set_item("excess_sharpe", res.metrics.excess_sharpe)?;
    out.set_item("metrics", m)?;

    Ok(out)
}

fn order_dicts(py: Python<'_>, orders: Vec<UnfilledOrder>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    orders
        .into_iter()
        .map(|order| {
            let out = PyDict::new_bound(py);
            out.set_item("day", order.day)?;
            out.set_item("symbol_idx", order.symbol_idx)?;
            out.set_item("side", order.side)?;
            out.set_item("requested_shares", order.requested_shares)?;
            out.set_item("filled_shares", order.filled_shares)?;
            out.set_item("unfilled_shares", order.unfilled_shares)?;
            out.set_item("reason", order.reason)?;
            Ok(out)
        })
        .collect()
}

fn step_dict(py: Python<'_>, row: StockStepResult) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new_bound(py);
    out.set_item("day", row.day)?;
    out.set_item("equity", row.equity)?;
    out.set_item("returns", row.returns)?;
    out.set_item("cash", row.cash)?;
    out.set_item("leverage", row.leverage)?;
    out.set_item("gross_pnl", row.gross_pnl)?;
    out.set_item("holding_pnl", row.holding_pnl)?;
    out.set_item("trading_pnl", row.trading_pnl)?;
    out.set_item("trading_timing_gap", row.trading_timing_gap)?;
    out.set_item("net_pnl", row.net_pnl)?;
    out.set_item("fee", row.fee)?;
    out.set_item("slippage", row.slippage)?;
    out.set_item("tax", row.tax)?;
    out.set_item("turnover", row.turnover)?;
    out.set_item("blocked_orders", row.blocked_orders)?;
    out.set_item("blocked_t1", row.blocked_t1)?;
    out.set_item("blocked_susp", row.blocked_susp)?;
    out.set_item("blocked_limit", row.blocked_limit)?;
    out.set_item("shares", PyArray1::from_vec_bound(py, row.shares))?;
    out.set_item(
        "actual_weights",
        PyArray1::from_vec_bound(py, row.actual_weights),
    )?;
    out.set_item(
        "valuation_prices",
        PyArray1::from_vec_bound(py, row.valuation_prices),
    )?;
    out.set_item("unfilled_orders", order_dicts(py, row.unfilled_orders)?)?;
    Ok(out)
}

fn snapshot<'py, T: Element + Copy>(py: Python<'py>, values: &[T]) -> Bound<'py, PyArray1<T>> {
    let array = PyArray1::from_slice_bound(py, values);
    array.readwrite().make_nonwriteable();
    array
}

#[pyclass(name = "StockLedger")]
pub struct PyStockLedger {
    ledger: StockLedger,
}

#[pymethods]
impl PyStockLedger {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        init_close_price, init_exec_price, init_is_suspended,
        init_cash=10000000.0,
        lot_size=100,
        t_plus_one=true,
        allow_short=false,
        commission_rate=0.0001,
        min_commission=5.0,
        stamp_duty_rate=0.0005,
        transfer_fee_rate=0.00001,
        slip_ticks=1.0,
        tick_size=0.01,
        slip_bps=0.0,
        flat_fee_rate=0.0,
        init_shares=None, init_locked_shares=None
    ))]
    fn new(
        init_close_price: PyReadonlyArray1<'_, f64>,
        init_exec_price: PyReadonlyArray1<'_, f64>,
        init_is_suspended: PyReadonlyArray1<'_, bool>,
        init_cash: f64,
        lot_size: i64,
        t_plus_one: bool,
        allow_short: bool,
        commission_rate: f64,
        min_commission: f64,
        stamp_duty_rate: f64,
        transfer_fee_rate: f64,
        slip_ticks: f64,
        tick_size: f64,
        slip_bps: f64,
        flat_fee_rate: f64,
        init_shares: Option<PyReadonlyArray1<'_, i64>>,
        init_locked_shares: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let cfg = StockBacktestConfig {
            init_cash,
            lot_size,
            t_plus_one,
            allow_short,
            commission_rate,
            min_commission,
            stamp_duty_rate,
            transfer_fee_rate,
            slip_ticks,
            tick_size,
            slip_bps,
            flat_fee_rate,
        };

        let ledger = StockLedger::new(
            &init_close_price.as_array().to_vec(),
            &init_exec_price.as_array().to_vec(),
            &init_is_suspended.as_array().to_vec(),
            cfg,
            init_shares.map(|v| v.as_array().to_vec()).as_deref(),
            init_locked_shares.map(|v| v.as_array().to_vec()).as_deref(),
        )
        .map_err(CoreError::Backtest)?;
        Ok(Self { ledger })
    }

    #[getter]
    fn n_symbols(&self) -> usize {
        self.ledger.current().shares.len()
    }

    #[getter]
    fn day_index(&self) -> usize {
        self.ledger.current().day
    }

    #[getter]
    fn cash(&self) -> f64 {
        self.ledger.current().cash
    }

    #[getter]
    fn equity(&self) -> f64 {
        self.ledger.current().equity
    }

    #[getter]
    fn shares<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        snapshot(py, &self.ledger.current().shares)
    }

    #[getter]
    fn actual_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        snapshot(py, &self.ledger.current().actual_weights)
    }

    #[getter]
    fn valuation_prices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        snapshot(py, &self.ledger.current().valuation_prices)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target_weights, exec_price, close_price, can_buy_mask, can_sell_mask, is_suspended, split_ratio=None, cash_dividend=None, same_day=false))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        target_weights: PyReadonlyArray1<'_, f64>,
        exec_price: PyReadonlyArray1<'_, f64>,
        close_price: PyReadonlyArray1<'_, f64>,
        can_buy_mask: PyReadonlyArray1<'_, bool>,
        can_sell_mask: PyReadonlyArray1<'_, bool>,
        is_suspended: PyReadonlyArray1<'_, bool>,
        split_ratio: Option<PyReadonlyArray1<'_, f64>>,
        cash_dividend: Option<PyReadonlyArray1<'_, f64>>,
        same_day: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let weights = target_weights.as_array().to_vec();
        let exec = exec_price.as_array().to_vec();
        let close = close_price.as_array().to_vec();
        let buy = can_buy_mask.as_array().to_vec();
        let sell = can_sell_mask.as_array().to_vec();
        let suspended = is_suspended.as_array().to_vec();
        let split = split_ratio.map(|v| v.as_array().to_vec());
        let dividend = cash_dividend.map(|v| v.as_array().to_vec());
        let row = py
            .allow_threads(|| {
                self.ledger.step(
                    &weights,
                    &exec,
                    &close,
                    &buy,
                    &sell,
                    &suspended,
                    split.as_deref(),
                    dividend.as_deref(),
                    same_day,
                )
            })
            .map_err(CoreError::Backtest)?;
        step_dict(py, row)
    }

    #[pyo3(signature = (benchmark_returns=None))]
    fn finalize<'py>(
        &self,
        py: Python<'py>,
        benchmark_returns: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let benchmark = benchmark_returns.map(|v| v.as_array().to_vec());
        let res = py
            .allow_threads(|| self.ledger.finalize(benchmark.as_deref()))
            .map_err(CoreError::Backtest)?;
        stock_result_dict(py, res)
    }
}
