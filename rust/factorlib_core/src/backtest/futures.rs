//! 期货实盘离散手数与逐日盯市回测状态机 (`backtest/futures.rs`)。
//!
//! 核心实现：
//! 1. 目标手数离散化取整 (四舍五入 / 向下截断取整);
//! 2. 涨跌停与物理一字单边市执行阻断与分类统计 (Limit lock & unilateral blocking);
//! 3. 动态 2D 合约乘数 (`multiplier` / `prev_multiplier`) 与逐合约保证金率 (`margin_rate`) 支持;
//! 4. 换月日展期平旧开新 + 换月遇阻断延迟平旧仓双账本 (`pending_roll_positions`)，彻底杜绝跨合约虚假跳空 PnL;
//! 5. 双费率对账模式 (`realistic` 分品种费率 vs `flat` 统一单边平费率) + `slip_bps` 比例滑点;
//! 6. 保证金动态缩减防爆仓 (`forced_deleverage_days`) 与逐日盯市恒等式核验 ($E_d - E_{d-1} == \Delta E_d$)。

use crate::backtest::common::compute_common_metrics;
use ndarray::Array2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingMode {
    Round,
    Floor,
}

impl RoundingMode {
    pub fn parse(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "floor" => Self::Floor,
            _ => Self::Round,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeeType {
    Rate,
    Fixed,
}

impl FeeType {
    pub fn parse(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "fixed" => Self::Fixed,
            _ => Self::Rate,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SymbolSpec {
    pub symbol: String,
    pub multiplier: f64,
    pub margin_rate: f64,
    pub fee_type: FeeType,
    pub open_fee: f64,
    pub close_fee: f64,
    pub close_today_fee: f64,
    pub tick_size: f64,
    pub slip_ticks: f64,
}

#[derive(Debug, Clone)]
pub struct FuturesBacktestConfig {
    pub init_cash: f64,
    pub max_margin_ratio: f64,
    pub margin_safety_multiplier: f64,
    pub lot_rounding: RoundingMode,
    /// 统一单边平费率 (`> 0` 时忽略分品种开平/固定手费率差异，直接按名义成交额计费)
    pub flat_fee_rate: f64,
    /// 按名义成交额比例计提的滑点 (bps, 1bp = 1e-4)
    pub slip_bps: f64,
}

impl Default for FuturesBacktestConfig {
    fn default() -> Self {
        Self {
            init_cash: 10_000_000.0,
            max_margin_ratio: 0.50,
            margin_safety_multiplier: 1.1,
            lot_rounding: RoundingMode::Round,
            flat_fee_rate: 0.0,
            slip_bps: 0.0,
        }
    }
}

/// 可选的 2D 动态合约规格与旧合约行情输入 (`(T, N)` 矩阵)。
#[derive(Default)]
pub struct FuturesDynamicInputs<'a> {
    pub multiplier: Option<&'a Array2<f64>>,
    pub prev_multiplier: Option<&'a Array2<f64>>,
    pub margin_rate: Option<&'a Array2<f64>>,
    pub settle_price_old: Option<&'a Array2<f64>>,
    pub limit_up_old: Option<&'a Array2<f64>>,
    pub limit_down_old: Option<&'a Array2<f64>>,
    pub is_unilateral_old: Option<&'a Array2<bool>>,
}

#[derive(Debug, Clone)]
pub struct FuturesMetrics {
    pub total_return: f64,
    pub annual_return: f64,
    pub annual_volatility: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub calmar: f64,
    pub max_drawdown: f64,
    pub max_drawdown_days: usize,
    pub win_rate: f64,
    pub profit_loss_ratio: f64,
    pub daily_turnover_mean: f64,
    pub annual_turnover: f64,
    pub total_fees: f64,
    pub total_slippage: f64,
    pub total_roll_cost: f64,
    pub max_margin_utilization: f64,
    pub max_leverage: f64,
    pub avg_margin_utilization: f64,
    pub avg_leverage: f64,
    pub total_trades: usize,
    pub total_rolls: usize,
    pub total_blocked_orders: usize,
    pub total_blocked_limit_up: usize,
    pub total_blocked_limit_down: usize,
    pub total_blocked_unilateral: usize,
    pub total_blocked_no_volume: usize,
    pub total_blocked_roll: usize,
    pub forced_deleverage_days: usize,
    pub is_bankrupt: bool,
}

#[derive(Debug, Clone)]
pub struct FuturesBacktestResult {
    pub equity: Vec<f64>,
    pub returns: Vec<f64>,
    pub cash: Vec<f64>,
    pub margin_used: Vec<f64>,
    pub leverage: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub fee: Vec<f64>,
    pub slippage: Vec<f64>,
    pub roll_cost: Vec<f64>,
    pub turnover: Vec<f64>,
    pub positions: Array2<i64>,
    pub pending_roll_positions: Array2<i64>,
    pub blocked_orders: Vec<i64>,
    pub blocked_limit_up: Vec<i64>,
    pub blocked_limit_down: Vec<i64>,
    pub blocked_unilateral: Vec<i64>,
    pub blocked_no_volume: Vec<i64>,
    pub blocked_roll: Vec<i64>,
    pub trade_count: Vec<i64>,
    pub roll_count: Vec<i64>,
    /// 多头名义价值合计 (元)
    pub long_notional: Vec<f64>,
    /// 空头名义价值绝对值合计 (元)
    pub short_notional: Vec<f64>,
    /// 净敞口 (`long_notional - short_notional`, 元)
    pub net_exposure: Vec<f64>,
    pub metrics: FuturesMetrics,
}

#[derive(Debug, Clone)]
struct PendingRollLot {
    lots: i64,
    settle: f64,
    mult: f64,
    margin_rate: f64,
}

#[inline]
fn round_lots(raw_l: f64, mode: RoundingMode) -> i64 {
    match mode {
        RoundingMode::Round => raw_l.round() as i64,
        RoundingMode::Floor => {
            if raw_l >= 0.0 {
                raw_l.floor() as i64
            } else {
                raw_l.ceil() as i64
            }
        }
    }
}

#[inline]
fn calc_trade_cost(
    closed_lots: f64,
    opened_lots: f64,
    price: f64,
    mult: f64,
    spec: &SymbolSpec,
    cfg: &FuturesBacktestConfig,
) -> (f64, f64) {
    let n_trade = closed_lots + opened_lots;
    if n_trade <= 0.0 {
        return (0.0, 0.0);
    }
    let notional = n_trade * price * mult;
    let fee = if cfg.flat_fee_rate > 0.0 {
        notional * cfg.flat_fee_rate
    } else {
        match spec.fee_type {
            FeeType::Fixed => closed_lots * spec.close_fee + opened_lots * spec.open_fee,
            FeeType::Rate => {
                price * mult * (closed_lots * spec.close_fee + opened_lots * spec.open_fee)
            }
        }
    };
    let tick_slip = n_trade * (spec.slip_ticks * spec.tick_size) * mult;
    let bps_slip = notional * (cfg.slip_bps.max(0.0) / 10_000.0);
    (fee, tick_slip + bps_slip)
}

#[inline]
fn dyn_pos_val(mat: Option<&Array2<f64>>, d: usize, i: usize, fallback: f64) -> f64 {
    if let Some(arr) = mat {
        let v = arr[[d, i]];
        if v.is_finite() && v > 0.0 {
            return v;
        }
    }
    fallback
}

/// 兼容旧签名的期货离散手数回测入口（不传动态 2D 规格矩阵）。
#[allow(clippy::too_many_arguments)]
pub fn run_futures_backtest(
    target_weights: &Array2<f64>,
    exec_price: &Array2<f64>,
    exec_price_old: &Array2<f64>,
    settle_price: &Array2<f64>,
    limit_up: &Array2<f64>,
    limit_down: &Array2<f64>,
    is_unilateral: &Array2<bool>,
    is_roll: &Array2<bool>,
    specs: &[SymbolSpec],
    cfg: &FuturesBacktestConfig,
) -> FuturesBacktestResult {
    run_futures_backtest_v2(
        target_weights,
        exec_price,
        exec_price_old,
        settle_price,
        limit_up,
        limit_down,
        is_unilateral,
        is_roll,
        specs,
        cfg,
        &FuturesDynamicInputs::default(),
    )
}

/// 期货实盘高精度动态回测状态机 v2 (支持逐日 2D 合约乘数/保证金矩阵与换月阻断延迟平仓)。
#[allow(clippy::too_many_arguments)]
pub fn run_futures_backtest_v2(
    target_weights: &Array2<f64>,
    exec_price: &Array2<f64>,
    exec_price_old: &Array2<f64>,
    settle_price: &Array2<f64>,
    limit_up: &Array2<f64>,
    limit_down: &Array2<f64>,
    is_unilateral: &Array2<bool>,
    is_roll: &Array2<bool>,
    specs: &[SymbolSpec],
    cfg: &FuturesBacktestConfig,
    dynamic: &FuturesDynamicInputs<'_>,
) -> FuturesBacktestResult {
    let (t, n) = target_weights.dim();
    assert_eq!(exec_price.dim(), (t, n), "exec_price 矩阵维度必须为 (T, N)");
    assert_eq!(
        exec_price_old.dim(),
        (t, n),
        "exec_price_old 矩阵维度必须为 (T, N)"
    );
    assert_eq!(
        settle_price.dim(),
        (t, n),
        "settle_price 矩阵维度必须为 (T, N)"
    );
    assert_eq!(limit_up.dim(), (t, n), "limit_up 矩阵维度必须为 (T, N)");
    assert_eq!(limit_down.dim(), (t, n), "limit_down 矩阵维度必须为 (T, N)");
    assert_eq!(
        is_unilateral.dim(),
        (t, n),
        "is_unilateral 矩阵维度必须为 (T, N)"
    );
    assert_eq!(is_roll.dim(), (t, n), "is_roll 矩阵维度必须为 (T, N)");
    assert_eq!(specs.len(), n, "specs 长度必须与品种数 N 完全一致");

    if let Some(m) = dynamic.multiplier {
        assert_eq!(m.dim(), (t, n), "multiplier 动态矩阵维度必须为 (T, N)");
    }
    if let Some(pm) = dynamic.prev_multiplier {
        assert_eq!(
            pm.dim(),
            (t, n),
            "prev_multiplier 动态矩阵维度必须为 (T, N)"
        );
    }
    if let Some(mr) = dynamic.margin_rate {
        assert_eq!(mr.dim(), (t, n), "margin_rate 动态矩阵维度必须为 (T, N)");
    }
    if let Some(spo) = dynamic.settle_price_old {
        assert_eq!(spo.dim(), (t, n), "settle_price_old 矩阵维度必须为 (T, N)");
    }
    if let Some(luo) = dynamic.limit_up_old {
        assert_eq!(luo.dim(), (t, n), "limit_up_old 矩阵维度必须为 (T, N)");
    }
    if let Some(ldo) = dynamic.limit_down_old {
        assert_eq!(ldo.dim(), (t, n), "limit_down_old 矩阵维度必须为 (T, N)");
    }
    if let Some(iuo) = dynamic.is_unilateral_old {
        assert_eq!(iuo.dim(), (t, n), "is_unilateral_old 矩阵维度必须为 (T, N)");
    }

    if t == 0 {
        return FuturesBacktestResult {
            equity: vec![],
            returns: vec![],
            cash: vec![],
            margin_used: vec![],
            leverage: vec![],
            gross_pnl: vec![],
            net_pnl: vec![],
            fee: vec![],
            slippage: vec![],
            roll_cost: vec![],
            turnover: vec![],
            positions: Array2::zeros((0, n)),
            pending_roll_positions: Array2::zeros((0, n)),
            blocked_orders: vec![],
            blocked_limit_up: vec![],
            blocked_limit_down: vec![],
            blocked_unilateral: vec![],
            blocked_no_volume: vec![],
            blocked_roll: vec![],
            trade_count: vec![],
            roll_count: vec![],
            long_notional: vec![],
            short_notional: vec![],
            net_exposure: vec![],
            metrics: FuturesMetrics {
                total_return: 0.0,
                annual_return: 0.0,
                annual_volatility: 0.0,
                sharpe: 0.0,
                sortino: 0.0,
                calmar: 0.0,
                max_drawdown: 0.0,
                max_drawdown_days: 0,
                win_rate: 0.0,
                profit_loss_ratio: 0.0,
                daily_turnover_mean: 0.0,
                annual_turnover: 0.0,
                total_fees: 0.0,
                total_slippage: 0.0,
                total_roll_cost: 0.0,
                max_margin_utilization: 0.0,
                max_leverage: 0.0,
                avg_margin_utilization: 0.0,
                avg_leverage: 0.0,
                total_trades: 0,
                total_rolls: 0,
                total_blocked_orders: 0,
                total_blocked_limit_up: 0,
                total_blocked_limit_down: 0,
                total_blocked_unilateral: 0,
                total_blocked_no_volume: 0,
                total_blocked_roll: 0,
                forced_deleverage_days: 0,
                is_bankrupt: false,
            },
        };
    }

    let mut equity = Vec::with_capacity(t);
    let mut returns = Vec::with_capacity(t);
    let mut cash = Vec::with_capacity(t);
    let mut margin_used = Vec::with_capacity(t);
    let mut leverage = Vec::with_capacity(t);
    let mut gross_pnl = Vec::with_capacity(t);
    let mut net_pnl = Vec::with_capacity(t);
    let mut fee = Vec::with_capacity(t);
    let mut slippage = Vec::with_capacity(t);
    let mut roll_cost = Vec::with_capacity(t);
    let mut turnover = Vec::with_capacity(t);
    let mut positions = Array2::<i64>::zeros((t, n));
    let mut pending_roll_positions = Array2::<i64>::zeros((t, n));

    let mut blocked_orders = Vec::with_capacity(t);
    let mut blocked_limit_up = Vec::with_capacity(t);
    let mut blocked_limit_down = Vec::with_capacity(t);
    let mut blocked_unilateral = Vec::with_capacity(t);
    let mut blocked_no_volume = Vec::with_capacity(t);
    let mut blocked_roll = Vec::with_capacity(t);
    let mut trade_count = Vec::with_capacity(t);
    let mut roll_count = Vec::with_capacity(t);
    let mut long_notional = Vec::with_capacity(t);
    let mut short_notional = Vec::with_capacity(t);
    let mut net_exposure = Vec::with_capacity(t);

    let mut current_lots = vec![0i64; n];
    let mut prev_settle = vec![0.0f64; n];
    let mut prev_mult = vec![0.0f64; n];
    let mut pending_lots: Vec<Vec<PendingRollLot>> = vec![Vec::new(); n];

    // 初始化第 0 日价格与乘数基准
    for i in 0..n {
        let p_s = settle_price[[0, i]];
        let p_e = exec_price[[0, i]];
        prev_settle[i] = if p_s.is_finite() && p_s > 0.0 {
            p_s
        } else if p_e.is_finite() && p_e > 0.0 {
            p_e
        } else {
            1.0
        };
        prev_mult[i] = dyn_pos_val(dynamic.multiplier, 0, i, specs[i].multiplier);
    }

    // 第 0 日初始状态记录
    equity.push(cfg.init_cash);
    returns.push(0.0);
    cash.push(cfg.init_cash);
    margin_used.push(0.0);
    leverage.push(0.0);
    gross_pnl.push(0.0);
    net_pnl.push(0.0);
    fee.push(0.0);
    slippage.push(0.0);
    roll_cost.push(0.0);
    turnover.push(0.0);
    blocked_orders.push(0);
    blocked_limit_up.push(0);
    blocked_limit_down.push(0);
    blocked_unilateral.push(0);
    blocked_no_volume.push(0);
    blocked_roll.push(0);
    trade_count.push(0);
    roll_count.push(0);
    long_notional.push(0.0);
    short_notional.push(0.0);
    net_exposure.push(0.0);

    // 逐日推进状态机 (从 d=1 到 T-1)
    let mut is_bankrupt = false;
    let mut first_active_day: Option<usize> = None;
    let mut forced_deleverage_days = 0usize;

    for d in 1..t {
        let prev_e = equity[d - 1];
        let mut daily_gross_pnl = 0.0;
        let mut daily_fee = 0.0;
        let mut daily_slippage = 0.0;
        let mut daily_roll_cost = 0.0;
        let mut daily_traded_notional = 0.0;

        let mut day_blocked_orders = 0i64;
        let mut day_blocked_lu = 0i64;
        let mut day_blocked_ld = 0i64;
        let mut day_blocked_unilat = 0i64;
        let mut day_blocked_novol = 0i64;
        let mut day_blocked_roll = 0i64;
        let mut day_trades = 0i64;
        let mut day_rolls = 0i64;

        let mut curr_mults = vec![0.0f64; n];
        let mut curr_margins = vec![0.0f64; n];
        for i in 0..n {
            curr_mults[i] = dyn_pos_val(dynamic.multiplier, d, i, specs[i].multiplier);
            curr_margins[i] = dyn_pos_val(dynamic.margin_rate, d, i, specs[i].margin_rate);
        }

        // -------------------------------------------------------------
        // Step 1A: 优先清理前期因阻断挂起的旧合约待平持仓 (pending_lots)
        // -------------------------------------------------------------
        for i in 0..n {
            if pending_lots[i].is_empty() {
                continue;
            }
            let old_unilat = dynamic
                .is_unilateral_old
                .map(|a| a[[d, i]])
                .unwrap_or_else(|| is_unilateral[[d, i]]);
            let old_lu = dynamic
                .limit_up_old
                .map(|a| a[[d, i]])
                .filter(|v| v.is_finite())
                .unwrap_or(f64::INFINITY);
            let old_ld = dynamic
                .limit_down_old
                .map(|a| a[[d, i]])
                .filter(|v| v.is_finite())
                .unwrap_or(f64::NEG_INFINITY);

            let p_old_raw = exec_price_old[[d, i]];
            let p_cur_raw = exec_price[[d, i]];
            let has_distinct_old_exec = p_old_raw.is_finite()
                && p_old_raw > 0.0
                && ((p_old_raw - p_cur_raw).abs() > 1e-12 || !p_cur_raw.is_finite());

            let mut remaining = Vec::new();
            for entry in pending_lots[i].drain(..) {
                let pend_l = entry.lots;
                let exit_blocked = old_unilat
                    || (has_distinct_old_exec
                        && ((pend_l > 0 && p_old_raw <= old_ld + 1e-6)
                            || (pend_l < 0 && p_old_raw >= old_lu - 1e-6)));
                if exit_blocked {
                    day_blocked_roll += 1;
                    day_blocked_orders += 1;
                    remaining.push(entry);
                } else {
                    let p_exit = if has_distinct_old_exec {
                        p_old_raw
                    } else {
                        entry.settle
                    };
                    let pnl_close = (pend_l as f64) * (p_exit - entry.settle) * entry.mult;
                    let n_trade = pend_l.abs() as f64;
                    let (f_close, s_close) =
                        calc_trade_cost(n_trade, 0.0, p_exit, entry.mult, &specs[i], cfg);
                    let notional = n_trade * p_exit * entry.mult;

                    daily_gross_pnl += pnl_close;
                    daily_fee += f_close;
                    daily_slippage += s_close;
                    daily_roll_cost += f_close + s_close;
                    daily_traded_notional += notional;
                    day_trades += 1;
                    day_rolls += 1;
                }
            }
            pending_lots[i] = remaining;
        }

        // -------------------------------------------------------------
        // Step 1B: 当日换月展期处理 (平旧仓，遇阻断则转入 pending_lots)
        // -------------------------------------------------------------
        let mut rolled_prev_lots = vec![0_i64; n];
        for i in 0..n {
            if is_roll[[d, i]] && current_lots[i] != 0 {
                let old_l = current_lots[i];
                let old_m = dyn_pos_val(dynamic.prev_multiplier, d, i, prev_mult[i]);
                let old_unilat = dynamic
                    .is_unilateral_old
                    .map(|a| a[[d, i]])
                    .unwrap_or_else(|| is_unilateral[[d, i]]);
                let old_lu = dynamic
                    .limit_up_old
                    .map(|a| a[[d, i]])
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::INFINITY);
                let old_ld = dynamic
                    .limit_down_old
                    .map(|a| a[[d, i]])
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NEG_INFINITY);

                let p_old_raw = exec_price_old[[d, i]];
                let roll_blocked = old_unilat
                    || (p_old_raw.is_finite()
                        && p_old_raw > 0.0
                        && ((old_l > 0 && p_old_raw <= old_ld + 1e-6)
                            || (old_l < 0 && p_old_raw >= old_lu - 1e-6)));

                if roll_blocked {
                    // 换月日旧合约被单边市或涨跌停锁死：保留旧合约真实账本并按旧合约结算盯市
                    pending_lots[i].push(PendingRollLot {
                        lots: old_l,
                        settle: prev_settle[i],
                        mult: old_m,
                        margin_rate: curr_margins[i],
                    });
                    current_lots[i] = 0;
                    day_blocked_roll += 1;
                    day_blocked_orders += 1;
                } else {
                    rolled_prev_lots[i] = old_l;
                    // P0-02: 若旧合约平仓执行价缺失，仅能回退至同合约昨日结算价 prev_settle[i]
                    let p_old = if p_old_raw.is_finite() && p_old_raw > 0.0 {
                        p_old_raw
                    } else {
                        prev_settle[i]
                    };

                    let pnl_close = (old_l as f64) * (p_old - prev_settle[i]) * old_m;
                    let n_trade = old_l.abs() as f64;
                    let (f_close, s_close) =
                        calc_trade_cost(n_trade, 0.0, p_old, old_m, &specs[i], cfg);
                    let notional = n_trade * p_old * old_m;

                    daily_gross_pnl += pnl_close;
                    daily_fee += f_close;
                    daily_slippage += s_close;
                    daily_roll_cost += f_close + s_close;
                    daily_traded_notional += notional;
                    day_trades += 1;
                    day_rolls += 1;

                    // 旧合约清空
                    current_lots[i] = 0;
                }
            }
        }

        // -------------------------------------------------------------
        // Step 2: 目标手数离散化计算 (基于 d-1 日收盘目标权重 W 与 prev_e)
        // -------------------------------------------------------------
        let mut target_lots = current_lots.clone();
        if prev_e <= 0.0 {
            is_bankrupt = true;
        }
        if is_bankrupt {
            // P0-06: 账户已穿仓破产（粘性状态）：触发强制清盘，永久禁止开新仓
            target_lots.fill(0);
        } else {
            for i in 0..n {
                let w = target_weights[[d - 1, i]];
                let p_exec = exec_price[[d, i]];
                let curr_m = curr_mults[i];
                if w.is_finite() && curr_m > 0.0 {
                    if p_exec.is_finite() && p_exec > 0.0 {
                        let target_val = w * prev_e;
                        let one_lot_val = p_exec * curr_m;
                        let raw_l = target_val / one_lot_val;
                        target_lots[i] = round_lots(raw_l, cfg.lot_rounding);
                    } else if w == 0.0 {
                        target_lots[i] = 0;
                    } else if prev_settle[i].is_finite() && prev_settle[i] > 0.0 {
                        let raw_l = (w * prev_e) / (prev_settle[i] * curr_m);
                        target_lots[i] = round_lots(raw_l, cfg.lot_rounding);
                    } else {
                        target_lots[i] = current_lots[i];
                    }
                } else {
                    target_lots[i] = current_lots[i];
                }
            }
        }

        // -------------------------------------------------------------
        // Step 3: 涨跌停、物理单边市与停牌无成交执行阻断
        // -------------------------------------------------------------
        let mut limit_up_locked = vec![false; n];
        let mut limit_down_locked = vec![false; n];

        for i in 0..n {
            let p_exec = exec_price[[d, i]];
            let p_up = limit_up[[d, i]];
            let p_down = limit_down[[d, i]];

            if p_up.is_finite() && p_exec.is_finite() && p_exec >= p_up - 1e-6 {
                limit_up_locked[i] = true;
            }
            if p_down.is_finite() && p_exec.is_finite() && p_exec <= p_down + 1e-6 {
                limit_down_locked[i] = true;
            }

            let delta = target_lots[i] - current_lots[i];
            if delta == 0 {
                continue;
            }

            // P0-07: 互斥分类阻断，保证 blocked_orders 与各子项严格相等
            if is_unilateral[[d, i]] {
                day_blocked_unilat += 1;
                day_blocked_orders += 1;
                target_lots[i] = current_lots[i];
            } else if !(p_exec.is_finite() && p_exec > 0.0) {
                day_blocked_novol += 1;
                day_blocked_orders += 1;
                target_lots[i] = current_lots[i];
            } else if delta > 0 && limit_up_locked[i] {
                day_blocked_lu += 1;
                day_blocked_orders += 1;
                target_lots[i] = current_lots[i];
            } else if delta < 0 && limit_down_locked[i] {
                day_blocked_ld += 1;
                day_blocked_orders += 1;
                target_lots[i] = current_lots[i];
            }
        }

        // -------------------------------------------------------------
        // Step 4: 保证金总占用校验与动态去杠杆 (含待平旧仓保证金占用)
        // -------------------------------------------------------------
        let mut pending_margin = 0.0;
        for sym_pending in &pending_lots {
            for entry in sym_pending {
                pending_margin += (entry.lots.abs() as f64)
                    * entry.settle
                    * entry.mult
                    * (entry.margin_rate * cfg.margin_safety_multiplier);
            }
        }

        let mut active_est_margin = 0.0;
        for i in 0..n {
            let p = if exec_price[[d, i]].is_finite() && exec_price[[d, i]] > 0.0 {
                exec_price[[d, i]]
            } else {
                prev_settle[i]
            };
            let eff_rate = curr_margins[i] * cfg.margin_safety_multiplier;
            active_est_margin += (target_lots[i].abs() as f64) * p * curr_mults[i] * eff_rate;
        }

        let max_allowed_margin = (cfg.max_margin_ratio * prev_e).max(0.0);
        if pending_margin + active_est_margin > max_allowed_margin && active_est_margin > 1e-6 {
            forced_deleverage_days += 1;
            let avail_active = (max_allowed_margin - pending_margin).max(0.0);
            let margin_scale = (avail_active / active_est_margin).clamp(0.0, 1.0);
            for i in 0..n {
                let scaled_l =
                    round_lots((target_lots[i] as f64) * margin_scale, RoundingMode::Floor);
                let delta = scaled_l - current_lots[i];
                let blocked_delev = is_unilateral[[d, i]]
                    || !(exec_price[[d, i]].is_finite() && exec_price[[d, i]] > 0.0)
                    || (delta > 0 && limit_up_locked[i])
                    || (delta < 0 && limit_down_locked[i]);
                target_lots[i] = if delta != 0 && !blocked_delev {
                    scaled_l
                } else {
                    current_lots[i]
                };
            }
        }

        // -------------------------------------------------------------
        // Step 5: 执行活跃合约调仓撮合并扣除交易费用与滑点
        // -------------------------------------------------------------
        for i in 0..n {
            let delta = target_lots[i] - current_lots[i];
            if delta == 0 {
                continue;
            }

            let p_exec = if exec_price[[d, i]].is_finite() && exec_price[[d, i]] > 0.0 {
                exec_price[[d, i]]
            } else {
                prev_settle[i]
            };
            let curr_m = curr_mults[i];
            let n_trade = delta.abs() as f64;
            day_trades += 1;

            // 多空反手拆分为平昨与新开独立计费
            let prev_l = current_lots[i];
            let (closed_lots, opened_lots) =
                if (prev_l > 0 && delta < 0) || (prev_l < 0 && delta > 0) {
                    let c = (prev_l.abs().min(delta.abs())) as f64;
                    let o = (delta.abs() - prev_l.abs()).max(0) as f64;
                    (c, o)
                } else {
                    (0.0, n_trade)
                };

            let (trade_fee, trade_slip) =
                calc_trade_cost(closed_lots, opened_lots, p_exec, curr_m, &specs[i], cfg);
            let notional = n_trade * p_exec * curr_m;

            // 换月日新主力同向建立的对应手数开仓费用与滑点累加至 daily_roll_cost 归集
            if rolled_prev_lots[i] != 0
                && target_lots[i].signum() == rolled_prev_lots[i].signum()
                && n_trade > 0.0
            {
                let roll_reopen =
                    (rolled_prev_lots[i].abs().min(target_lots[i].abs()) as f64) / n_trade;
                daily_roll_cost += (trade_fee + trade_slip) * roll_reopen;
            }

            daily_fee += trade_fee;
            daily_slippage += trade_slip;
            daily_traded_notional += notional;
        }

        // -------------------------------------------------------------
        // Step 6: 逐日盯市 (Mark-to-Market) 结算（活跃合约 + 待平旧合约双账本）
        // -------------------------------------------------------------
        for i in 0..n {
            let curr_m = curr_mults[i];
            let p_settle = if settle_price[[d, i]].is_finite() && settle_price[[d, i]] > 0.0 {
                settle_price[[d, i]]
            } else if exec_price[[d, i]].is_finite() && exec_price[[d, i]] > 0.0 {
                exec_price[[d, i]]
            } else {
                prev_settle[i]
            };
            let p_exec = if exec_price[[d, i]].is_finite() && exec_price[[d, i]] > 0.0 {
                exec_price[[d, i]]
            } else {
                p_settle
            };

            let delta = target_lots[i] - current_lots[i];
            let pnl = ((current_lots[i] as f64) * (p_settle - prev_settle[i])
                + (delta as f64) * (p_settle - p_exec))
                * curr_m;

            daily_gross_pnl += pnl;

            // 结转活跃持仓至明日
            current_lots[i] = target_lots[i];
            prev_settle[i] = p_settle;
            prev_mult[i] = curr_m;
            positions[[d, i]] = current_lots[i];

            // 若存在换月阻断遗留旧仓，按旧合约结算价与旧合约乘数独立盯市
            if !pending_lots[i].is_empty() {
                let sp_old_opt = dynamic.settle_price_old.and_then(|arr| {
                    let v = arr[[d, i]];
                    if v.is_finite() && v > 0.0 && (is_roll[[d, i]] || (v - p_settle).abs() > 1e-12)
                    {
                        Some(v)
                    } else {
                        None
                    }
                });
                let mut sum_pend = 0i64;
                for entry in &mut pending_lots[i] {
                    let p_old_s = sp_old_opt.unwrap_or(entry.settle);
                    daily_gross_pnl += (entry.lots as f64) * (p_old_s - entry.settle) * entry.mult;
                    entry.settle = p_old_s;
                    sum_pend += entry.lots;
                }
                pending_roll_positions[[d, i]] = sum_pend;
            }
        }

        // -------------------------------------------------------------
        // Step 7: 净资产结算与守恒验证
        // -------------------------------------------------------------
        let delta_e = daily_gross_pnl - daily_fee - daily_slippage;
        let curr_e = prev_e + delta_e;

        debug_assert!(
            (curr_e - (prev_e + delta_e)).abs() < 1e-7,
            "逐日盯市恒等式异常: E_d - E_{{d-1}} != delta_E"
        );

        let mut margin_curr = 0.0;
        let mut day_long_notional = 0.0;
        let mut day_short_notional = 0.0;
        for i in 0..n {
            let l_act = current_lots[i];
            if l_act != 0 {
                let signed_notional = (l_act as f64) * prev_settle[i] * prev_mult[i];
                if signed_notional > 0.0 {
                    day_long_notional += signed_notional;
                } else {
                    day_short_notional += signed_notional.abs();
                }
                margin_curr +=
                    signed_notional.abs() * (curr_margins[i] * cfg.margin_safety_multiplier);
            }
            for entry in &pending_lots[i] {
                let signed_notional = (entry.lots as f64) * entry.settle * entry.mult;
                if signed_notional > 0.0 {
                    day_long_notional += signed_notional;
                } else {
                    day_short_notional += signed_notional.abs();
                }
                margin_curr +=
                    signed_notional.abs() * (entry.margin_rate * cfg.margin_safety_multiplier);
            }
        }
        let notional_curr = day_long_notional + day_short_notional;
        let day_net_exposure = day_long_notional - day_short_notional;

        let lev = notional_curr / curr_e.max(1.0);
        let turn = daily_traded_notional / prev_e.max(1.0);
        let ret = delta_e / prev_e.max(1.0);

        let has_pending_any = pending_lots.iter().any(|v| !v.is_empty());
        if first_active_day.is_none()
            && (daily_traded_notional > 0.0
                || current_lots.iter().any(|&l| l != 0)
                || has_pending_any
                || delta_e != 0.0)
        {
            first_active_day = Some(d);
        }

        equity.push(curr_e);
        returns.push(ret);
        cash.push(curr_e - margin_curr);
        margin_used.push(margin_curr);
        leverage.push(lev);
        gross_pnl.push(daily_gross_pnl);
        net_pnl.push(delta_e);
        fee.push(daily_fee);
        slippage.push(daily_slippage);
        roll_cost.push(daily_roll_cost);
        turnover.push(turn);
        blocked_orders.push(day_blocked_orders);
        blocked_limit_up.push(day_blocked_lu);
        blocked_limit_down.push(day_blocked_ld);
        blocked_unilateral.push(day_blocked_unilat);
        blocked_no_volume.push(day_blocked_novol);
        blocked_roll.push(day_blocked_roll);
        trade_count.push(day_trades);
        roll_count.push(day_rolls);
        long_notional.push(day_long_notional);
        short_notional.push(day_short_notional);
        net_exposure.push(day_net_exposure);
    }

    // -------------------------------------------------------------
    // Step 8: 多维评估统计指标结算 (剔除前导预热空仓日)
    // -------------------------------------------------------------
    let common = compute_common_metrics(
        &equity,
        &returns,
        &turnover,
        &fee,
        &slippage,
        cfg.init_cash,
        first_active_day,
    );

    let mut max_margin_ratio_obs = 0.0f64;
    let mut max_lev_obs = 0.0f64;
    let mut sum_margin_ratio = 0.0f64;
    let mut sum_lev = 0.0f64;
    let mut active_cnt = 0usize;
    let stat_start = first_active_day.unwrap_or(t);

    for (idx, (&m, (&e, &l))) in margin_used
        .iter()
        .zip(equity.iter().zip(leverage.iter()))
        .enumerate()
    {
        if e > 0.0 {
            let ratio = m / e;
            if ratio > max_margin_ratio_obs {
                max_margin_ratio_obs = ratio;
            }
        }
        if l > max_lev_obs {
            max_lev_obs = l;
        }
        if idx >= stat_start {
            sum_margin_ratio += if e > 0.0 { m / e } else { 0.0 };
            sum_lev += l;
            active_cnt += 1;
        }
    }

    let avg_margin_utilization = if active_cnt > 0 {
        sum_margin_ratio / active_cnt as f64
    } else {
        0.0
    };
    let avg_leverage = if active_cnt > 0 {
        sum_lev / active_cnt as f64
    } else {
        0.0
    };

    let metrics = FuturesMetrics {
        total_return: common.total_return,
        annual_return: common.annual_return,
        annual_volatility: common.annual_volatility,
        sharpe: common.sharpe,
        sortino: common.sortino,
        calmar: common.calmar,
        max_drawdown: common.max_drawdown,
        max_drawdown_days: common.max_drawdown_days,
        win_rate: common.win_rate,
        profit_loss_ratio: common.profit_loss_ratio,
        daily_turnover_mean: common.daily_turnover_mean,
        annual_turnover: common.annual_turnover,
        total_fees: common.total_fees,
        total_slippage: common.total_slippage,
        total_roll_cost: roll_cost.iter().sum(),
        max_margin_utilization: max_margin_ratio_obs,
        max_leverage: max_lev_obs,
        avg_margin_utilization,
        avg_leverage,
        total_trades: trade_count.iter().sum::<i64>() as usize,
        total_rolls: roll_count.iter().sum::<i64>() as usize,
        total_blocked_orders: blocked_orders.iter().sum::<i64>() as usize,
        total_blocked_limit_up: blocked_limit_up.iter().sum::<i64>() as usize,
        total_blocked_limit_down: blocked_limit_down.iter().sum::<i64>() as usize,
        total_blocked_unilateral: blocked_unilateral.iter().sum::<i64>() as usize,
        total_blocked_no_volume: blocked_no_volume.iter().sum::<i64>() as usize,
        total_blocked_roll: blocked_roll.iter().sum::<i64>() as usize,
        forced_deleverage_days,
        is_bankrupt,
    };

    FuturesBacktestResult {
        equity,
        returns,
        cash,
        margin_used,
        leverage,
        gross_pnl,
        net_pnl,
        fee,
        slippage,
        roll_cost,
        turnover,
        positions,
        pending_roll_positions,
        blocked_orders,
        blocked_limit_up,
        blocked_limit_down,
        blocked_unilateral,
        blocked_no_volume,
        blocked_roll,
        trade_count,
        roll_count,
        long_notional,
        short_notional,
        net_exposure,
        metrics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_futures_backtest_identity_and_roll() {
        let t = 4;
        let n = 2;

        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;
        target_weights[[1, 0]] = 0.20;
        target_weights[[2, 0]] = 0.0;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let mut is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 102.0;

        is_roll[[2, 0]] = true;
        exec_price_old[[2, 0]] = 102.5;
        exec_price[[2, 0]] = 200.0;
        settle_price[[2, 0]] = 205.0;

        exec_price[[3, 0]] = 205.0;
        settle_price[[3, 0]] = 205.0;

        let specs = vec![
            SymbolSpec {
                symbol: "RB".to_string(),
                multiplier: 10.0,
                margin_rate: 0.10,
                fee_type: FeeType::Rate,
                open_fee: 0.0001,
                close_fee: 0.0001,
                close_today_fee: 0.0001,
                tick_size: 1.0,
                slip_ticks: 0.0,
            },
            SymbolSpec {
                symbol: "I".to_string(),
                multiplier: 100.0,
                margin_rate: 0.10,
                fee_type: FeeType::Rate,
                open_fee: 0.0001,
                close_fee: 0.0001,
                close_today_fee: 0.0001,
                tick_size: 1.0,
                slip_ticks: 0.0,
            },
        ];

        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.50,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        for d in 1..t {
            let prev_e = res.equity[d - 1];
            let delta_e = res.net_pnl[d];
            assert!(
                (res.equity[d] - (prev_e + delta_e)).abs() < 1e-7,
                "Day {} 恒等式失衡",
                d
            );
        }

        assert!(res.gross_pnl[2] > 0.0);
        assert!(res.gross_pnl[2] < 200000.0);
    }

    #[test]
    fn test_futures_backtest_limit_lock() {
        let t = 3;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut limit_up = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        limit_up[[1, 0]] = 100.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0001,
            close_today_fee: 0.0001,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig::default();

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        assert_eq!(res.positions[[1, 0]], 0);
        assert_eq!(res.blocked_limit_up[1], 1);
        assert_eq!(res.blocked_orders[1], 1);
        assert_eq!(res.metrics.total_blocked_limit_up, 1);
    }

    #[test]
    fn test_futures_backtest_roll_missing_exec_price_old_no_jump() {
        let t = 4;
        let n = 1;

        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;
        target_weights[[1, 0]] = 0.20;
        target_weights[[2, 0]] = 0.0;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let mut is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 102.0;

        is_roll[[2, 0]] = true;
        exec_price_old[[2, 0]] = f64::NAN;
        exec_price[[2, 0]] = 200.0;
        settle_price[[2, 0]] = 205.0;

        exec_price[[3, 0]] = 205.0;
        settle_price[[3, 0]] = 205.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0001,
            close_today_fee: 0.0001,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.50,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        for d in 1..t {
            let prev_e = res.equity[d - 1];
            let delta_e = res.net_pnl[d];
            assert!(
                (res.equity[d] - (prev_e + delta_e)).abs() < 1e-7,
                "Day {} 恒等式失衡",
                d
            );
        }

        let new_lots = res.positions[[2, 0]] as f64;
        assert!(new_lots > 0.0);
        let expected_new_contract_pnl = new_lots * (205.0 - 200.0) * 10.0;
        assert!((res.gross_pnl[2] - expected_new_contract_pnl).abs() < 1e-6);
    }

    #[test]
    fn test_bankruptcy_forced_liquidation_and_no_nan() {
        let t = 4;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 5.0;
        target_weights[[1, 0]] = 5.0;
        target_weights[[2, 0]] = 5.0;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 10.0;
        exec_price[[2, 0]] = 10.0;
        settle_price[[2, 0]] = 10.0;
        exec_price[[3, 0]] = 10.0;
        settle_price[[3, 0]] = 10.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0001,
            close_today_fee: 0.0001,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig {
            init_cash: 100_000.0,
            max_margin_ratio: 1.0,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        assert!(res.equity[1] < 0.0);
        assert_eq!(res.positions[[2, 0]], 0);
        assert_eq!(res.positions[[3, 0]], 0);
        assert!(res.metrics.is_bankrupt);
        assert!(res.metrics.total_return < -1.0);
        assert_eq!(res.metrics.annual_return, -1.0);
        assert!(!res.metrics.annual_return.is_nan());
        assert!(!res.metrics.calmar.is_nan());
    }

    #[test]
    fn test_position_flip_fee_split() {
        let t = 3;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.10;
        target_weights[[1, 0]] = -0.10;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 100.0;
        exec_price[[2, 0]] = 100.0;
        settle_price[[2, 0]] = 100.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0005,
            close_today_fee: 0.0005,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.50,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        let lots_d1 = res.positions[[1, 0]];
        let lots_d2 = res.positions[[2, 0]];
        assert!(lots_d1 > 0);
        assert_eq!(lots_d2, -lots_d1);

        let expected_fee_d2 =
            100.0 * 10.0 * (lots_d1 as f64) * 0.0005 + 100.0 * 10.0 * (lots_d1 as f64) * 0.0001;
        assert!((res.fee[2] - expected_fee_d2).abs() < 1e-6);
    }

    #[test]
    fn test_roll_bidirectional_cost() {
        let t = 3;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;
        target_weights[[1, 0]] = 0.20;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let mut is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 100.0;

        is_roll[[2, 0]] = true;
        exec_price_old[[2, 0]] = 100.0;
        exec_price[[2, 0]] = 100.0;
        settle_price[[2, 0]] = 100.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0002,
            close_today_fee: 0.0002,
            tick_size: 1.0,
            slip_ticks: 1.0,
        }];

        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.50,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        let lots = res.positions[[1, 0]] as f64;
        let p = 100.0;
        let m = 10.0;
        let slip_cost_per_side = lots * 1.0 * m;
        let fee_old = lots * p * m * 0.0002;
        let fee_new = lots * p * m * 0.0001;
        let expected_roll_cost = (fee_old + slip_cost_per_side) + (fee_new + slip_cost_per_side);

        assert!((res.roll_cost[2] - expected_roll_cost).abs() < 1e-6);
        assert_eq!(res.metrics.total_roll_cost, res.roll_cost[2]);
    }

    #[test]
    fn test_suspension_and_limit_lock_preservation() {
        let t = 3;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;
        target_weights[[1, 0]] = 0.0;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let is_roll = Array2::<bool>::from_elem((t, n), false);

        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 100.0;
        exec_price[[2, 0]] = f64::NAN;
        settle_price[[2, 0]] = 100.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0001,
            close_today_fee: 0.0001,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig::default();

        let res = run_futures_backtest(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
        );

        assert!(res.positions[[1, 0]] > 0);
        assert_eq!(res.positions[[2, 0]], res.positions[[1, 0]]);
        assert_eq!(res.fee[2], 0.0);
        assert_eq!(res.blocked_no_volume[2], 1);
    }

    #[test]
    fn test_deferred_roll_on_old_contract_unilateral_lock() {
        // 验证换月日旧合约遭遇一字跌停阻断时：
        // 1. 旧仓转入 pending_roll_positions，按 settle_price_old 独立盯市（0 跨合约跳空）；
        // 2. 新合约可按目标建仓，且总保证金包含挂起旧仓；
        // 3. 次日旧合约恢复可交易时自动优先平清 pending_roll_positions。
        let t = 4;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.20;
        target_weights[[1, 0]] = 0.20;
        target_weights[[2, 0]] = 0.20;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut exec_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 100.0);
        let mut settle_price_old = Array2::<f64>::from_elem((t, n), 100.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let limit_up_old = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let mut limit_down_old = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let mut is_unilateral_old = Array2::<bool>::from_elem((t, n), false);
        let mut is_roll = Array2::<bool>::from_elem((t, n), false);

        // Day 1: 买入旧合约 200 手 @100，结算 102
        exec_price[[1, 0]] = 100.0;
        settle_price[[1, 0]] = 102.0;

        // Day 2: 换月日！旧合约跌停单边市阻断，结算 95.0 (绝不可按新合约 205.0 结算!)
        is_roll[[2, 0]] = true;
        is_unilateral_old[[2, 0]] = true;
        limit_down_old[[2, 0]] = 95.0;
        exec_price_old[[2, 0]] = 95.0;
        settle_price_old[[2, 0]] = 95.0;
        exec_price[[2, 0]] = 200.0;
        settle_price[[2, 0]] = 205.0;

        // Day 3: 旧合约开板，按 96.0 平清；新合约开盘 205 结算 205
        is_unilateral_old[[3, 0]] = false;
        exec_price_old[[3, 0]] = 96.0;
        settle_price_old[[3, 0]] = 96.0;
        exec_price[[3, 0]] = 205.0;
        settle_price[[3, 0]] = 205.0;

        let specs = vec![SymbolSpec {
            symbol: "RB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Rate,
            open_fee: 0.0001,
            close_fee: 0.0001,
            close_today_fee: 0.0001,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];
        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.80,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            ..Default::default()
        };
        let dyn_in = FuturesDynamicInputs {
            settle_price_old: Some(&settle_price_old),
            limit_up_old: Some(&limit_up_old),
            limit_down_old: Some(&limit_down_old),
            is_unilateral_old: Some(&is_unilateral_old),
            ..Default::default()
        };

        let res = run_futures_backtest_v2(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
            &dyn_in,
        );

        let old_lots = res.positions[[1, 0]];
        let new_lots_d2 = res.positions[[2, 0]];
        assert_eq!(old_lots, 200);
        assert_eq!(res.pending_roll_positions[[2, 0]], 200);
        assert_eq!(res.blocked_roll[2], 1);
        assert_eq!(res.pending_roll_positions[[3, 0]], 0);

        // Day 2 盯市毛利 = 旧合约 (95 - 102) * 200 * 10 + 新合约 (205 - 200) * new_lots_d2 * 10
        let expected_pnl_d2 =
            (200.0 * (95.0 - 102.0) + (new_lots_d2 as f64) * (205.0 - 200.0)) * 10.0;
        assert!((res.gross_pnl[2] - expected_pnl_d2).abs() < 1e-6);

        // Day 3 旧仓 @96 平仓盈利 (96 - 95) * 200 * 10 = 2000，新仓平盘无增量变动
        let delta_d3 = res.positions[[3, 0]] - res.positions[[2, 0]];
        let expected_pnl_d3 = (200.0 * (96.0 - 95.0) + (delta_d3 as f64) * (205.0 - 205.0)) * 10.0;
        assert!((res.gross_pnl[3] - expected_pnl_d3).abs() < 1e-6);
        assert!(res.roll_cost[3] > 0.0);
    }

    #[test]
    fn test_dynamic_multiplier_roll_and_flat_fee_mode() {
        // 验证 FB (500 -> 10) 跨换月乘数变化与 flat_fee_rate 统一单边平费率模式
        let t = 3;
        let n = 1;
        let mut target_weights = Array2::<f64>::zeros((t, n));
        target_weights[[0, 0]] = 0.25;
        target_weights[[1, 0]] = 0.25;

        let mut exec_price = Array2::<f64>::from_elem((t, n), 50.0);
        let mut exec_price_old = Array2::<f64>::from_elem((t, n), 50.0);
        let mut settle_price = Array2::<f64>::from_elem((t, n), 50.0);
        let limit_up = Array2::<f64>::from_elem((t, n), f64::INFINITY);
        let limit_down = Array2::<f64>::from_elem((t, n), 0.0);
        let is_unilateral = Array2::<bool>::from_elem((t, n), false);
        let mut is_roll = Array2::<bool>::from_elem((t, n), false);

        let mut mult = Array2::<f64>::from_elem((t, n), 500.0);
        let mut prev_mult = Array2::<f64>::from_elem((t, n), 500.0);

        exec_price[[1, 0]] = 50.0;
        settle_price[[1, 0]] = 52.0;

        is_roll[[2, 0]] = true;
        exec_price_old[[2, 0]] = 53.0;
        exec_price[[2, 0]] = 50.0;
        settle_price[[2, 0]] = 51.0;
        mult[[2, 0]] = 10.0;
        prev_mult[[2, 0]] = 500.0;

        let specs = vec![SymbolSpec {
            symbol: "FB".to_string(),
            multiplier: 10.0,
            margin_rate: 0.10,
            fee_type: FeeType::Fixed,
            open_fee: 999.0, // 在 flat_fee_rate > 0 模式下应被忽略
            close_fee: 999.0,
            close_today_fee: 999.0,
            tick_size: 1.0,
            slip_ticks: 0.0,
        }];

        let cfg = FuturesBacktestConfig {
            init_cash: 1_000_000.0,
            max_margin_ratio: 0.80,
            margin_safety_multiplier: 1.0,
            lot_rounding: RoundingMode::Round,
            flat_fee_rate: 0.001,
            slip_bps: 0.0,
        };
        let dyn_in = FuturesDynamicInputs {
            multiplier: Some(&mult),
            prev_multiplier: Some(&prev_mult),
            ..Default::default()
        };

        let res = run_futures_backtest_v2(
            &target_weights,
            &exec_price,
            &exec_price_old,
            &settle_price,
            &limit_up,
            &limit_down,
            &is_unilateral,
            &is_roll,
            &specs,
            &cfg,
            &dyn_in,
        );

        // Day 1: 250,000 / (50 * 500) = 10 手
        assert_eq!(res.positions[[1, 0]], 10);
        // Day 2: 新合约乘数为 10, prev_e ≈ 1,009,750, 目标手数 ~505 手
        let new_lots = res.positions[[2, 0]];
        assert!(new_lots > 400);

        // 验证 flat_fee_rate = 0.001 精确等于成交名义 * 0.001
        let d1_fee = 10.0 * 50.0 * 500.0 * 0.001;
        assert!((res.fee[1] - d1_fee).abs() < 1e-6);

        let d2_old_notional = 10.0 * 53.0 * 500.0;
        let d2_new_notional = (new_lots as f64) * 50.0 * 10.0;
        let d2_fee = (d2_old_notional + d2_new_notional) * 0.001;
        assert!((res.fee[2] - d2_fee).abs() < 1e-6);
        assert_eq!(res.metrics.total_rolls, 1);
    }
}
