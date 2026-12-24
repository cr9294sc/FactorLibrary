//! A 股持仓级向量化回测状态机 (`backtest/stocks.rs`)。
//!
//! 严格遵循 A 股实盘交易语义：
//! 1. 执行价格：T+1 早盘执行价，正式 VWAP30 时钟由调用方传入 `vwap_open_30m_adj`；
//! 2. 整手与零股：买入向下取整到 `lot_size`（默认 100 股）；全额卖出清仓允许零股；
//! 3. T+1 交收约束：当日买入的股票次日才可卖出；
//! 4. 涨跌停阻断：`can_buy_mask` / `can_sell_mask` 阻断未成交订单并计入 `blocked_orders`；
//! 5. 停牌处理：停牌期间不可交易，持仓按最后有效收盘价盯市；
//! 6. 双费率模式：
//!    - `flat_fee_rate == 0`（默认，`asymmetric`）：买入收佣金（含最低佣金）+ 过户费，
//!      卖出加征印花税，完全复刻 A 股真实非对称税费；
//!    - `flat_fee_rate > 0`（`flat` 对账模式）：买卖双边统一按成交额单边费率计费
//!      （例如 `fee_rate = 0.003`），不计最低佣金与印花税，等价于 `factorsim` 作业回测口径；
//!      滑点在两种模式下均支持 tick 与成交额 bps 比例；
//! 7. 做空控制：默认关闭；`allow_short=true` 暂未实现，显式报错拒绝。

use crate::backtest::common::compute_common_metrics;
use ndarray::{Array2, ShapeBuilder};

#[inline]
fn is_valid_price(p: f64) -> bool {
    p.is_finite() && p > 0.0
}

#[derive(Debug, Clone)]
pub struct StockBacktestConfig {
    pub init_cash: f64,
    pub lot_size: i64,
    pub t_plus_one: bool,
    pub allow_short: bool,
    pub commission_rate: f64,
    pub min_commission: f64,
    pub stamp_duty_rate: f64,
    pub transfer_fee_rate: f64,
    pub slip_ticks: f64,
    pub tick_size: f64,
    pub slip_bps: f64,
    /// 统一单边费率（`> 0` 时进入 `flat` 对账模式，忽略佣金/印花税/过户费的非对称结构）
    pub flat_fee_rate: f64,
}

impl Default for StockBacktestConfig {
    fn default() -> Self {
        Self {
            init_cash: 10_000_000.0,
            lot_size: 100,
            t_plus_one: true,
            allow_short: false,
            commission_rate: 0.0001,
            min_commission: 5.0,
            stamp_duty_rate: 0.0005,
            transfer_fee_rate: 0.00001,
            slip_ticks: 1.0,
            tick_size: 0.01,
            slip_bps: 0.0,
            flat_fee_rate: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StockMetrics {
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
    pub total_tax: f64,
    pub total_blocked_orders: usize,
    pub total_blocked_t1: usize,
    pub total_blocked_susp: usize,
    pub total_blocked_limit: usize,
    pub max_leverage: f64,
    pub stat_start: usize,
    pub n_active_days: usize,
    pub benchmark_available: bool,
    pub annualized_active_return: f64,
    pub annualized_relative_return: f64,
    pub tracking_error: f64,
    pub information_ratio: f64,
    pub active_max_drawdown: f64,
    pub additive_max_drawdown: f64,
    pub bench_total_return: f64,
    pub bench_annual_return: f64,
    /// active_v1 兼容别名：annual_excess_return = annualized_active_return，excess_sharpe = information_ratio。
    pub annual_excess_return: f64,
    pub excess_sharpe: f64,
}

impl Default for StockMetrics {
    fn default() -> Self {
        Self {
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
            total_tax: 0.0,
            total_blocked_orders: 0,
            total_blocked_t1: 0,
            total_blocked_susp: 0,
            total_blocked_limit: 0,
            max_leverage: 0.0,
            stat_start: 0,
            n_active_days: 0,
            benchmark_available: false,
            annualized_active_return: f64::NAN,
            annualized_relative_return: f64::NAN,
            tracking_error: f64::NAN,
            information_ratio: f64::NAN,
            active_max_drawdown: f64::NAN,
            additive_max_drawdown: f64::NAN,
            bench_total_return: f64::NAN,
            bench_annual_return: f64::NAN,
            annual_excess_return: f64::NAN,
            excess_sharpe: f64::NAN,
        }
    }
}

impl StockMetrics {
    fn compute_active_metrics(
        &mut self,
        returns: &[f64],
        benchmark: &[f64],
        excess: &mut [f64],
    ) -> Result<(), String> {
        const DAYS: f64 = 252.0;
        if self.n_active_days == 0 {
            return Ok(());
        }

        let mut portfolio_nav = 1.0;
        let mut bench_nav = 1.0;
        let mut relative_nav = 1.0;
        let mut relative_peak = 1.0_f64;
        let mut additive_nav = 0.0;
        let mut additive_peak = 0.0_f64;
        let mut mean = 0.0;
        let mut m2 = 0.0;
        self.active_max_drawdown = 0.0;
        self.additive_max_drawdown = 0.0;
        for d in self.stat_start..returns.len() {
            let b = benchmark[d];
            if !b.is_finite() || b <= -1.0 {
                return Err(format!(
                    "benchmark_returns[{d}] 必须有限且大于 -1，实际 {b}"
                ));
            }
            let e = returns[d] - b;
            excess[d] = e;
            let delta = e - mean;
            mean += delta / (d - self.stat_start + 1) as f64;
            m2 += delta * (e - mean);

            portfolio_nav *= 1.0 + returns[d];
            bench_nav *= 1.0 + b;
            relative_nav *= (1.0 + returns[d]) / (1.0 + b);
            relative_peak = relative_peak.max(relative_nav);
            self.active_max_drawdown = self
                .active_max_drawdown
                .max((relative_peak - relative_nav) / relative_peak);
            additive_nav += e;
            additive_peak = additive_peak.max(additive_nav);
            self.additive_max_drawdown =
                self.additive_max_drawdown.max(additive_peak - additive_nav);
        }
        let exponent = DAYS / self.n_active_days as f64;
        self.bench_total_return = bench_nav - 1.0;
        self.bench_annual_return = bench_nav.powf(exponent) - 1.0;
        self.annualized_active_return = DAYS * mean;
        self.annualized_relative_return = (portfolio_nav / bench_nav).powf(exponent) - 1.0;
        if self.n_active_days >= 2 {
            self.tracking_error = DAYS.sqrt() * (m2 / (self.n_active_days - 1) as f64).sqrt();
            if self.tracking_error > 1e-12 {
                self.information_ratio = self.annualized_active_return / self.tracking_error;
            }
        }
        self.annual_excess_return = self.annualized_active_return;
        self.excess_sharpe = self.information_ratio;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct StockBacktestResult {
    pub equity: Vec<f64>,
    pub returns: Vec<f64>,
    pub cash: Vec<f64>,
    pub leverage: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub fee: Vec<f64>,
    pub slippage: Vec<f64>,
    pub tax: Vec<f64>,
    pub turnover: Vec<f64>,
    pub blocked_orders: Vec<i64>,
    pub blocked_t1: Vec<i64>,
    pub blocked_susp: Vec<i64>,
    pub blocked_limit: Vec<i64>,
    pub excess_returns: Vec<f64>,
    pub positions: Array2<i64>,
    pub actual_weights: Array2<f64>,
    pub valuation_prices: Array2<f64>,
    pub holding_pnl: Vec<f64>,
    pub trading_pnl: Vec<f64>,
    pub trading_timing_gap: Vec<f64>,
    pub unfilled_orders: Vec<UnfilledOrder>,
    pub metrics: StockMetrics,
}

/// 计算单笔订单成本 `(fee, tax, slippage)`。
///
/// - `flat_fee_rate > 0`：双边统一单边费率模式，`fee = notional * flat_fee_rate`，`tax = 0`；
/// - 否则：A 股真实非对称税费（买卖佣金含最低佣金 + 过户费，卖出加征印花税）。
#[inline]
fn calc_order_costs(delta: i64, p_exec: f64, cfg: &StockBacktestConfig) -> (f64, f64, f64) {
    if delta == 0 {
        return (0.0, 0.0, 0.0);
    }
    let qty = delta.abs() as f64;
    let notional = qty * p_exec;
    let slip = qty * (cfg.slip_ticks * cfg.tick_size) + notional * (cfg.slip_bps / 10_000.0);
    if cfg.flat_fee_rate > 0.0 {
        return (notional * cfg.flat_fee_rate, 0.0, slip);
    }
    let comm = if cfg.commission_rate > 0.0 || cfg.min_commission > 0.0 {
        (notional * cfg.commission_rate).max(cfg.min_commission)
    } else {
        0.0
    };
    let transfer = notional * cfg.transfer_fee_rate;
    let tax = if delta < 0 {
        notional * cfg.stamp_duty_rate
    } else {
        0.0
    };
    (comm + transfer, tax, slip)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnfilledOrder {
    pub day: usize,
    pub symbol_idx: usize,
    pub side: &'static str,
    pub requested_shares: i64,
    pub filled_shares: i64,
    pub unfilled_shares: i64,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct StockStepResult {
    pub day: usize,
    pub equity: f64,
    pub returns: f64,
    pub cash: f64,
    pub leverage: f64,
    pub gross_pnl: f64,
    pub holding_pnl: f64,
    pub trading_pnl: f64,
    pub trading_timing_gap: f64,
    pub net_pnl: f64,
    pub fee: f64,
    pub slippage: f64,
    pub tax: f64,
    pub turnover: f64,
    pub blocked_orders: i64,
    pub blocked_t1: i64,
    pub blocked_susp: i64,
    pub blocked_limit: i64,
    pub shares: Vec<i64>,
    pub actual_weights: Vec<f64>,
    pub valuation_prices: Vec<f64>,
    pub unfilled_orders: Vec<UnfilledOrder>,
}

fn valuation_price(close: f64, exec: f64, suspended: bool, previous: f64) -> f64 {
    if suspended {
        previous
    } else if is_valid_price(close) {
        close
    } else if is_valid_price(exec) {
        exec
    } else {
        previous
    }
}

impl StockBacktestConfig {
    fn validate(&self) -> Result<(), String> {
        if self.allow_short {
            return Err("A 股融券做空回测暂未实现 (预留接口，当前仅支持 allow_short=false)".into());
        }
        if self.lot_size < 1 {
            return Err(format!("lot_size 必须 >= 1，实际 {}", self.lot_size));
        }
        if !self.init_cash.is_finite() || self.init_cash <= 0.0 {
            return Err("init_cash 必须为正有限数".into());
        }
        if !(0.0..1.0).contains(&self.flat_fee_rate) {
            return Err(format!(
                "flat_fee_rate 必须位于 [0, 1) 区间，实际 {}",
                self.flat_fee_rate
            ));
        }
        for (name, value) in [
            ("commission_rate", self.commission_rate),
            ("min_commission", self.min_commission),
            ("stamp_duty_rate", self.stamp_duty_rate),
            ("transfer_fee_rate", self.transfer_fee_rate),
            ("slip_ticks", self.slip_ticks),
            ("tick_size", self.tick_size),
            ("slip_bps", self.slip_bps),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} 必须为非负有限数"));
            }
        }
        Ok(())
    }
}

fn validate_actions(
    n: usize,
    split: Option<&[f64]>,
    dividend: Option<&[f64]>,
) -> Result<(), String> {
    if split.is_some_and(|v| v.len() != n || v.iter().any(|&r| !r.is_finite() || r <= 0.0)) {
        return Err(format!("split_ratio 须有 {n} 个正有限值"));
    }
    if dividend.is_some_and(|v| v.len() != n || v.iter().any(|&d| !d.is_finite() || d < 0.0)) {
        return Err(format!("cash_dividend 须有 {n} 个非负有限值"));
    }
    Ok(())
}

impl StockStepResult {
    fn mark_equity(&mut self) -> Result<(), String> {
        let values = self
            .shares
            .iter()
            .zip(&self.valuation_prices)
            .map(|(&s, &p)| s as f64 * p);
        let market_value = values.clone().sum::<f64>();
        self.equity = self.cash + market_value;
        if !self.equity.is_finite() {
            return Err("股票账户权益非有限值".into());
        }
        self.leverage = market_value / self.equity.max(1.0);
        self.actual_weights = values
            .map(|v| {
                if self.equity > 0.0 {
                    v / self.equity
                } else {
                    0.0
                }
            })
            .collect();
        Ok(())
    }

    fn apply_actions(
        &mut self,
        locked: &mut [i64],
        split: Option<&[f64]>,
        dividend: Option<&[f64]>,
    ) -> Result<(), String> {
        for (i, lock) in locked.iter_mut().enumerate() {
            let ratio = split.map_or(1.0, |a| a[i]);
            let div = dividend.map_or(0.0, |a| a[i]);
            let old = self.shares[i];
            if old == 0 || (ratio == 1.0 && div == 0.0) {
                continue;
            }
            let ex_ref = ((self.valuation_prices[i] - div) / ratio).max(0.0);
            let exact = old as f64 * ratio;
            if exact >= i64::MAX as f64 || !ex_ref.is_finite() {
                return Err(format!("公司行动超出可表示范围，标的 {i}"));
            }
            let new_shares = exact.floor() as i64;
            self.cash += old as f64 * div + (exact - new_shares as f64) * ex_ref;
            *lock = ((*lock as f64 * ratio).floor() as i64).min(new_shares);
            self.shares[i] = new_shares;
            self.valuation_prices[i] = ex_ref;
        }
        Ok(())
    }

    fn unfilled(
        &mut self,
        i: usize,
        side: &'static str,
        requested: i64,
        filled: i64,
        reason: &'static str,
    ) {
        match reason {
            "suspended" | "invalid_price" => self.blocked_susp += 1,
            "limit_up" | "limit_down" => self.blocked_limit += 1,
            "t_plus_one" => self.blocked_t1 += 1,
            _ => {}
        }
        self.unfilled_orders.push(UnfilledOrder {
            day: self.day,
            symbol_idx: i,
            side,
            requested_shares: requested,
            filled_shares: filled,
            unfilled_shares: requested - filled,
            reason,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn order_delta(
        &mut self,
        i: usize,
        weight: f64,
        prev_equity: f64,
        price: f64,
        can_buy: bool,
        can_sell: bool,
        suspended: bool,
        locked: i64,
        cfg: &StockBacktestConfig,
    ) -> i64 {
        let shares = self.shares[i];
        if !weight.is_finite() || (weight <= 0.0 && shares == 0) {
            return 0;
        }
        let sellable = if cfg.t_plus_one {
            shares.saturating_sub(locked)
        } else {
            shares
        };
        if suspended || !is_valid_price(price) {
            // 缺价时仅用除权后的昨收估计意向，绝不用当日收盘价反推订单。
            let reference = if is_valid_price(price) {
                price
            } else {
                self.valuation_prices[i]
            };
            let change = if weight <= 0.0 {
                -(shares as f64)
            } else if is_valid_price(reference) {
                weight * prev_equity / reference - shares as f64
            } else {
                0.0
            };
            let reason = if suspended {
                "suspended"
            } else {
                "invalid_price"
            };
            self.unfilled(
                i,
                if change < 0.0 { "sell" } else { "buy" },
                change.abs().floor() as i64,
                0,
                reason,
            );
            return 0;
        }
        if weight <= 0.0 {
            if !can_sell {
                self.unfilled(i, "sell", shares, 0, "limit_down");
                return 0;
            }
            if sellable < shares {
                self.unfilled(i, "sell", shares, sellable, "t_plus_one");
            }
            return -sellable;
        }
        let change = weight * prev_equity.max(0.0) / price - shares as f64;
        let side = if change >= 0.0 { "buy" } else { "sell" };
        let qty =
            ((change.abs() / cfg.lot_size as f64).floor() as i64).saturating_mul(cfg.lot_size);
        if qty == 0 {
            if change.abs() >= 1.0 {
                self.unfilled(i, side, change.abs().floor() as i64, 0, "lot_rounding");
            }
            return 0;
        }
        if change >= 0.0 {
            if !can_buy {
                self.unfilled(i, "buy", qty, 0, "limit_up");
                return 0;
            }
            return qty;
        }
        let capped = qty.min(sellable);
        if capped < qty {
            // 同时跌停时，锁仓部分与可卖部分分开归因，避免重复计算未成股数。
            if can_sell {
                self.unfilled(i, "sell", qty, capped, "t_plus_one");
            } else {
                self.unfilled(i, "sell", qty - capped, 0, "t_plus_one");
            }
        }
        if capped > 0 && !can_sell {
            self.unfilled(i, "sell", capped, 0, "limit_down");
            return 0;
        }
        -capped
    }

    fn constrain_cash(
        &mut self,
        exec_delta: &mut [i64],
        exec_price: &[f64],
        cfg: &StockBacktestConfig,
    ) {
        let n = exec_delta.len();
        let lot = cfg.lot_size;
        let lot_f = lot as f64;
        let mut avail_cash = self.cash;
        for i in 0..n {
            if exec_delta[i] < 0 {
                let p_exec = exec_price[i];
                let (f, tx, sl) = calc_order_costs(exec_delta[i], p_exec, cfg);
                let proceeds = (-exec_delta[i] as f64) * p_exec - (f + tx + sl);
                avail_cash += proceeds;
            }
        }

        let compute_buy_cash_needed = |deltas: &[i64]| -> f64 {
            let mut sum = 0.0;
            for i in 0..n {
                if deltas[i] > 0 {
                    let p_exec = exec_price[i];
                    let (f, _tx, sl) = calc_order_costs(deltas[i], p_exec, cfg);
                    sum += (deltas[i] as f64) * p_exec + f + sl;
                }
            }
            sum
        };

        let mut total_buy_need = compute_buy_cash_needed(exec_delta);
        let cash_cap = avail_cash.max(0.0);
        if total_buy_need > cash_cap {
            let original = exec_delta.to_vec();
            if cash_cap <= 0.0 {
                for delta in exec_delta.iter_mut() {
                    if *delta > 0 {
                        *delta = 0;
                    }
                }
            } else {
                let scale = (cash_cap / total_buy_need).clamp(0.0, 1.0);
                for delta in exec_delta.iter_mut() {
                    if *delta > 0 {
                        *delta =
                            (((*delta as f64 * scale) / lot_f).floor() as i64).saturating_mul(lot);
                    }
                }
                total_buy_need = compute_buy_cash_needed(exec_delta);
                // 若因最低佣金导致微小超额，逐手回退直到严格满足现金约束
                while total_buy_need > cash_cap + 1e-9 {
                    let mut trimmed = false;
                    for i in 0..n {
                        if exec_delta[i] >= lot {
                            exec_delta[i] -= lot;
                            trimmed = true;
                            total_buy_need = compute_buy_cash_needed(exec_delta);
                            if total_buy_need <= cash_cap + 1e-9 {
                                break;
                            }
                        }
                    }
                    if !trimmed {
                        break;
                    }
                }
            }

            for (i, requested) in original.into_iter().enumerate() {
                if requested > 0 && requested > exec_delta[i] {
                    self.unfilled(i, "buy", requested, exec_delta[i], "insufficient_cash");
                }
            }
        }
    }
}

/// 历史首行始终为初始账户。每次 step 在独立快照上结算，通过守恒校验后才提交。
#[derive(Debug)]
pub struct StockLedger {
    cfg: StockBacktestConfig,
    history: Vec<StockStepResult>,
    locked_shares: Vec<i64>,
    first_active_day: Option<usize>,
}

impl StockLedger {
    pub fn new(
        init_close_price: &[f64],
        init_exec_price: &[f64],
        init_is_suspended: &[bool],
        cfg: StockBacktestConfig,
        init_shares: Option<&[i64]>,
        init_locked_shares: Option<&[i64]>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let n = init_close_price.len();
        if init_exec_price.len() != n
            || init_is_suspended.len() != n
            || init_shares.is_some_and(|v| v.len() != n)
            || init_locked_shares.is_some_and(|v| v.len() != n)
        {
            return Err("初始价格、停牌掩码与持仓长度必须一致".into());
        }
        let shares = init_shares.map_or_else(|| vec![0; n], <[i64]>::to_vec);
        let locked_shares = init_locked_shares.map_or_else(|| vec![0; n], <[i64]>::to_vec);
        if shares
            .iter()
            .zip(&locked_shares)
            .any(|(&s, &l)| l < 0 || l > s)
        {
            return Err("须满足 0 <= init_locked_shares <= init_shares".into());
        }
        let first_active_day = shares.iter().any(|&s| s > 0).then_some(0);
        let mut initial = StockStepResult {
            cash: cfg.init_cash,
            shares,
            valuation_prices: (0..n)
                .map(|i| {
                    valuation_price(
                        init_close_price[i],
                        init_exec_price[i],
                        init_is_suspended[i],
                        0.0,
                    )
                })
                .collect(),
            ..Default::default()
        };
        initial.mark_equity()?;
        Ok(Self {
            cfg,
            history: vec![initial],
            locked_shares,
            first_active_day,
        })
    }

    pub fn current(&self) -> &StockStepResult {
        &self.history[self.history.len() - 1]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        target_weights: &[f64],
        exec_price: &[f64],
        close_price: &[f64],
        can_buy_mask: &[bool],
        can_sell_mask: &[bool],
        is_suspended: &[bool],
        split_ratio: Option<&[f64]>,
        cash_dividend: Option<&[f64]>,
        same_day: bool,
    ) -> Result<StockStepResult, String> {
        let prev = self.current();
        let n = prev.shares.len();
        if [
            target_weights.len(),
            exec_price.len(),
            close_price.len(),
            can_buy_mask.len(),
            can_sell_mask.len(),
            is_suspended.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(format!("单日权重、行情与掩码长度均须为 {n}"));
        }
        validate_actions(n, split_ratio, cash_dividend)?;
        let mut locked = self.locked_shares.clone();
        let mut row = StockStepResult {
            day: self.history.len(),
            cash: prev.cash,
            shares: prev.shares.clone(),
            valuation_prices: prev.valuation_prices.clone(),
            ..Default::default()
        };
        if split_ratio.is_some() || cash_dividend.is_some() {
            row.apply_actions(&mut locked, split_ratio, cash_dividend)?;
        }
        let mut deltas: Vec<_> = (0..n)
            .map(|i| {
                row.order_delta(
                    i,
                    target_weights[i],
                    prev.equity,
                    exec_price[i],
                    can_buy_mask[i],
                    can_sell_mask[i],
                    is_suspended[i],
                    locked[i],
                    &self.cfg,
                )
            })
            .collect();
        row.blocked_orders = row.blocked_t1 + row.blocked_susp + row.blocked_limit;
        row.constrain_cash(&mut deltas, exec_price, &self.cfg);

        let mut traded = 0.0;
        for (i, delta) in deltas.into_iter().enumerate() {
            let price = exec_price[i];
            let reference = row.valuation_prices[i];
            let mtm = valuation_price(close_price[i], price, is_suspended[i], reference);
            row.holding_pnl += row.shares[i] as f64 * (mtm - reference);
            if delta != 0 {
                let (fee, tax, slip) = calc_order_costs(delta, price, &self.cfg);
                row.fee += fee;
                row.tax += tax;
                row.slippage += slip;
                traded += delta.abs() as f64 * price;
                row.cash -= delta as f64 * price + fee + tax + slip;
                row.trading_pnl += delta as f64 * (mtm - price);
                row.shares[i] = row.shares[i]
                    .checked_add(delta)
                    .ok_or_else(|| format!("持仓股数溢出，标的 {i}"))?;
            }
            row.valuation_prices[i] = mtm;
            locked[i] = if same_day {
                locked[i].saturating_add(delta.max(0)).min(row.shares[i])
            } else {
                0
            };
        }
        if row.cash < -1e-9 {
            return Err(format!("成交后可用现金不足: {}", row.cash));
        }
        if row.cash < 0.0 {
            row.cash = 0.0;
        }
        row.mark_equity()?;
        row.gross_pnl = row.holding_pnl + row.trading_pnl;
        row.net_pnl = row.gross_pnl - row.fee - row.tax - row.slippage;
        let expected = prev.equity + row.net_pnl;
        let tol = 1e-6 + 1e-12 * row.equity.abs().max(expected.abs());
        if !expected.is_finite() || (row.equity - expected).abs() > tol {
            return Err(format!(
                "股票逐日盯市恒等式异常: curr_e={}, expected={expected}, tol={tol}",
                row.equity
            ));
        }
        let base = prev.equity.max(1.0);
        row.turnover = traded / base;
        row.returns = row.net_pnl / base;
        row.trading_timing_gap = row.trading_pnl / base;
        if self.first_active_day.is_none() && traded > 0.0 {
            self.first_active_day = Some(row.day);
        }
        self.locked_shares = locked;
        self.history.push(row.clone());
        Ok(row)
    }

    pub fn finalize(
        &self,
        benchmark_returns: Option<&[f64]>,
    ) -> Result<StockBacktestResult, String> {
        aggregate(
            &self.history,
            self.locked_shares.len(),
            self.first_active_day,
            benchmark_returns,
        )
    }
}

fn aggregate(
    rows: &[StockStepResult],
    n: usize,
    first_active_day: Option<usize>,
    benchmark_returns: Option<&[f64]>,
) -> Result<StockBacktestResult, String> {
    let t = rows.len();
    check_benchmark_len(benchmark_returns, t)?;
    let equity: Vec<_> = rows.iter().map(|row| row.equity).collect();
    let returns: Vec<_> = rows.iter().map(|row| row.returns).collect();
    let cash: Vec<_> = rows.iter().map(|row| row.cash).collect();
    let leverage: Vec<_> = rows.iter().map(|row| row.leverage).collect();
    let gross_pnl: Vec<_> = rows.iter().map(|row| row.gross_pnl).collect();
    let net_pnl: Vec<_> = rows.iter().map(|row| row.net_pnl).collect();
    let fee: Vec<_> = rows.iter().map(|row| row.fee).collect();
    let slippage: Vec<_> = rows.iter().map(|row| row.slippage).collect();
    let tax: Vec<_> = rows.iter().map(|row| row.tax).collect();
    let turnover: Vec<_> = rows.iter().map(|row| row.turnover).collect();
    let blocked_orders: Vec<_> = rows.iter().map(|row| row.blocked_orders).collect();
    let blocked_t1: Vec<_> = rows.iter().map(|row| row.blocked_t1).collect();
    let blocked_susp: Vec<_> = rows.iter().map(|row| row.blocked_susp).collect();
    let blocked_limit: Vec<_> = rows.iter().map(|row| row.blocked_limit).collect();
    let holding_pnl: Vec<_> = rows.iter().map(|row| row.holding_pnl).collect();
    let trading_pnl: Vec<_> = rows.iter().map(|row| row.trading_pnl).collect();
    let trading_timing_gap: Vec<_> = rows.iter().map(|row| row.trading_timing_gap).collect();
    let common = compute_common_metrics(
        &equity,
        &returns,
        &turnover,
        &fee,
        &slippage,
        equity.first().copied().unwrap_or_default(),
        first_active_day,
    );

    let max_lev_obs = leverage.iter().copied().fold(0.0_f64, f64::max);

    let stat_start = first_active_day.unwrap_or(t);
    let mut metrics = StockMetrics {
        stat_start,
        n_active_days: t - stat_start,
        benchmark_available: benchmark_returns.is_some(),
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
        total_tax: tax.iter().sum(),
        total_blocked_orders: blocked_orders.iter().sum::<i64>().max(0) as usize,
        total_blocked_t1: blocked_t1.iter().sum::<i64>().max(0) as usize,
        total_blocked_susp: blocked_susp.iter().sum::<i64>().max(0) as usize,
        total_blocked_limit: blocked_limit.iter().sum::<i64>().max(0) as usize,
        max_leverage: max_lev_obs,
        ..StockMetrics::default()
    };
    let mut excess_returns = vec![f64::NAN; t];
    if let Some(bench) = benchmark_returns {
        metrics.compute_active_metrics(&returns, bench, &mut excess_returns)?;
    }

    Ok(StockBacktestResult {
        equity,
        returns,
        cash,
        leverage,
        gross_pnl,
        net_pnl,
        fee,
        slippage,
        tax,
        turnover,
        blocked_orders,
        blocked_t1,
        blocked_susp,
        blocked_limit,
        excess_returns,
        positions: Array2::from_shape_fn((t, n).f(), |(d, i)| rows[d].shares[i]),
        actual_weights: Array2::from_shape_fn((t, n).f(), |(d, i)| rows[d].actual_weights[i]),
        valuation_prices: Array2::from_shape_fn((t, n).f(), |(d, i)| rows[d].valuation_prices[i]),
        holding_pnl,
        trading_pnl,
        trading_timing_gap,
        unfilled_orders: rows
            .iter()
            .flat_map(|row| row.unfilled_orders.iter().cloned())
            .collect(),
        metrics,
    })
}

fn check_benchmark_len(benchmark_returns: Option<&[f64]>, t: usize) -> Result<(), String> {
    if let Some(bench) = benchmark_returns {
        if bench.len() != t {
            return Err(format!(
                "benchmark_returns 长度 ({}) 必须与时间轴 T ({t}) 一致",
                bench.len()
            ));
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_stock_backtest(
    target_weights: &Array2<f64>,
    exec_price: &Array2<f64>,
    close_price: &Array2<f64>,
    can_buy_mask: &Array2<bool>,
    can_sell_mask: &Array2<bool>,
    is_suspended: &Array2<bool>,
    benchmark_returns: Option<&[f64]>,
    cfg: &StockBacktestConfig,
) -> Result<StockBacktestResult, String> {
    run_stock_backtest_with_actions(
        target_weights,
        exec_price,
        close_price,
        can_buy_mask,
        can_sell_mask,
        is_suspended,
        benchmark_returns,
        cfg,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_stock_backtest_with_actions(
    target_weights: &Array2<f64>,
    exec_price: &Array2<f64>,
    close_price: &Array2<f64>,
    can_buy_mask: &Array2<bool>,
    can_sell_mask: &Array2<bool>,
    is_suspended: &Array2<bool>,
    benchmark_returns: Option<&[f64]>,
    cfg: &StockBacktestConfig,
    split_ratio: Option<&Array2<f64>>,
    cash_dividend: Option<&Array2<f64>>,
) -> Result<StockBacktestResult, String> {
    let (t, n) = target_weights.dim();
    if exec_price.dim() != (t, n)
        || close_price.dim() != (t, n)
        || can_buy_mask.dim() != (t, n)
        || can_sell_mask.dim() != (t, n)
        || is_suspended.dim() != (t, n)
        || split_ratio.is_some_and(|m| m.dim() != (t, n))
        || cash_dividend.is_some_and(|m| m.dim() != (t, n))
    {
        return Err("所有行情与掩码矩阵维度必须完全一致 (T, N)".to_string());
    }

    if t == 0 {
        cfg.validate()?;
        return aggregate(&[], n, None, benchmark_returns);
    }
    check_benchmark_len(benchmark_returns, t)?;
    validate_actions(
        n,
        split_ratio.map(|m| m.row(0).to_vec()).as_deref(),
        cash_dividend.map(|m| m.row(0).to_vec()).as_deref(),
    )?;
    let mut ledger = StockLedger::new(
        &close_price.row(0).to_vec(),
        &exec_price.row(0).to_vec(),
        &is_suspended.row(0).to_vec(),
        cfg.clone(),
        None,
        None,
    )?;
    ledger.history.reserve(t - 1);
    for d in 1..t {
        ledger.step(
            &target_weights.row(d - 1).to_vec(),
            &exec_price.row(d).to_vec(),
            &close_price.row(d).to_vec(),
            &can_buy_mask.row(d).to_vec(),
            &can_sell_mask.row(d).to_vec(),
            &is_suspended.row(d).to_vec(),
            split_ratio.map(|m| m.row(d).to_vec()).as_deref(),
            cash_dividend.map(|m| m.row(d).to_vec()).as_deref(),
            false,
        )?;
    }
    ledger.finalize(benchmark_returns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn flat_portfolio(
        benchmark: &[f64],
        first_trade: usize,
    ) -> Result<StockBacktestResult, String> {
        let shape = (benchmark.len(), 1);
        let weights = Array2::from_elem(shape, 0.5);
        let prices = Array2::from_elem(shape, 10.0);
        let tradable = Array2::from_shape_fn(shape, |(day, _)| day >= first_trade);
        let suspended = Array2::from_elem(shape, false);
        let cfg = StockBacktestConfig {
            commission_rate: 0.0,
            min_commission: 0.0,
            transfer_fee_rate: 0.0,
            slip_ticks: 0.0,
            ..Default::default()
        };
        run_stock_backtest(
            &weights,
            &prices,
            &prices,
            &tradable,
            &tradable,
            &suspended,
            Some(benchmark),
            &cfg,
        )
    }

    #[test]
    fn benchmark_gaps_only_allowed_before_first_fill() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -1.01] {
            let err = flat_portfolio(&[f64::NAN, invalid, 0.01, invalid], 2).unwrap_err();
            assert!(err.starts_with("benchmark_returns[3]"));
        }
    }

    #[test]
    fn active_metrics_use_same_day_close_after_first_fill() {
        let res = flat_portfolio(&[f64::NAN, 0.2, 0.03, -0.01, 0.02], 2).unwrap();
        let m = res.metrics;
        assert!(m.benchmark_available);
        assert_eq!((m.stat_start, m.n_active_days), (2, 3));
        assert!(res.excess_returns[..2].iter().all(|r| r.is_nan()));
        assert_eq!(&res.excess_returns[2..], &[-0.03, 0.01, -0.02]);
        let benchmark = 1.03_f64 * 0.99 * 1.02;
        let active = -0.04 * 84.0;
        let relative = (1.0 / benchmark).powi(84) - 1.0;
        let te = (252.0_f64 * 0.0013 / 3.0).sqrt();
        assert!((m.annualized_active_return - active).abs() < 1e-12);
        assert!((m.annualized_relative_return - relative).abs() < 1e-12);
        assert!((m.tracking_error - te).abs() < 1e-12);
        assert!((m.information_ratio - active / te).abs() < 1e-12);
        assert!((m.active_max_drawdown - (1.0 - 1.0 / benchmark)).abs() < 1e-12);
        assert!((m.additive_max_drawdown - 0.04).abs() < 1e-12);
        assert_eq!(m.annual_excess_return, m.annualized_active_return);
        assert_eq!(m.excess_sharpe, m.information_ratio);
    }

    #[test]
    fn information_ratio_requires_two_days_and_nonzero_tracking_error() {
        let tiny = flat_portfolio(&[f64::NAN, 0.01, 0.01 + 1e-14], 1).unwrap();
        assert!(tiny.metrics.information_ratio.is_nan());
        let bench = [f64::NAN, 0.01, 0.01];
        for start in 1..=3 {
            let m = flat_portfolio(&bench, start).unwrap().metrics;
            assert_eq!((m.stat_start, m.n_active_days), (start, 3 - start));
            assert!(m.information_ratio.is_nan());
            if start == 1 {
                assert_eq!(m.tracking_error, 0.0);
            } else {
                assert!(m.tracking_error.is_nan());
            }
            assert_eq!(m.annualized_active_return.is_nan(), start == 3);
        }
    }

    #[test]
    fn test_stock_backtest_t_plus_one_and_lot_rounding() {
        let weights = array![[0.5, 0.0], [0.0, 0.0], [0.0, 0.0]];
        let exec_p = array![[10.0, 10.0], [10.0, 10.0], [12.0, 10.0]];
        let close_p = array![[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]];
        let can_buy = Array2::from_elem((3, 2), true);
        let can_sell = Array2::from_elem((3, 2), true);
        let is_susp = Array2::from_elem((3, 2), false);

        let cfg = StockBacktestConfig {
            init_cash: 100_000.0,
            lot_size: 100,
            commission_rate: 0.0001,
            min_commission: 5.0,
            stamp_duty_rate: 0.0005,
            transfer_fee_rate: 0.00001,
            slip_ticks: 0.0,
            tick_size: 0.01,
            slip_bps: 0.0,
            ..Default::default()
        };

        let res = run_stock_backtest(
            &weights, &exec_p, &close_p, &can_buy, &can_sell, &is_susp, None, &cfg,
        )
        .unwrap();

        assert_eq!(res.positions[[1, 0]], 5000);
        assert_eq!(res.positions[[2, 0]], 0);
        assert!(res.tax[2] > 0.0);
        assert_eq!(res.tax[1], 0.0);
        assert!(res.excess_returns.iter().all(|r| r.is_nan()));
        assert!(res.metrics.excess_sharpe.is_nan());
        assert!(res.metrics.annual_excess_return.is_nan());
        for d in 1..3 {
            assert!((res.equity[d] - (res.equity[d - 1] + res.net_pnl[d])).abs() < 1e-8);
        }
    }

    #[test]
    fn test_flat_fee_mode_is_symmetric_and_ignores_tax() {
        // 第一天买入 5000 股 @10 元，第二天清仓卖出 @12 元
        let weights = array![[0.5, 0.0], [0.0, 0.0], [0.0, 0.0]];
        let exec_p = array![[10.0, 10.0], [10.0, 10.0], [12.0, 10.0]];
        let close_p = array![[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]];
        let can_buy = Array2::from_elem((3, 2), true);
        let can_sell = Array2::from_elem((3, 2), true);
        let is_susp = Array2::from_elem((3, 2), false);

        let cfg = StockBacktestConfig {
            init_cash: 100_000.0,
            commission_rate: 0.0001,
            min_commission: 5.0,
            stamp_duty_rate: 0.0005,
            transfer_fee_rate: 0.00001,
            slip_ticks: 0.0,
            slip_bps: 0.0,
            flat_fee_rate: 0.003,
            ..Default::default()
        };
        let res = run_stock_backtest(
            &weights, &exec_p, &close_p, &can_buy, &can_sell, &is_susp, None, &cfg,
        )
        .unwrap();

        // 买入日：5000 股 × 10 元 × 0.003 = 150 元
        assert!((res.fee[1] - 150.0).abs() < 1e-9);
        assert_eq!(res.tax[1], 0.0);
        // 卖出日：5000 股 × 12 元 × 0.003 = 180 元，且印花税恒为 0
        assert!((res.fee[2] - 180.0).abs() < 1e-9);
        assert_eq!(res.tax[2], 0.0);
        assert!((res.metrics.total_tax).abs() < 1e-12);
        for d in 1..3 {
            assert!((res.equity[d] - (res.equity[d - 1] + res.net_pnl[d])).abs() < 1e-8);
        }

        // 对账口径：统一单边费率必须严格对称（买入/卖出同费率）
        let asym = StockBacktestConfig {
            flat_fee_rate: 0.0,
            ..cfg.clone()
        };
        let res2 = run_stock_backtest(
            &weights, &exec_p, &close_p, &can_buy, &can_sell, &is_susp, None, &asym,
        )
        .unwrap();
        assert!(res2.tax[2] > 0.0);
        assert_ne!(res2.fee[1], res.fee[1]);
    }

    #[test]
    fn test_flat_fee_rate_validation() {
        let z = Array2::<f64>::zeros((2, 1));
        let b = Array2::from_elem((2, 1), true);
        let s = Array2::from_elem((2, 1), false);
        let cfg = StockBacktestConfig {
            flat_fee_rate: -0.01,
            ..Default::default()
        };
        let err = run_stock_backtest(&z, &z, &z, &b, &b, &s, None, &cfg).unwrap_err();
        assert!(err.contains("flat_fee_rate"));
    }

    #[test]
    fn test_allow_short_rejected() {
        let cfg = StockBacktestConfig {
            allow_short: true,
            ..Default::default()
        };
        let z = Array2::<f64>::zeros((2, 1));
        let b = Array2::<bool>::from_elem((2, 1), true);
        let s = Array2::<bool>::from_elem((2, 1), false);
        let err = run_stock_backtest(&z, &z, &z, &b, &b, &s, None, &cfg).unwrap_err();
        assert!(err.contains("暂未实现"));
    }

    #[test]
    fn test_blocked_orders_breakdown_exact_attribution() {
        // 3 交易日, 3 股票:
        // Day 1: Stock 0 正常买入, Stock 1 涨停阻断(!can_buy_mask), Stock 2 停牌阻断(is_suspended)
        // Day 2: Stock 0 清仓时跌停阻断(!can_sell_mask)
        let weights = array![[0.3, 0.3, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let exec_p = Array2::from_elem((3, 3), 10.0);
        let close_p = Array2::from_elem((3, 3), 10.0);
        let mut can_buy = Array2::from_elem((3, 3), true);
        let mut can_sell = Array2::from_elem((3, 3), true);
        let mut is_susp = Array2::from_elem((3, 3), false);

        can_buy[[1, 1]] = false;
        is_susp[[1, 2]] = true;
        can_sell[[2, 0]] = false;

        let cfg = StockBacktestConfig {
            init_cash: 100_000.0,
            lot_size: 100,
            t_plus_one: true,
            ..Default::default()
        };
        let res = run_stock_backtest(
            &weights, &exec_p, &close_p, &can_buy, &can_sell, &is_susp, None, &cfg,
        )
        .unwrap();

        assert_eq!(res.blocked_susp[1], 1);
        assert_eq!(res.blocked_limit[1], 1);
        assert_eq!(res.blocked_t1[1], 0);
        assert_eq!(res.blocked_limit[2], 1);
        assert_eq!(res.blocked_susp[2], 0);
        assert_eq!(res.blocked_t1[2], 0);
        for d in 0..3 {
            assert_eq!(
                res.blocked_orders[d],
                res.blocked_t1[d] + res.blocked_susp[d] + res.blocked_limit[d]
            );
        }
        assert_eq!(res.metrics.total_blocked_susp, 1);
        assert_eq!(res.metrics.total_blocked_limit, 2);
        assert_eq!(res.metrics.total_blocked_t1, 0);
        assert_eq!(res.metrics.total_blocked_orders, 3);
    }

    fn no_costs() -> StockBacktestConfig {
        StockBacktestConfig {
            init_cash: 10_000.0,
            commission_rate: 0.0,
            min_commission: 0.0,
            transfer_fee_rate: 0.0,
            stamp_duty_rate: 0.0,
            slip_ticks: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn batch_matches_daily_ledger() -> Result<(), String> {
        let weights = array![[0.6, 0.6], [0.2, 0.4], [0.0, 0.0], [1.0, 1.0]];
        let exec = array![[10., 10.], [10., 10.], [11., 10.], [9., 12.]];
        let close = array![[10., 10.], [11., 9.], [10., 11.], [9., 13.]];
        let tradable = Array2::from_elem((4, 2), true);
        let mut suspended = Array2::from_elem((4, 2), false);
        suspended[[2, 1]] = true;
        let cfg = StockBacktestConfig {
            init_cash: 10_000.,
            slip_bps: 2.,
            ..Default::default()
        };
        let batch = run_stock_backtest(
            &weights, &exec, &close, &tradable, &tradable, &suspended, None, &cfg,
        )?;
        let mut ledger = StockLedger::new(&[10.; 2], &[10.; 2], &[false; 2], cfg, None, None)?;
        for d in 1..4 {
            let row = ledger.step(
                &weights.row(d - 1).to_vec(),
                &exec.row(d).to_vec(),
                &close.row(d).to_vec(),
                &[true; 2],
                &[true; 2],
                &suspended.row(d).to_vec(),
                None,
                None,
                false,
            )?;
            assert_eq!(row.shares, batch.positions.row(d).to_vec());
            assert_eq!(row.gross_pnl, row.holding_pnl + row.trading_pnl);
            assert_eq!(
                row.trading_timing_gap,
                row.trading_pnl / batch.equity[d - 1]
            );
            for i in 0..2 {
                assert_eq!(
                    row.actual_weights[i],
                    row.shares[i] as f64 * row.valuation_prices[i] / row.equity
                );
            }
        }
        let daily = ledger.finalize(None)?;
        assert_eq!(batch.equity, daily.equity);
        assert_eq!(batch.returns, daily.returns);
        assert_eq!(batch.cash, daily.cash);
        assert_eq!(batch.positions, daily.positions);
        assert_eq!(batch.actual_weights, daily.actual_weights);
        assert_eq!(batch.valuation_prices, daily.valuation_prices);
        assert_eq!(batch.gross_pnl, daily.gross_pnl);
        assert_eq!(batch.net_pnl, daily.net_pnl);
        assert_eq!(batch.holding_pnl, daily.holding_pnl);
        assert_eq!(batch.trading_pnl, daily.trading_pnl);
        assert_eq!(batch.trading_timing_gap, daily.trading_timing_gap);
        assert_eq!(batch.fee, daily.fee);
        assert_eq!(batch.slippage, daily.slippage);
        assert_eq!(batch.tax, daily.tax);
        assert_eq!(batch.turnover, daily.turnover);
        assert_eq!(batch.blocked_orders, daily.blocked_orders);
        assert_eq!(batch.unfilled_orders, daily.unfilled_orders);
        assert_eq!(batch.actual_weights.strides(), &[1, 4]);
        assert_eq!(batch.valuation_prices.strides(), &[1, 4]);
        assert_eq!(batch.positions.row(1).to_vec(), [400, 400]);
        assert_eq!(batch.slippage[1], 2. * (400. * 0.01 + 4000. * 0.0002));
        assert_eq!(batch.valuation_prices[[2, 1]], 9.0);
        assert!(batch.actual_weights.row(2).sum() < 0.8);
        assert_eq!(batch.positions[[2, 0]], 200);
        assert_eq!((batch.holding_pnl[2], batch.trading_pnl[2]), (-400., 200.));
        let order = &batch.unfilled_orders[0];
        assert_eq!(
            (order.day, order.symbol_idx, order.reason),
            (1, 0, "insufficient_cash")
        );
        assert_eq!(
            (
                order.requested_shares,
                order.filled_shares,
                order.unfilled_shares
            ),
            (600, 400, 200)
        );
        assert_eq!(batch.unfilled_orders[2].reason, "suspended");
        Ok(())
    }

    #[test]
    fn splits_dividends_fractional_cash_and_odd_lot_exit() -> Result<(), String> {
        let mut ledger = StockLedger::new(
            &[20., 16.],
            &[20., 16.],
            &[false; 2],
            no_costs(),
            Some(&[100, 101]),
            Some(&[0, 1]),
        )?;
        assert_eq!(ledger.current().equity, 13616.);
        assert_eq!(
            ledger.current().actual_weights,
            [2000. / 13616., 1616. / 13616.]
        );
        let ex = ledger.step(
            &[f64::NAN; 2],
            &[10., 10.],
            &[10., 999.],
            &[true; 2],
            &[true; 2],
            &[false, true],
            Some(&[2., 1.5]),
            Some(&[0., 1.]),
            true,
        )?;
        assert_eq!(ex.valuation_prices, [10., 10.]);
        assert_eq!(ex.shares, [200, 151]);
        assert_eq!(ex.cash, 10106.);
        assert_eq!(ex.equity, 13616.);
        assert_eq!((ex.holding_pnl, ex.trading_pnl, ex.net_pnl), (0., 0., 0.));
        let sell = |ledger: &mut StockLedger| {
            ledger.step(
                &[0.; 2],
                &[10.; 2],
                &[10.; 2],
                &[true; 2],
                &[true; 2],
                &[false; 2],
                None,
                None,
                false,
            )
        };
        let partial = sell(&mut ledger)?;
        assert_eq!(partial.shares, [0, 1]);
        assert_eq!(
            partial.unfilled_orders,
            [UnfilledOrder {
                day: 2,
                symbol_idx: 1,
                side: "sell",
                requested_shares: 151,
                filled_shares: 150,
                unfilled_shares: 1,
                reason: "t_plus_one"
            }]
        );
        let sold = sell(&mut ledger)?;
        assert_eq!(sold.shares, [0, 0]);
        assert_eq!(sold.cash, 13616.);
        let result = ledger.finalize(None)?;
        assert_eq!(result.metrics.stat_start, 0);
        assert_eq!(result.metrics.total_return, 0.);
        Ok(())
    }

    #[test]
    fn blocked_and_rounded_orders_do_not_normalize_holdings() -> Result<(), String> {
        let mut ledger = StockLedger::new(
            &[10.; 6],
            &[10.; 6],
            &[false; 6],
            no_costs(),
            Some(&[100, 100, 100, 0, 0, 100]),
            None,
        )?;
        let row = ledger.step(
            &[0., 0., 0., 0.2, 0.05, 0.05],
            &[10., f64::NAN, 10., 10., 10., 10.],
            &[999., 10., 10., 10., 10., 10.],
            &[true, true, true, false, true, true],
            &[true, true, false, true, true, true],
            &[true, false, false, false, false, false],
            None,
            None,
            false,
        )?;
        let reasons: Vec<_> = row
            .unfilled_orders
            .iter()
            .map(|o| (o.side, o.reason, o.unfilled_shares))
            .collect();
        assert_eq!(
            reasons,
            [
                ("sell", "suspended", 100),
                ("sell", "invalid_price", 100),
                ("sell", "limit_down", 100),
                ("buy", "limit_up", 200),
                ("buy", "lot_rounding", 70),
                ("sell", "lot_rounding", 30)
            ]
        );
        assert_eq!(
            (row.blocked_orders, row.blocked_limit, row.blocked_susp),
            (4, 2, 2)
        );
        assert_eq!(row.actual_weights.iter().sum::<f64>(), 4000. / 14000.);
        Ok(())
    }

    #[test]
    fn same_day_buys_lock_until_next_session() -> Result<(), String> {
        let mut ledger = StockLedger::new(
            &[10.],
            &[10.],
            &[false],
            no_costs(),
            Some(&[200]),
            Some(&[100]),
        )?;
        let mut trade = |w, same_day| {
            ledger.step(
                &[w],
                &[10.],
                &[10.],
                &[true],
                &[true],
                &[false],
                None,
                None,
                same_day,
            )
        };
        assert_eq!(trade(0.5, true)?.shares, [600]);
        let partial = trade(0.25, true)?;
        assert_eq!(partial.shares, [500]);
        let order = &partial.unfilled_orders[0];
        assert_eq!(
            (order.reason, order.requested_shares, order.filled_shares),
            ("t_plus_one", 300, 100)
        );
        let blocked = trade(0., false)?;
        assert_eq!(blocked.blocked_t1, 1);
        assert_eq!(blocked.unfilled_orders[0].unfilled_shares, 500);
        assert_eq!(trade(0., false)?.shares, [0]);
        Ok(())
    }

    #[test]
    fn invalid_inputs_leave_ledger_unchanged() -> Result<(), String> {
        let init = |cfg, locked| {
            StockLedger::new(&[10.], &[10.], &[false], cfg, Some(&[1]), Some(&[locked]))
        };
        assert!(init(no_costs(), 2).is_err());
        assert!(init(
            StockBacktestConfig {
                slip_bps: f64::NAN,
                ..no_costs()
            },
            0
        )
        .is_err());
        assert!(init(
            StockBacktestConfig {
                init_cash: 0.,
                ..no_costs()
            },
            0
        )
        .is_err());
        let mut ledger = init(no_costs(), 1)?;
        for (ratio, div) in [
            (0., 0.),
            (f64::NAN, 0.),
            (1., -1.),
            (2., f64::INFINITY),
            (1., 11.),
        ] {
            assert!(ledger
                .step(
                    &[0.],
                    &[10.],
                    &[10.],
                    &[true],
                    &[true],
                    &[false],
                    Some(&[ratio]),
                    Some(&[div]),
                    false
                )
                .is_err());
            assert_eq!(ledger.current().day, 0);
            assert_eq!(ledger.locked_shares, [1]);
            assert_eq!(ledger.current().equity, 10010.);
        }
        assert!(ledger.finalize(Some(&[])).is_err());
        Ok(())
    }
}
