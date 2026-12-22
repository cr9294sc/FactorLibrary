"""期货 14 因子全因果风险模型与收益归因体系 (markets/futures/risk_model.py)。

严格采用全离线因果滚动估计（T 日归因与协方差严禁触碰 > T 日数据）：
- 因子暴露空间 (N x 14)：
  1 个市场截距 (MARKET)
  + 6 个期货标准风格 (SIZE, VOLATILITY, MOMENTUM, CARRY, INVENTORY, POSITIONING)
  + 7 个一级板块哑变量 (农产品, 能源化工, 有色金属, 黑色金属, 国债, 金融, 贵金属)
- 截面加权最小二乘（流动性平方根权重 + 活跃板块加权零和约束）；
- 指数加权 + Ledoit-Wolf / 对角收缩协方差矩阵 $\\Sigma_t = X_t F_t X_t^\\top + \\Delta_t$；
- 因果特质收益标签 $y_{\\text{idio}, h}$、在池等权商品基准指数 ($\\text{FutEqWeightIndex}$)、
  以及多维时间序列收益与成本分解归因。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from factorlib.core.panel import Panel
from factorlib.markets.futures.styles import compute_futures_styles

FUTURES_STYLE_FACTORS: tuple[str, ...] = (
    "SIZE",
    "VOLATILITY",
    "MOMENTUM",
    "CARRY",
    "INVENTORY",
    "POSITIONING",
)

FUTURES_SECTOR_NAMES: tuple[str, ...] = (
    "农产品",
    "能源化工",
    "有色金属",
    "黑色金属",
    "国债",
    "金融",
    "贵金属",
)

FUTURES_RISK_FACTORS: tuple[str, ...] = (
    "MARKET",
    *FUTURES_STYLE_FACTORS,
    *FUTURES_SECTOR_NAMES,
)

FUTURES_ASSET_CLASS_SECTORS: dict[str, tuple[str, ...]] = {
    "all": FUTURES_SECTOR_NAMES,
    "commodity": ("农产品", "能源化工", "有色金属", "黑色金属", "贵金属"),
    "financial": ("金融",),
    "bond": ("国债",),
}


def resolve_panel_sector_names(panel: Panel) -> list[str]:
    """解析 Panel 每个标的代码对应的标准一级板块中文名称（缺失返回空串）。"""
    _, N = panel.shape
    out = [""] * N
    if not panel.has_any_field("sector"):
        return out
    sec_mat = np.asarray(panel.get_any_field("sector"), dtype=np.float64)
    raw_map = panel.meta.get("sector_mapping")
    code_to_name: dict[int, str] = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            try:
                code_to_name[int(k)] = str(v).strip()
            except (TypeError, ValueError):
                continue

    for j in range(N):
        col = sec_mat[:, j]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        code = int(round(float(fin[-1])))
        if code in code_to_name:
            out[j] = code_to_name[code]
        elif 1 <= code <= len(FUTURES_SECTOR_NAMES):
            out[j] = FUTURES_SECTOR_NAMES[code - 1]
    return out


def build_asset_sector_mask(
    panel: Panel,
    *,
    asset_class: str = "all",
    sectors: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """生成 ``(N,)`` 布尔掩码，根据资产大类与指定一级板块过滤期货标的子集。"""
    _, N = panel.shape
    norm_cls = str(asset_class or "all").strip().lower()
    allowed_by_cls = set(FUTURES_ASSET_CLASS_SECTORS.get(norm_cls, FUTURES_SECTOR_NAMES))
    req_sectors = {str(s).strip() for s in (sectors or []) if str(s).strip()}

    if norm_cls == "all" and not req_sectors:
        return np.ones(N, dtype=bool)

    sym_sectors = resolve_panel_sector_names(panel)
    if not any(sym_sectors):
        return np.ones(N, dtype=bool)

    effective_set = allowed_by_cls & req_sectors if req_sectors else allowed_by_cls
    mask_n = np.array([sec in effective_set for sec in sym_sectors], dtype=bool)
    return mask_n


def compute_chained_daily_returns(
    panel: Panel,
    *,
    exec_clock: str = "default",
) -> np.ndarray:
    """严格因果计算期货主力同合约链式单日执行收益 ``r[t] = p_exit[t] / p_entry[t-1] - 1``。

    换月日 ``is_roll[t] == True`` 时以旧合约平仓价 ``exec_price_old[t]`` 退出，
    严禁将新旧合约跳空差价计入收益率；``r[t]`` 仅依赖 ``<= t`` 数据。
    """
    T, N = panel.shape
    ret = np.full((T, N), np.nan, dtype=np.float64, order="F")
    if T <= 1:
        return ret

    p_exec: np.ndarray | None = None
    p_old: np.ndarray | None = None

    if exec_clock == "day_open_30m" and panel.has_any_field("exec_vwap_day_open"):
        p_exec = np.asarray(panel.get_any_field("exec_vwap_day_open"), dtype=np.float64)
        p_old = (
            np.asarray(panel.get_any_field("exec_vwap_old_day_open"), dtype=np.float64)
            if panel.has_any_field("exec_vwap_old_day_open")
            else p_exec
        )
    elif exec_clock == "session_open_30m" and panel.has_any_field("exec_vwap_session_open"):
        p_exec = np.asarray(panel.get_any_field("exec_vwap_session_open"), dtype=np.float64)
        p_old = (
            np.asarray(panel.get_any_field("exec_vwap_old_session_open"), dtype=np.float64)
            if panel.has_any_field("exec_vwap_old_session_open")
            else p_exec
        )
    elif panel.has_any_field("exec_vwap"):
        p_exec = np.asarray(panel.get_any_field("exec_vwap"), dtype=np.float64)
        p_old = (
            np.asarray(panel.get_any_field("exec_vwap_old"), dtype=np.float64)
            if panel.has_any_field("exec_vwap_old")
            else p_exec
        )

    if p_exec is not None and p_old is not None:
        is_roll = (
            np.asarray(panel.get_any_field("is_roll"), dtype=np.float64) > 0.5
            if panel.has_any_field("is_roll")
            else np.zeros((T, N), dtype=bool)
        )
        p_entry = p_exec[:-1, :]
        p_exit = np.where(is_roll[1:, :], p_old[1:, :], p_exec[1:, :])
        valid = np.isfinite(p_entry) & np.isfinite(p_exit) & (p_entry > 0.0) & (p_exit > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(valid, (p_exit / p_entry) - 1.0, np.nan)
        ret[1:, :] = step
        return ret

    close = np.asarray(panel.get_any_field("close"), dtype=np.float64)
    p_entry = close[:-1, :]
    p_exit = close[1:, :]
    valid = np.isfinite(p_entry) & np.isfinite(p_exit) & (p_entry > 0.0) & (p_exit > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:, :] = np.where(valid, (p_exit / p_entry) - 1.0, np.nan)
    return ret


def compute_equal_weight_benchmark(
    panel: Panel,
    *,
    exec_clock: str = "default",
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构建无未来函数「在池等权链式商品指数」(FutEqWeightIndex)。

    日度收益 ``r_bench[t]`` 严格使用 ``t-1`` 日收盘已知的在池掩码对同合约链式执行收益等权平均。
    """
    T, _ = panel.shape
    ret_mat = compute_chained_daily_returns(panel, exec_clock=exec_clock)
    use_mask = np.asarray(panel.mask if mask is None else mask, dtype=bool)

    bench_ret = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        eligible = use_mask[t - 1, :] & np.isfinite(ret_mat[t, :])
        if np.any(eligible):
            bench_ret[t] = float(np.mean(ret_mat[t, eligible]))
    bench_nav = np.cumprod(1.0 + bench_ret)
    return bench_ret, bench_nav


@dataclass
class FuturesRiskModel:
    """期货 14 因子全因果结构化风险模型。"""

    factors: tuple[str, ...]
    style_factors: tuple[str, ...]
    sector_factors: tuple[str, ...]
    dates: np.ndarray
    symbols: list[str]
    exposures: np.ndarray  # (T, N, 14)
    daily_returns: np.ndarray  # (T, N)
    factor_returns: np.ndarray  # (T, 14)
    specific_returns: np.ndarray  # (T, N)

    @classmethod
    def fit(
        cls,
        panel: Panel,
        *,
        exec_clock: str = "default",
        min_obs: int = 8,
        ridge: float = 1e-2,
    ) -> FuturesRiskModel:
        """基于完整研究面板严格因果拟合 14 因子暴露、日度因子收益与特质残差。"""
        T, N = panel.shape
        n_factors = len(FUTURES_RISK_FACTORS)
        exposures = np.zeros((T, N, n_factors), dtype=np.float64)

        # 1. 市场截距
        exposures[:, :, 0] = 1.0

        # 2. 6 大期货标准风格因子（全部由 <= t 历史计算）
        styles = compute_futures_styles(panel)
        for idx, s_name in enumerate(FUTURES_STYLE_FACTORS):
            s_mat = styles.get(s_name)
            if s_mat is not None:
                exposures[:, :, 1 + idx] = np.nan_to_num(s_mat, nan=0.0)

        # 3. 7 大一级板块哑变量
        sec_offset = 1 + len(FUTURES_STYLE_FACTORS)
        sec_to_idx = {name: i for i, name in enumerate(FUTURES_SECTOR_NAMES)}
        sym_sectors = resolve_panel_sector_names(panel)
        for j, sec_name in enumerate(sym_sectors):
            s_i = sec_to_idx.get(sec_name)
            if s_i is not None:
                exposures[:, j, sec_offset + s_i] = 1.0

        # 4. 逐日 WLS + 活跃板块加权零和约束截面回归
        daily_ret = compute_chained_daily_returns(panel, exec_clock=exec_clock)
        adv20 = (
            np.asarray(panel.get_any_field("adv20_turnover"), dtype=np.float64)
            if panel.has_any_field("adv20_turnover")
            else None
        )
        turnover_mat = (
            np.asarray(panel.get_any_field("turnover"), dtype=np.float64)
            if panel.has_any_field("turnover")
            else None
        )

        factor_returns = np.zeros((T, n_factors), dtype=np.float64)
        specific_returns = np.full((T, N), np.nan, dtype=np.float64, order="F")

        for t in range(1, T):
            valid = panel.mask[t - 1, :] & np.isfinite(daily_ret[t, :])
            cnt = int(np.sum(valid))
            if cnt < 3:
                continue

            x_sub = exposures[t - 1, valid, :]
            y_sub = daily_ret[t, valid]

            # 流动性平方根加权
            w_reg = np.ones(cnt, dtype=np.float64)
            liq_src = (
                adv20[t - 1, valid]
                if adv20 is not None
                else (turnover_mat[t - 1, valid] if turnover_mat is not None else None)
            )
            if liq_src is not None:
                ok_liq = np.isfinite(liq_src) & (liq_src > 0.0)
                if np.any(ok_liq):
                    med_liq = float(np.median(liq_src[ok_liq]))
                    filled_liq = np.where(ok_liq, liq_src, med_liq)
                    w_reg = np.sqrt(np.maximum(filled_liq, 1.0))
            w_sum = float(np.sum(w_reg))
            if w_sum > 0.0:
                w_reg /= w_sum

            # 活跃板块零和约束: sum_{s in active} w_s * f_{t,s} = 0
            x_sec = x_sub[:, sec_offset:]
            sec_weights = x_sec.T @ w_reg
            active_secs = sec_weights > 1e-12
            n_active_sec = int(np.sum(active_secs))

            # 小截面共线性防护：自适应岭回归仅惩罚风格与板块斜率，保留市场截距自由估计
            eff_ridge = float(ridge) * max(
                1.0, float(n_factors) / max(1.0, float(cnt) - float(n_factors))
            )
            diag_pen = np.full(n_factors, eff_ridge, dtype=np.float64)
            diag_pen[0] = 1e-8
            h_mat = x_sub.T @ (w_reg[:, None] * x_sub) + np.diag(diag_pen)
            rhs = x_sub.T @ (w_reg * y_sub)

            f_t = np.zeros(n_factors, dtype=np.float64)
            solved = False
            if cnt >= min_obs and n_active_sec >= 2:
                c_vec = np.zeros((1, n_factors), dtype=np.float64)
                c_vec[0, sec_offset:] = sec_weights / float(np.sum(sec_weights))
                kkt = np.zeros((n_factors + 1, n_factors + 1), dtype=np.float64)
                kkt[:n_factors, :n_factors] = h_mat
                kkt[:n_factors, n_factors:] = c_vec.T
                kkt[n_factors:, :n_factors] = c_vec
                kkt_rhs = np.concatenate([rhs, np.zeros(1, dtype=np.float64)])
                try:
                    sol = np.linalg.solve(kkt, kkt_rhs)
                    f_t = sol[:n_factors]
                    solved = True
                except np.linalg.LinAlgError:
                    solved = False

            if not solved:
                try:
                    diag_fb = np.full(n_factors, max(eff_ridge, 1e-2), dtype=np.float64)
                    diag_fb[0] = 1e-8
                    h_fallback = x_sub.T @ (w_reg[:, None] * x_sub) + np.diag(diag_fb)
                    f_t = np.linalg.solve(h_fallback, rhs)
                except np.linalg.LinAlgError:
                    f_t = np.zeros(n_factors, dtype=np.float64)

            f_t = np.clip(np.nan_to_num(f_t, nan=0.0, posinf=0.5, neginf=-0.5), -0.50, 0.50)
            factor_returns[t, :] = f_t
            specific_returns[t, valid] = y_sub - (x_sub @ f_t)

        return cls(
            factors=FUTURES_RISK_FACTORS,
            style_factors=FUTURES_STYLE_FACTORS,
            sector_factors=FUTURES_SECTOR_NAMES,
            dates=np.asarray(panel.dates).copy(),
            symbols=list(panel.symbols),
            exposures=exposures,
            daily_returns=daily_ret,
            factor_returns=factor_returns,
            specific_returns=specific_returns,
        )

    def estimate_covariance(
        self,
        t_idx: int,
        *,
        lookback: int = 120,
        halflife: int = 60,
        shrinkage: float = 0.20,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """在截面日 ``t_idx`` 严格因果估计结构化协方差原料 ``(X_t, F_t, spec_var_t)``。

        仅使用 ``<= t_idx`` 的历史因子收益与特质残差，返回年化 PSD 因子协方差矩阵与年化特质方差向量。
        """
        T, N, K = self.exposures.shape
        t_clamped = max(0, min(int(t_idx), T - 1))
        x_t = self.exposures[t_clamped].copy()

        lo = max(1, t_clamped - max(10, int(lookback)) + 1)
        hi = t_clamped + 1
        win_len = hi - lo

        if win_len < 5:
            f_mat = np.eye(K, dtype=np.float64) * 0.02
            spec_var = np.full(N, 0.04, dtype=np.float64)
            return x_t, f_mat, spec_var

        f_win = self.factor_returns[lo:hi, :]
        u_win = self.specific_returns[lo:hi, :]

        lam = 0.5 ** (1.0 / max(1.0, float(halflife)))
        raw_w = lam ** np.arange(win_len - 1, -1, -1, dtype=np.float64)
        w = raw_w / float(np.sum(raw_w))

        f_mean = np.sum(w[:, None] * f_win, axis=0)
        f_centered = f_win - f_mean[None, :]
        f_cov = (f_centered.T @ (w[:, None] * f_centered)) * 252.0
        f_cov = 0.5 * (f_cov + f_cov.T)
        diag_f = np.diag(np.maximum(np.diag(f_cov), 1e-6))
        s = max(0.0, min(1.0, float(shrinkage)))
        f_shrunk = (1.0 - s) * f_cov + s * diag_f
        eigvals = np.linalg.eigvalsh(f_shrunk)
        min_eig = float(np.min(eigvals))
        if min_eig < 1e-8:
            f_shrunk = f_shrunk + (1e-8 - min_eig) * np.eye(K, dtype=np.float64)

        spec_var = np.full(N, 0.04, dtype=np.float64)
        for j in range(N):
            col = u_win[:, j]
            fin = np.isfinite(col)
            if int(np.sum(fin)) >= 5:
                wj = w[fin]
                wj = wj / float(np.sum(wj))
                mu_u = float(np.sum(wj * col[fin]))
                var_u = float(np.sum(wj * np.square(col[fin] - mu_u)) * 252.0)
                spec_var[j] = max(var_u, 1e-5)

        med_spec = float(np.median(spec_var))
        spec_var = np.clip((1.0 - 0.1 * s) * spec_var + (0.1 * s) * med_spec, 1e-5, 4.0)
        return x_t, f_shrunk, spec_var

    def compute_idiosyncratic_labels(
        self,
        horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
    ) -> dict[str, np.ndarray]:
        """从逐日特质残差前向复利生成纯特质收益标签 ``y_idio_{h}``。"""
        T, N = self.specific_returns.shape
        out: dict[str, np.ndarray] = {}
        u = self.specific_returns
        for h in horizons:
            h_int = max(1, int(h))
            lbl = np.full((T, N), np.nan, dtype=np.float64, order="F")
            if T > h_int:
                for t in range(T - h_int):
                    win = u[t + 1 : t + 1 + h_int, :]
                    valid = np.all(np.isfinite(win), axis=0)
                    if np.any(valid):
                        comp = np.prod(1.0 + win[:, valid], axis=0) - 1.0
                        lbl[t, valid] = comp
            out[f"y_idio_{h_int}"] = lbl
        return out

    def attribute_portfolio_returns(
        self,
        weights: np.ndarray,
        *,
        gross_pnl: np.ndarray,
        fee: np.ndarray,
        slippage: np.ndarray,
        roll_cost: np.ndarray,
        equity: np.ndarray,
        weight_basis: str = "target_weights",
    ) -> dict[str, Any]:
        """分解策略日度收益为 14 因子贡献 + 特质 Alpha + 手续费/滑点/换月成本。"""
        T, N = weights.shape
        K = len(self.factors)
        if self.exposures.shape[:2] != (T, N):
            raise ValueError(f"weights 形状 {weights.shape} 与风险模型 {(T, N)} 不一致")

        factor_attr = np.zeros((T, K), dtype=np.float64)
        idio_alpha = np.zeros(T, dtype=np.float64)
        gross_ret = np.zeros(T, dtype=np.float64)
        fee_drag = np.zeros(T, dtype=np.float64)
        slip_drag = np.zeros(T, dtype=np.float64)
        roll_drag = np.zeros(T, dtype=np.float64)

        for t in range(1, T):
            prev_e = max(float(equity[t - 1]), 1.0)
            w_prev = np.nan_to_num(weights[t - 1], nan=0.0)
            g_ret = float(gross_pnl[t]) / prev_e
            gross_ret[t] = g_ret
            exp_t = w_prev @ self.exposures[t - 1, :, :]
            f_contrib = exp_t * self.factor_returns[t, :]
            factor_attr[t, :] = f_contrib
            idio_alpha[t] = g_ret - float(np.sum(f_contrib))
            fee_drag[t] = float(fee[t]) / prev_e
            slip_drag[t] = float(slippage[t]) / prev_e
            roll_drag[t] = float(roll_cost[t]) / prev_e

        n_days = max(1, T - 1)
        ann = 252.0 / float(n_days)

        cum_factors = np.sum(factor_attr, axis=0)
        cum_market = float(cum_factors[0])
        cum_styles = {
            s_name: float(cum_factors[1 + idx]) for idx, s_name in enumerate(self.style_factors)
        }
        sec_offset = 1 + len(self.style_factors)
        cum_sectors = {
            sec_name: float(cum_factors[sec_offset + idx])
            for idx, sec_name in enumerate(self.sector_factors)
        }
        cum_idio = float(np.sum(idio_alpha))
        cum_fee = float(np.sum(fee_drag))
        cum_slip = float(np.sum(slip_drag))
        cum_roll = float(np.sum(roll_drag))
        cum_gross = float(np.sum(gross_ret))
        cum_net = cum_gross - cum_fee - cum_slip

        factor_rows = [
            {
                "factor": f_name,
                "category": "market" if idx == 0 else ("style" if idx < sec_offset else "sector"),
                "cum_return": round(float(cum_factors[idx]), 6),
                "ann_return": round(float(cum_factors[idx] * ann), 6),
            }
            for idx, f_name in enumerate(self.factors)
        ]

        return {
            "factors": factor_rows,
            "summary": {
                "cum_gross": round(cum_gross, 6),
                "cum_market": round(cum_market, 6),
                "cum_styles_total": round(sum(cum_styles.values()), 6),
                "cum_sectors_total": round(sum(cum_sectors.values()), 6),
                "cum_idio_alpha": round(cum_idio, 6),
                "cum_fee_drag": round(cum_fee, 6),
                "cum_slippage_drag": round(cum_slip, 6),
                "cum_roll_cost_drag": round(cum_roll, 6),
                "cum_net": round(cum_net, 6),
                "ann_gross": round(cum_gross * ann, 6),
                "ann_idio_alpha": round(cum_idio * ann, 6),
                "ann_fee_drag": round(cum_fee * ann, 6),
                "ann_slippage_drag": round(cum_slip * ann, 6),
                "ann_roll_cost_drag": round(cum_roll * ann, 6),
                "ann_net": round(cum_net * ann, 6),
                "attribution_weight_basis": str(weight_basis),
            },
            "cum_styles": {k: round(v, 6) for k, v in cum_styles.items()},
            "cum_sectors": {k: round(v, 6) for k, v in cum_sectors.items()},
            "daily_factor_attr": factor_attr,
            "daily_idio_alpha": idio_alpha,
        }


__all__ = [
    "FUTURES_ASSET_CLASS_SECTORS",
    "FUTURES_RISK_FACTORS",
    "FUTURES_SECTOR_NAMES",
    "FUTURES_STYLE_FACTORS",
    "FuturesRiskModel",
    "build_asset_sector_mask",
    "compute_chained_daily_returns",
    "compute_equal_weight_benchmark",
    "resolve_panel_sector_names",
]
