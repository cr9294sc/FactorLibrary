/**
 * 双市场差异化元数据与默认参数配置 (closed_loop/market_schema.js)
 * 严格遵循零预设原则：后处理链与风格/板块约束初始均为空白。
 */

export const BARRA_STYLES = [
  'SIZE', 'BETA', 'MOMENTUM', 'RESVOL', 'EARNYILD',
  'BTOP', 'GROWTH', 'LEVERAGE', 'LIQUIDTY', 'SIZENL'
];

export const FUTURES_STYLES = [
  'SIZE', 'VOLATILITY', 'MOMENTUM', 'CARRY', 'INVENTORY', 'POSITIONING'
];

export const FUTURES_SECTORS = [
  '农产品', '能源化工', '有色金属', '黑色金属', '国债', '金融', '贵金属'
];

export const FUTURES_ASSET_CLASS_SECTORS = {
  all: FUTURES_SECTORS.slice(),
  commodity: ['农产品', '能源化工', '有色金属', '黑色金属', '贵金属'],
  financial: ['金融'],
  bond: ['国债']
};

export const FUTURES_CATEGORY_LABELS = {
  raw: '基础行情',
  price_adj: '复权量价',
  volume: '量仓成交',
  microstructure: '分钟微观结构',
  term_structure: '期限结构',
  inventory: '仓单库存',
  positioning: '龙虎榜持仓',
  标准研究协议_alias: '标准别名',
  universe: '可交易池',
  exec: '执行时钟',
  spec: '合约规格',
  meta: '元数据',
  styles: '期货6风格'
};

export const POSTPROCESS_OPS = [
  { value: 'baseUniMask', placeholder: '无参数 (基础可交易池掩码)' },
  { value: 'trdMask', placeholder: '无参数 (涨跌停/停牌可交易掩码)' },
  { value: 'dropNewStock', placeholder: '上市天数阈值，例如: 120 (期货一般无需开启)' },
  { value: 'MAD', placeholder: '中位差倍数，例如: 3.0' },
  { value: 'winsor', placeholder: '双侧缩尾比例，例如: 0.025' },
  { value: 'indNeut', placeholder: '分组字段，例如: sector 或 barra_industry', futuresPlaceholder: '板块字段: sector (7大一级板块)' },
  { value: 'riskNeut', placeholder: '单风格名，例如: SIZE', futuresPlaceholder: '单风格名，例如: CARRY 或 VOLATILITY' },
  { value: 'riskNeutMulti', placeholder: '多风格逗号分隔，例如: SIZE,RESVOL', futuresPlaceholder: '多风格逗号分隔，例如: SIZE,VOLATILITY,CARRY' },
  { value: 'zScore', placeholder: '无参数 (截面 Z-Score 标准化)' },
  { value: 'rank', placeholder: '无参数 (截面 [0,1] 秩变换)' },
  { value: 'decay', placeholder: '等权滑动窗口，例如: 5' },
  { value: 'emadecay', placeholder: '指数衰减窗口，例如: 5' }
];

const STOCKS_FALLBACK_VARS = [
  { name: 'close_hfq', cat: '行情', desc: '后复权收盘价 (1d)' },
  { name: 'open_hfq', cat: '行情', desc: '后复权开盘价 (1d)' },
  { name: 'high_hfq', cat: '行情', desc: '后复权最高价 (1d)' },
  { name: 'low_hfq', cat: '行情', desc: '后复权最低价 (1d)' },
  { name: 'vwap_adj', cat: '行情', desc: '后复权全天均价 (1d)' },
  { name: 'volume', cat: '行情', desc: '日成交量 (股)' },
  { name: 'amount', cat: '行情', desc: '日成交金额 (CNY)' },
  { name: 'log_amount', cat: '行情', desc: '成交金额自然对数' },
  { name: 'turnover_rate', cat: '估值换手', desc: '日换手率' },
  { name: 'c2c_ret', cat: '收益', desc: '日频 Close-to-Close 收益率 (daily_derived_returns_c2c_1d)' },
  { name: 'intra_ret', cat: '收益', desc: '日内 Open-to-Close 收益率 (daily_derived_returns_intra)' },
  { name: 'mkt_cap', cat: '估值换手', desc: '总市值' },
  { name: 'float_mkt_cap', cat: '估值换手', desc: '流通市值' },
  { name: 'pe_ttm', cat: '估值换手', desc: '市盈率 TTM' },
  { name: 'pb', cat: '估值换手', desc: '市净率 LF' },
  { name: 'sector', cat: '行业', desc: '申万一级行业分类编码' },
  { name: 'barra_size', cat: 'CNE5', desc: 'Barra 规模风格暴露 (SIZE / barra_cne5_size)' },
  { name: 'barra_beta', cat: 'CNE5', desc: 'Barra 市场贝塔暴露 (BETA / barra_cne5_beta)' },
  { name: 'barra_momentum', cat: 'CNE5', desc: 'Barra 动量风格暴露 (MOMENTUM)' },
  { name: 'barra_resvol', cat: 'CNE5', desc: 'Barra 残差波动率暴露 (RESVOL)' },
  { name: 'barra_btop', cat: 'CNE5', desc: 'Barra 账面市值比暴露 (BTOP)' },
  { name: 'barra_earnyild', cat: 'CNE5', desc: 'Barra 盈利收益率暴露 (EARNYILD)' },
  { name: 'barra_growth', cat: 'CNE5', desc: 'Barra 成长风格暴露 (GROWTH)' },
  { name: 'barra_leverage', cat: 'CNE5', desc: 'Barra 杠杆风格暴露 (LEVERAGE)' },
  { name: 'barra_liquidty', cat: 'CNE5', desc: 'Barra 流动性风格暴露 (LIQUIDTY)' },
  { name: 'barra_sizenl', cat: 'CNE5', desc: 'Barra 非线性规模暴露 (SIZENL)' },
  { name: 'barra_industry', cat: 'CNE5', desc: 'Barra 31 行业分类编码' }
];

const FUTURES_FALLBACK_VARS = [
  { name: 'open', cat: '复权量价', desc: '主力后复权开盘价' },
  { name: 'high', cat: '复权量价', desc: '主力后复权最高价' },
  { name: 'low', cat: '复权量价', desc: '主力后复权最低价' },
  { name: 'close', cat: '复权量价', desc: '主力后复权收盘价' },
  { name: 'settle', cat: '复权量价', desc: '主力后复权结算价' },
  { name: 'vwap', cat: '复权量价', desc: '主力后复权日均价' },
  { name: 'volume', cat: '量仓成交', desc: '主力合约成交量 (手)' },
  { name: 'turnover', cat: '量仓成交', desc: '主力合约成交额 (CNY)' },
  { name: 'open_interest', cat: '量仓成交', desc: '主力合约持仓量 (手)' },
  { name: 'oi_chg', cat: '量仓成交', desc: '持仓量日变化' },
  { name: 'rv', cat: '分钟微观结构', desc: '日内1分钟已实现波动率' },
  { name: 'rv_up', cat: '分钟微观结构', desc: '日内上行半方差波动率' },
  { name: 'rv_down', cat: '分钟微观结构', desc: '日内下行半方差波动率' },
  { name: 'ret_last30', cat: '分钟微观结构', desc: '尾盘30分钟动量收益' },
  { name: 'ret_first30', cat: '分钟微观结构', desc: '开盘30分钟动量收益' },
  { name: 'spread_night_day', cat: '分钟微观结构', desc: '夜盘与日盘收益差' },
  { name: 'vol_conc', cat: '分钟微观结构', desc: '日内成交量集中度 (HHI)' },
  { name: 'amp', cat: '分钟微观结构', desc: '日内振幅 (High-Low)/PrevSettle' },
  { name: 'skew_intra', cat: '分钟微观结构', desc: '日内1分钟收益偏度' },
  { name: 'kurt_intra', cat: '分钟微观结构', desc: '日内1分钟收益峰度' },
  { name: 'vwap_dev', cat: '分钟微观结构', desc: '收盘价相对日内VWAP偏离' },
  { name: 'ry_main_sub', cat: '期限结构', desc: '主力与次主力月度展期基差' },
  { name: 'ry_ann', cat: '期限结构', desc: '年化展期收益率 (Carry)' },
  { name: 'ry_near_main', cat: '期限结构', desc: '近月与主力展期基差' },
  { name: 'wh_chg5', cat: '仓单库存', desc: '注册仓单5日变化率' },
  { name: 'wh_z60', cat: '仓单库存', desc: '注册仓单60日时序 Z-Score' },
  { name: 'mr_net_ratio', cat: '龙虎榜持仓', desc: '前20席位净多空持仓比' },
  { name: 'mr_cr20', cat: '龙虎榜持仓', desc: '前20席位持仓集中度' },
  { name: 'mr_net_ratio_chg5', cat: '龙虎榜持仓', desc: '前20净持仓比5日变化' },
  { name: 'sector', cat: '板块', desc: '期货7大一级板块编码' }
];

const FALLBACK_OPS = [
  { name: 'ts_mean(x, d)', insert: 'ts_mean(, 20)', cat: '时序', desc: 'd 日滚动均值' },
  { name: 'ts_sum(x, d)', insert: 'ts_sum(, 5)', cat: '时序', desc: 'd 日滚动求和' },
  { name: 'ts_std(x, d)', insert: 'ts_std(, 20)', cat: '时序', desc: 'd 日滚动标准差' },
  { name: 'ts_corr(x, y, d)', insert: 'ts_corr(, , 20)', cat: '时序', desc: 'd 日滚动皮尔逊相关系数' },
  { name: 'ts_cov(x, y, d)', insert: 'ts_cov(, , 20)', cat: '时序', desc: 'd 日滚动协方差' },
  { name: 'ts_max(x, d)', insert: 'ts_max(, 20)', cat: '时序', desc: 'd 日滚动最大值' },
  { name: 'ts_min(x, d)', insert: 'ts_min(, 20)', cat: '时序', desc: 'd 日滚动最小值' },
  { name: 'ts_rank(x, d)', insert: 'ts_rank(, 20)', cat: '时序', desc: 'd 日滚动时序分位排名' },
  { name: 'ts_decay_linear(x, d)', insert: 'ts_decay_linear(, 10)', cat: '时序', desc: 'd 日线性衰减加权均值' },
  { name: 'pct_change(x, d)', insert: 'pct_change(, 5)', cat: '时序', desc: 'd 日收益率变动' },
  { name: 'delta(x, d)', insert: 'delta(, 5)', cat: '时序', desc: 'd 日一阶差分' },
  { name: 'shift(x, d)', insert: 'shift(, 1)', cat: '时序', desc: '向历史滞后 d 日 (严格 d >= 1)' },
  { name: 'cs_zscore(x)', insert: 'cs_zscore()', cat: '截面', desc: '截面去均值除标准差' },
  { name: 'weighted_zscore(x, cap)', insert: 'weighted_zscore(, mkt_cap)', cat: '截面', desc: 'Barra 市值加权截面标准化' },
  { name: 'cs_wls_residual(y, w, x1, ...)', insert: 'cs_wls_residual(, mkt_cap, )', cat: '截面', desc: '截面多元加权最小二乘回归残差' },
  { name: 'rank(x)', insert: 'rank()', cat: '截面', desc: '截面分位排名 [0, 1]' },
  { name: 'neg(x)', insert: 'neg()', cat: '算术', desc: '取反 (-x)' },
  { name: 'abs(x)', insert: 'abs()', cat: '算术', desc: '绝对值' },
  { name: 'log(x)', insert: 'log()', cat: '算术', desc: '自然对数' },
  { name: 'sign(x)', insert: 'sign()', cat: '算术', desc: '符号函数' },
  { name: 'add(x, y)', insert: 'add(, )', cat: '算术', desc: '逐元素相加' },
  { name: 'sub(x, y)', insert: 'sub(, )', cat: '算术', desc: '逐元素相减' },
  { name: 'mul(x, y)', insert: 'mul(, )', cat: '算术', desc: '逐元素相乘' },
  { name: 'div(x, y)', insert: 'div(, )', cat: '算术', desc: '逐元素安全相除' }
];

const STOCKS_CUSTOM_CODE = `import cvxpy as cp
import numpy as np
import pandas as pd
from external_sim.pcmaster.StrategyBase import StrategyBase


class CustomRebalanceStrategy(StrategyBase):
    def generate_positions(self, signals, last_hold):
        index = signals.index
        n = len(index)
        cap = float(self.config.get("h_max", 0.02))
        limit = float(self.config.get("tvr", 0.3))
        trade_pen = float(self.config.get("trade_penalty", 0.5))

        s = pd.Series(signals).replace([np.inf, -np.inf], np.nan)
        k = int(s.count())
        score = ((s.rank() - (k + 1) / 2.0) * (2.0 / max(1, k - 1))).fillna(0.0).to_numpy()

        w = cp.Variable(n)
        constraints = [w >= 0, w <= cap, cp.sum(w) == 1]
        obj = score @ w
        if last_hold is not None:
            prev = last_hold.reindex(index).fillna(0.0).astype(float)
            if float(prev.sum()) > 1e-12:
                prev = prev / float(prev.sum())
            turnover = cp.norm1(w - prev.to_numpy())
            constraints.append(turnover <= limit)
            obj -= trade_pen * turnover

        prob = cp.Problem(cp.Maximize(obj), constraints)
        prob.solve(solver=cp.MOSEK, mosek_params={"MSK_IPAR_NUM_THREADS": 1})
        res = pd.Series(np.asarray(w.value, dtype=float), index=index).clip(lower=0.0, upper=cap)
        return res / float(res.sum())`;

const FUTURES_CUSTOM_CODE = `import numpy as np
from factorlib.core.optimizer_base import StrategyBase


class FuturesVolTargetCtaStrategy(StrategyBase):
    """期货时序/截面波动率平价示例策略 (严格仅访问 <= t 只读切片)。"""

    def generate_positions(self, signals, last_hold):  # noqa: ARG002
        keys = list(signals.keys())
        raw = np.array([float(signals[k]) for k in keys], dtype=np.float64)
        valid = np.isfinite(raw)
        w = np.zeros_like(raw)
        if not np.any(valid):
            return dict(zip(keys, w.tolist()))

        style = str(self.config.get("strategy_style", "ts")).lower()
        max_single = float(self.config.get("max_single_weight", 0.12))
        max_gross = float(self.config.get("max_gross_leverage", 2.0))
        target_vol = float(self.config.get("target_volatility", 0.12))

        s = np.where(valid, raw, 0.0)
        if style == "cs":
            s[valid] = s[valid] - float(np.mean(s[valid]))

        vols = np.asarray(self.dataloader.vol, dtype=np.float64)
        all_syms = getattr(self.dataloader, "symbols", None)
        if all_syms is not None and len(all_syms) == vols.size:
            vol_map = dict(zip(all_syms, vols.tolist()))
            aligned_vols = np.array([float(vol_map.get(k, 0.20)) for k in keys], dtype=np.float64)
        elif vols.size == len(keys):
            aligned_vols = vols
        else:
            aligned_vols = np.full(len(keys), 0.20, dtype=np.float64)
        inv_vol = 1.0 / np.maximum(aligned_vols, 0.03)
        raw_w = s * inv_vol
        gross = float(np.sum(np.abs(raw_w)))
        if gross > 1e-12:
            scale = min(max_gross, target_vol * 8.0) / gross
            w = np.clip(raw_w * scale, -max_single, max_single)
            cur_gross = float(np.sum(np.abs(w)))
            if cur_gross > max_gross > 0.0:
                w = w * (max_gross / cur_gross)
        return dict(zip(keys, w.tolist()))`;

export const MARKET_SCHEMAS = {
  stocks: {
    id: 'stocks',
    label: 'A 股',
    pageTitle: 'FactorLibrary — A股量化六阶闭环工作台',
    brandSubtitle: 'A股量化六阶闭环工作台',
    stage1Title: '1. Data · 双源数据底座与桥接设定',
    stage2DictTitle: 'A 股变量与 Rust 算子词典',
    stage2ExprPlaceholder: '在此输入自由 DSL 表达式，例如: neg(ts_sum(c2c_ret, 5))',
    stage2PyPlaceholder: `import numpy as np

def compute(context):
    close = context["close_hfq"]
    ret = context["c2c_ret"]
    # 在此编写自定义因果计算逻辑
    return -ret`,
    stage3Title: '3. Predictions · 信号合成、Walk-Forward 训练与 SignalBridge 投影',
    stage3Desc: '将第 2 步产出的单个或多个因子，通过直接透传、自定义线性加权、Purged Walk-Forward ML、PyTorch 1d DL 或外部 Parquet 宽表/长表，统一合成为横截面 Alpha 预测矩阵并经 SignalBridge 单向投影至 barra 网格 (T × N)。',
    stage4Title: '4. Positions · 组合构建、Barra 风险约束与本地 MOSEK 求解',
    stage5Title: '5. Orders · Rust 实盘状态机撮合与交易成本设定',
    stage6Title: '6. Returns · 绩效监控、Barra 风险归因与 Adjustment 反馈调优',
    defaultDates: { start: '2024-01-01', end: '2026-11-10' },
    defaultTargetLabel: 'y_idio_5',
    quickTargetLabels: ['y_idio_1', 'y_idio_2', 'y_idio_5', 'y_idio_10', 'y_1', 'y_2', 'y_5', 'y_10'],
    defaultExtPath: 'data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet',
    defaultGpConfigPath: 'configs/stocks/gp_default.yaml',
    defaultPosTab: 'qp',
    posTabLabels: {
      qp: 'Barra 凸优化 (QP / 纯 LP)',
      rule: '简单规则构建 (分位 / Top-N / 信号加权)',
      custom: '自定义 StrategyBase (Python 脚本)'
    },
    lpCap: {
      recommended: 0.015,
      recommendedStr: '0.015',
      warnAbove: 0.05,
      rangeText: '1%~2%',
      unitLabel: '单票上限',
      placeholderLp: 'LP 推荐 0.01~0.02，如 0.015',
      placeholderDefault: '留空表示不限制，如 0.03'
    },
    styles: BARRA_STYLES,
    defaultStyleBound: '0.15',
    defaultMaxSingleW: '',
    defaultRiskAversion: '1.5',
    defaultTurnoverPenalty: '0.0015',
    defaultCustomCode: STOCKS_CUSTOM_CODE,
    defaultCustomConfigJson: `{
  "h_max": 0.00625,
  "tvr": 0.3,
  "mode": "horizon",
  "trade_penalty": 0.7
}`,
    defaultInitCapital: 10000000,
    fallbackVars: STOCKS_FALLBACK_VARS,
    fallbackOps: FALLBACK_OPS,
    exportFilenames: {
      yaml: 'factor_lab_stocks_config.yaml',
      cli: 'run_stocks_backtest.sh',
      strategy: 'strategy.py'
    },
    exportTitlePrefix: 'external_sim 策略源码',
    exportTab3Label: '3. 外部兼容策略 (strategy.py)'
  },
  futures: {
    id: 'futures',
    label: '期货',
    pageTitle: 'FactorLibrary — 期货量化六阶闭环工作台',
    brandSubtitle: '期货量化六阶闭环工作台',
    stage1Title: '1. Data · 期货全历史双执行时钟与板块池筛选',
    stage2DictTitle: '期货变量与 Rust 算子词典',
    stage2ExprPlaceholder: '在此输入自由 DSL 表达式，例如: cs_zscore(ry_ann)',
    stage2PyPlaceholder: `import numpy as np

def compute(context):
    close = context["close"]
    ry = context["ry_ann"]
    # 在此编写严格因果的期货量价/期限结构计算逻辑
    return ry`,
    stage3Title: '3. Predictions · 14 因子风险剥离与 CS / TS 信号合成',
    stage3Desc: '支持横截面多空 (CS) 与时序 CTA (TS) 双流派：将第 2 步因子通过透传、等权、滚动 ICIR、Purged WF ML/DL 或外部 Parquet 合成为预测信号，并与期货 14 因子风险模型计算总/特质 RankIC 与 5 分位 / TS 胜率诊断。',
    stage4Title: '4. Positions · 四模式期货组合构建 (Rule / LP / 14因子 QP / StrategyBase)',
    stage5Title: '5. Orders · Rust futures.rs v2 动态规格与换月延迟撮合',
    stage6Title: '6. Returns · 绝对收益监控、14 因子归因与品种穿透诊断',
    defaultDates: { start: '2022-01-04', end: '2024-12-31' },
    defaultTargetLabel: 'y_5',
    quickTargetLabels: ['y_1', 'y_3', 'y_5', 'y_10', 'y_20', 'y_session_1', 'y_session_5', 'y_idio_5'],
    defaultExtPath: '',
    defaultGpConfigPath: 'configs/futures/gp_default.yaml',
    defaultPosTab: 'rule',
    posTabLabels: {
      qp: '期货 14 因子凸优化 (QP / 纯 LP)',
      rule: '期货规则构建 (波动率平价 / 板块中性)',
      custom: '自定义 StrategyBase (CTA 脚本)'
    },
    lpCap: {
      recommended: 0.12,
      recommendedStr: '0.12',
      warnAbove: 0.25,
      rangeText: '10%~15%',
      unitLabel: '单品种上限',
      placeholderLp: 'LP 推荐 0.10~0.15，如 0.12',
      placeholderDefault: '例如 0.12 (12% 单品种上限)'
    },
    styles: FUTURES_STYLES,
    defaultStyleBound: '0.25',
    defaultMaxSingleW: '0.12',
    defaultRiskAversion: '1.0',
    defaultTurnoverPenalty: '0.002',
    defaultCustomCode: FUTURES_CUSTOM_CODE,
    defaultCustomConfigJson: `{
  "strategy_style": "ts",
  "max_single_weight": 0.12,
  "max_gross_leverage": 2.0,
  "target_volatility": 0.12
}`,
    defaultInitCapital: 20000000,
    fallbackVars: FUTURES_FALLBACK_VARS,
    fallbackOps: FALLBACK_OPS,
    exportFilenames: {
      yaml: 'factor_lab_futures_config.yaml',
      cli: 'run_futures_backtest.sh',
      strategy: 'futures_strategy.py'
    },
    exportTitlePrefix: 'futures_strategy.py',
    exportTab3Label: '3. 外部兼容策略 (futures_strategy.py)'
  }
};

export function getSchema(market) {
  return MARKET_SCHEMAS[market === 'futures' ? 'futures' : 'stocks'];
}
