/**
 * Stage 5: Orders — 资金/仓位/杠杆、双时钟/费率、配置快照与 SSE 全链路异步回测 (closed_loop/stage5_orders.js)
 */

import { apiFetch, closedLoopApiPath, subscribeBacktestTask } from './api.js';
import { getSchema } from './market_schema.js';
import { buildStage1DataPayload } from './stage3_predictions.js';
import {
  parseCustomStrategyConfigJson,
  validateCustomStrategyConfigJson
} from './stage4_positions.js';
import {
  escapeHtml,
  formatPct,
  getMarket,
  getMarketState,
  showToast,
  store
} from './state.js';

let activeSubscriptionCancel = null;

export function onCashModeChange() {
  const mode = document.getElementById('cashModeSelect').value;
  const inp = document.getElementById('reserveCashInput');
  const cur = parseFloat(inp.value);
  if (!Number.isNaN(cur)) {
    if (mode === 'cash_reserve' && cur > 0.45) {
      inp.value = Math.max(0, 1.0 - cur).toFixed(2);
    } else if (mode === 'invest_ratio' && cur <= 0.45) {
      inp.value = Math.min(1.0, 1.0 - cur).toFixed(2);
    }
  }
  updateCashHint();
}

export function resolveInvestRatioFromUI() {
  const modeEl = document.getElementById('cashModeSelect');
  const inpEl = document.getElementById('reserveCashInput');
  if (!modeEl || !inpEl) return 0.98;
  const mode = modeEl.value;
  const raw = parseFloat(inpEl.value);
  if (Number.isNaN(raw)) return 0.98;
  if (mode === 'cash_reserve') {
    return Math.max(0.05, Math.min(1.0, 1.0 - raw));
  }
  return Math.max(0.05, Math.min(1.0, raw));
}

export function updateCashHint() {
  const inv = resolveInvestRatioFromUI();
  const cashPct = ((1.0 - inv) * 100).toFixed(1);
  const invPct = (inv * 100).toFixed(1);
  const el = document.getElementById('cashSemanticsHint');
  if (el) {
    el.textContent = '当前设定: ' + invPct + '% 目标仓位 · 预留 ' + cashPct + '% 现金';
  }
}

export function selectFeeMode(mode, ev) {
  if (ev && ev.target && ev.target.tagName === 'INPUT') {
    return;
  }
  const radio = document.querySelector('input[name="feeModeRadio"][value="' + mode + '"]');
  if (radio && !radio.checked) {
    radio.checked = true;
    onFeeModeChange();
  }
}

export function onFeeModeChange() {
  const checked = document.querySelector('input[name="feeModeRadio"]:checked');
  const mode = checked ? checked.value : 'asymmetric';
  const asymEl = document.getElementById('feeAsymmetricFields');
  const flatEl = document.getElementById('feeFlatFields');
  if (asymEl) asymEl.classList.toggle('hidden', mode !== 'asymmetric');
  if (flatEl) flatEl.classList.toggle('hidden', mode !== 'flat');
  const cAsym = document.getElementById('feeCardAsymmetric');
  const cFlat = document.getElementById('feeCardFlat');
  if (cAsym) cAsym.classList.toggle('active', mode === 'asymmetric');
  if (cFlat) cFlat.classList.toggle('active', mode === 'flat');
}

export function selectFutFeeMode(mode, ev) {
  if (ev && ev.target && ev.target.tagName === 'INPUT') {
    return;
  }
  const radio = document.querySelector('input[name="futFeeModeRadio"][value="' + mode + '"]');
  if (radio && !radio.checked) {
    radio.checked = true;
    onFutFeeModeChange();
  }
}

export function onFutFeeModeChange() {
  const checked = document.querySelector('input[name="futFeeModeRadio"]:checked');
  const mode = checked ? checked.value : 'realistic';
  const realEl = document.getElementById('futFeeRealisticFields');
  const flatEl = document.getElementById('futFeeFlatFields');
  if (realEl) realEl.classList.toggle('hidden', mode !== 'realistic');
  if (flatEl) flatEl.classList.toggle('hidden', mode !== 'flat');
  const cReal = document.getElementById('futFeeCardRealistic');
  const cFlat = document.getElementById('futFeeCardFlat');
  if (cReal) cReal.classList.toggle('active', mode === 'realistic');
  if (cFlat) cFlat.classList.toggle('active', mode === 'flat');
}

export function captureConfigSnapshot() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const exprEl = document.getElementById('factorExprInput');
  const adhoc = ms.adHocExpr.trim() || (exprEl ? exprEl.value.trim() : '');

  let effMethod = ms.predTab;
  if (market === 'futures' && ms.predTab === 'direct') {
    const dirSel = document.getElementById('futDirectMethodSelect');
    effMethod = (dirSel && dirSel.value) || ms.directFuturesMethod || 'direct';
  }

  const baseSnap = {
    signal_id: ms.predictionSignal ? ms.predictionSignal.signal_id : null,
    method: effMethod,
    factors: ms.factorPool,
    ad_hoc_expr: adhoc,
    current_postprocess: ms.postprocess,
    direct: {
      weights: ms.directWeights,
      zscore: document.getElementById('directZscoreCheck').checked
    },
    ml: {
      model: document.getElementById('mlModelSelect').value,
      target_label: document.getElementById('mlTargetInput').value.trim() || schema.defaultTargetLabel,
      purge: document.getElementById('mlPurgeInput').value.trim(),
      start_year: parseInt(document.getElementById('mlStartYear').value, 10) || (market === 'futures' ? 2022 : 2023),
      end_year: parseInt(document.getElementById('mlEndYear').value, 10) || (market === 'futures' ? 2024 : 2026),
      pred_parquet: document.getElementById('mlExistingParquet').value
    },
    dl: {
      arch: document.getElementById('dlArchSelect').value,
      seq_len: parseInt(document.getElementById('dlSeqLen').value, 10) || 20,
      epochs: parseInt(document.getElementById('dlEpochs').value, 10) || 18,
      n_folds: parseInt(document.getElementById('dlFolds').value, 10) || 4,
      n_seeds: parseInt(document.getElementById('dlSeeds').value, 10) || 3,
      pred_parquet: document.getElementById('dlExistingParquet').value
    },
    ext: {
      parquet_path: document.getElementById('extParquetPath').value.trim(),
      align_override: document.getElementById('extAlignOverride').value
    },
    data: buildStage1DataPayload(market),
    factors_meta: {
      pool: ms.factorPool.map((f) => ({
        name: f.name,
        type: f.type,
        code: f.code,
        postprocess: f.postprocess
      })),
      current_postprocess: ms.postprocess.slice()
    },
    predictions: {
      method: effMethod,
      strategy_style: ms.strategyStyle || 'cs',
      ext_parquet_path: document.getElementById('extParquetPath').value.trim(),
      ext_align_override: document.getElementById('extAlignOverride').value,
      signal: ms.predictionSignal ? { ...ms.predictionSignal } : null
    }
  };

  if (market === 'futures') {
    const optModeVal = document.getElementById('optModeSelect').value;
    const effPosMode = ms.posTab === 'qp' ? (optModeVal === 'lp' ? 'lp' : 'qp') : ms.posTab;
    const futStyle = (document.getElementById('futPosStyleSelect') && document.getElementById('futPosStyleSelect').value) || ms.strategyStyle || 'cs';
    const futFeeRadio = document.querySelector('input[name="futFeeModeRadio"]:checked');
    const futFeeMode = futFeeRadio ? futFeeRadio.value : 'realistic';
    const asymChecked = document.getElementById('extAsymToCheck').checked;
    const horizonChecked = document.getElementById('extHorizonCheck').checked;
    const isRule = ms.posTab === 'rule';

    const targetVol = isRule
      ? (parseFloat(document.getElementById('futTargetVolInput').value) || 0.12)
      : (parseFloat(document.getElementById('futQpTargetVolInput').value) || 0.12);
    const maxSingle = isRule
      ? (parseFloat(document.getElementById('futRuleMaxSingleW').value) || 0.12)
      : (document.getElementById('maxSingleW').value ? parseFloat(document.getElementById('maxSingleW').value) : 0.12);
    const maxGross = isRule
      ? (parseFloat(document.getElementById('futMaxGrossLevInput').value) || 2.0)
      : (parseFloat(document.getElementById('futQpMaxGrossInput').value) || 2.0);

    const netMinRaw = document.getElementById('futNetMinInput').value;
    const netMaxRaw = document.getElementById('futNetMaxInput').value;

    const rawTp = document.getElementById('turnoverPenaltyInput').value;
    const turnoverPenalty = rawTp !== '' && !Number.isNaN(parseFloat(rawTp)) ? parseFloat(rawTp) : 0.003;

    return {
      ...baseSnap,
      strategy_style: futStyle,
      positions: {
        mode: effPosMode,
        optimization_mode: optModeVal,
        strategy_style: futStyle,
        target_volatility: targetVol,
        vol_lookback: parseInt(document.getElementById('futVolLookbackInput').value, 10) || 20,
        cov_shrink_lookback: parseInt(document.getElementById('futCovLookbackInput').value, 10) || 120,
        max_single_weight: maxSingle,
        max_gross_leverage: maxGross,
        rebalance_buffer: parseFloat(document.getElementById('futRuleRebalBuf').value) || 0.0,
        sector_neutral_rule: document.getElementById('futSectorNeutralCheck').checked,
        net_exposure_min: netMinRaw !== '' ? parseFloat(netMinRaw) : null,
        net_exposure_max: netMaxRaw !== '' ? parseFloat(netMaxRaw) : null,
        max_daily_turnover: document.getElementById('maxDailyTo').value ? parseFloat(document.getElementById('maxDailyTo').value) : 1.0,
        risk_aversion: optModeVal === 'lp' ? 0 : (parseFloat(document.getElementById('riskAversionInput').value) || 1.0),
        alpha_scale: parseFloat(document.getElementById('futAlphaScaleInput').value) || 1.0,
        turnover_penalty: turnoverPenalty,
        buy_penalty: asymChecked ? (parseFloat(document.getElementById('asymBuyPen').value) || 1.0) : 1.0,
        sell_penalty: asymChecked ? (parseFloat(document.getElementById('asymSellPen').value) || 1.0) : 1.0,
        horizon_enabled: horizonChecked,
        horizon_persistence: horizonChecked ? (parseFloat(document.getElementById('horizonPersist').value) || 0.35) : 0.35,
        horizon_discount: horizonChecked ? (parseFloat(document.getElementById('horizonDiscount').value) || 0.80) : 0.80,
        hysteresis_band: document.getElementById('hysteresisBandInput').value ? (parseFloat(document.getElementById('hysteresisBandInput').value) || 0) : 0,
        style_bounds: ms.styleBounds.map((s) => ({ factor: s.factor, bound: parseFloat(s.bound) || 0 })),
        sector_bounds: ms.sectorBounds.map((s) => ({ sector: s.sector, bound: parseFloat(s.bound) || 0 })),
        custom: {
          strategy_class: document.getElementById('customStrategyClass').value.trim(),
          source_path: ms.customStrategySourcePath || '',
          code: document.getElementById('customStrategyCode').value,
          config: parseCustomStrategyConfigJson()
        }
      },
      orders: {
        initial_capital: parseFloat(document.getElementById('futInitCapitalInput').value) || 20000000,
        exec_clock: document.getElementById('futExecClockSelect').value || 'day_open_30m',
        max_margin_ratio: parseFloat(document.getElementById('futMaxMarginRatioInput').value) || 0.50,
        margin_safety_multiplier: parseFloat(document.getElementById('futMarginSafetyInput').value) || 1.1,
        lot_rounding: document.getElementById('futLotRoundingSelect').value || 'round',
        fee_mode: futFeeMode,
        flat_fee_rate: futFeeMode === 'flat' ? (parseFloat(document.getElementById('futFlatFeeRateInput').value) || 0.0003) : 0.0,
        slip_bps: futFeeMode === 'flat'
          ? (parseFloat(document.getElementById('futFlatSlipBpsInput').value) || 0.0)
          : (parseFloat(document.getElementById('futRealSlipBpsInput').value) || 0.0),
        use_panel_specs: document.getElementById('futUsePanelSpecsCheck').checked
      }
    };
  }

  // Stocks snapshot (100% backward compatible)
  const feeModeEl = document.querySelector('input[name="feeModeRadio"]:checked');
  const feeMode = feeModeEl ? feeModeEl.value : 'asymmetric';
  const effInvestRatio = resolveInvestRatioFromUI();
  const cashReserveRatio = Number(Math.max(0.0, 1.0 - effInvestRatio).toFixed(6));

  return {
    ...baseSnap,
    positions: {
      mode: ms.posTab,
      optimization_mode: document.getElementById('optModeSelect').value,
      solver_priority: document.getElementById('solverPriority').value.trim(),
      solver_threads: parseInt(document.getElementById('solverThreads').value, 10) || 1,
      allow_slack: document.getElementById('allowSlackCheck').checked,
      slack_penalty: parseFloat(document.getElementById('slackPenalty').value) || 1000,
      risk_aversion: document.getElementById('optModeSelect').value === 'lp'
        ? 0
        : (parseFloat(document.getElementById('riskAversionInput').value) || 0),
      turnover_penalty: parseFloat(document.getElementById('turnoverPenaltyInput').value) || 0,
      include_specific_risk: document.getElementById('optModeSelect').value === 'lp'
        ? false
        : document.getElementById('specificRiskCheck').checked,
      hysteresis_band: document.getElementById('hysteresisBandInput').value
        ? (parseFloat(document.getElementById('hysteresisBandInput').value) || 0)
        : 0,
      benchmark_mode: document.getElementById('benchModeSelect').value,
      proxy_rank_start: parseInt(document.getElementById('proxyRankStart').value, 10) || 301,
      proxy_rank_end: parseInt(document.getElementById('proxyRankEnd').value, 10) || 800,
      max_single_weight: document.getElementById('maxSingleW').value ? parseFloat(document.getElementById('maxSingleW').value) : null,
      max_active_weight: document.getElementById('maxActiveW').value ? parseFloat(document.getElementById('maxActiveW').value) : null,
      max_daily_turnover: document.getElementById('maxDailyTo').value ? parseFloat(document.getElementById('maxDailyTo').value) : null,
      industry_deviation: document.getElementById('industryDevInput').value ? parseFloat(document.getElementById('industryDevInput').value) : null,
      style_bounds: ms.styleBounds.map((s) => ({ factor: s.factor, bound: parseFloat(s.bound) || 0 })),
      extensions: {
        signal_shaper: document.getElementById('extShaperCheck').checked
          ? {
              power: parseFloat(document.getElementById('shaperPower').value) || 1.8,
              ind_neutral_weight: parseFloat(document.getElementById('shaperIndW').value) || 0,
              vol_weight: parseFloat(document.getElementById('shaperVolW').value) || 0,
              memory: parseFloat(document.getElementById('shaperMemory').value) || 0
            }
          : null,
        horizon: document.getElementById('extHorizonCheck').checked
          ? {
              persistence: parseFloat(document.getElementById('horizonPersist').value) || 0.35,
              discount: parseFloat(document.getElementById('horizonDiscount').value) || 0.80
            }
          : null,
        asymmetric_trade_penalty: document.getElementById('extAsymToCheck').checked
          ? {
              buy_penalty: parseFloat(document.getElementById('asymBuyPen').value) || 1.0,
              sell_penalty: parseFloat(document.getElementById('asymSellPen').value) || 0.45,
              buy_hurdle: parseFloat(document.getElementById('asymBuyHurdle').value) || 0.45
            }
          : null,
        adaptive_stress_guard: document.getElementById('extStressCheck').checked
          ? {
              lookback_days: parseInt(document.getElementById('stressWindow').value, 10) || 10,
              cumret_threshold: parseFloat(document.getElementById('stressCumret').value) || -0.03,
              stress_z_threshold: parseFloat(document.getElementById('stressZ').value) || 1.5,
              vol_multiplier: parseFloat(document.getElementById('stressVolMult').value) || 1.8,
              power_scale: parseFloat(document.getElementById('stressPowerScale').value) || 0.85,
              size_tilt: parseFloat(document.getElementById('stressSizeTilt').value) || 0.15
            }
          : null
      },
      rule: {
        method: document.getElementById('ruleMethodSelect').value,
        param_n: parseInt(document.getElementById('ruleParamN').value, 10) || 10,
        weighting: document.getElementById('ruleWeightingSelect').value,
        rebal_days: parseInt(document.getElementById('ruleRebalDays').value, 10) || 1,
        max_single_weight: parseFloat(document.getElementById('ruleMaxSingleW').value) || 0.05,
        rebalance_buffer: parseFloat(document.getElementById('ruleRebalBuf').value) || 0.0002,
        industry_neutral: document.getElementById('ruleIndNeutralCheck').checked
      },
      custom: {
        strategy_class: document.getElementById('customStrategyClass').value.trim(),
        source_path: ms.customStrategySourcePath || '',
        code: document.getElementById('customStrategyCode').value,
        config: parseCustomStrategyConfigJson()
      }
    },
    orders: {
      exec_price: document.getElementById('execPriceSelect').value,
      price_basis: document.getElementById('priceBasisSelect').value,
      initial_capital: parseFloat(document.getElementById('initCapitalInput').value) || 10000000,
      invest_ratio: effInvestRatio,
      cash_reserve_ratio: cashReserveRatio,
      reserve_cash: effInvestRatio,
      t_plus_1: document.getElementById('ruleT1Check').checked,
      lot_100: document.getElementById('ruleLotCheck').checked,
      block_suspended: document.getElementById('ruleSuspCheck').checked,
      block_limit: document.getElementById('ruleLimitCheck').checked,
      fee_mode: feeMode,
      commission_bps: parseFloat(document.getElementById('buyCommInput').value) || 1.0,
      min_commission: parseFloat(document.getElementById('minCommInput').value) || 5.0,
      stamp_duty_bps: feeMode === 'flat' ? 0 : (parseFloat(document.getElementById('stampDutyInput').value) || 5.0),
      transfer_fee_bps: feeMode === 'flat' ? 0 : (parseFloat(document.getElementById('transferFeeInput').value) || 0.1),
      slippage_bps: feeMode === 'flat'
        ? (parseFloat(document.getElementById('flatSlipBpsInput').value) || 0)
        : (parseFloat(document.getElementById('slippageInput').value) || 0),
      slip_ticks: parseFloat(document.getElementById('slipTicksInput').value) || 1.0,
      flat_fee_rate: parseFloat(document.getElementById('flatFeeRateInput').value) || 0.003
    }
  };
}

export function updateBacktestProgressUI(pct, label, targetMarket) {
  if (targetMarket && targetMarket !== getMarket()) return;
  const pFill = document.getElementById('btProgressFill');
  const pLbl = document.getElementById('btProgressLabel');
  const pPct = document.getElementById('btProgressPct');
  const pctClamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
  if (pFill) pFill.style.width = pctClamped + '%';
  if (pPct) pPct.textContent = pctClamped + '%';
  if (pLbl) pLbl.textContent = label;

  const s6Banner = document.getElementById('stage6RunningBanner');
  const s6Lbl = document.getElementById('stage6RunningLabel');
  const s6Pct = document.getElementById('stage6RunningPct');
  if (s6Banner && store.isRunningBacktest && store.runningMarket === getMarket()) {
    s6Banner.classList.remove('hidden');
    if (s6Lbl) s6Lbl.textContent = label;
    if (s6Pct) s6Pct.textContent = pctClamped + '%';
  } else if (s6Banner) {
    s6Banner.classList.add('hidden');
  }
}

export function renderStage5ExecSummary(res, targetMarket) {
  const market = targetMarket || (res && res.market) || getMarket();
  const box = document.getElementById('execSummaryBox');
  if (!box) return;
  if (!res) {
    box.classList.add('hidden');
    return;
  }
  document.getElementById('execSummaryRunId').textContent =
    'Run #' + res.id + ' (' + (res.run_folder || '') + ')';

  const es = res.execStats || {};
  const lbl1 = document.getElementById('sumLbl1');
  const lbl2 = document.getElementById('sumLbl2');
  const lbl3 = document.getElementById('sumLbl3');
  const lbl4 = document.getElementById('sumLbl4');

  if (market === 'futures') {
    if (lbl1) lbl1.textContent = '成交笔数 / 换月次数';
    if (lbl2) lbl2.textContent = '阻断拆解 (涨跌停/单边/无量/换月)';
    if (lbl3) lbl3.textContent = '平均保证金率 / 平均杠杆';
    if (lbl4) lbl4.textContent = '年化交易与换月成本拖累';

    document.getElementById('sumFilledOrders').textContent =
      (es.totalTrades || 0).toLocaleString() + ' 笔 / ' + (es.totalRolls || 0) + ' 次换月';
    const bEl = document.getElementById('sumBlockedBreakdown');
    bEl.textContent =
      (es.blockedLimitUp || 0) + '/' + (es.blockedLimitDown || 0) + '/' + (es.blockedUnilateral || 0) + '/' + (es.blockedNoVolume || 0) + '/' + (es.blockedRoll || 0) +
      ' (共 ' + (es.blockedTotal || 0) + ')';
    bEl.title = '涨停买阻断 / 跌停卖阻断 / 单边市阻断 / 无成交量 / 换月延迟阻断';
    document.getElementById('sumAvgPos').textContent =
      ((Number(res.avgMarginUtil) || 0) * 100).toFixed(1) + '% / ' + Number(res.avgLeverage || 0).toFixed(2) + 'x';
    const attrSum = (res.attribution && res.attribution.summary) || {};
    const totalDrag = (Number(attrSum.ann_fee_drag) || 0) + (Number(attrSum.ann_slippage_drag) || 0);
    document.getElementById('sumCostDrag').textContent = '-' + formatPct(totalDrag, false);
  } else {
    if (lbl1) lbl1.textContent = '累计成交笔数';
    if (lbl2) lbl2.textContent = '阻断订单拆解 (T+1 / 涨跌停 / 停牌)';
    if (lbl3) lbl3.textContent = '有效平均仓位';
    if (lbl4) lbl4.textContent = '年化交易成本拖累';

    document.getElementById('sumFilledOrders').textContent = (es.filledOrders || 0).toLocaleString() + ' 笔';
    const bEl = document.getElementById('sumBlockedBreakdown');
    bEl.textContent =
      (es.blockedT1 || 0) + ' / ' + (es.blockedLimit || 0) + ' / ' + (es.blockedSusp || 0) +
      ' (共 ' + (es.blockedTotal || 0) + ')';
    bEl.title = 'Rust 状态机精确统计 (T+1锁仓 / 涨跌停 / 停牌)；日频开盘统一调仓天然满足隔夜 T+1 交收';
    document.getElementById('sumAvgPos').textContent = ((Number(es.avgPos) || 0) * 100).toFixed(1) + '%';
    document.getElementById('sumCostDrag').textContent = '-' + formatPct(res.costDrag || 0, false);
  }
  box.classList.remove('hidden');
}

export async function executeFullBacktest() {
  if (store.isRunningBacktest) return;
  const market = getMarket();
  const ms = getMarketState(market);

  if (ms.posTab === 'custom') {
    const v = validateCustomStrategyConfigJson(true);
    if (!v.ok) {
      store.hooks.goToStage(4);
      document.getElementById('customStrategyConfig').focus();
      return;
    }
  }

  const cfg = captureConfigSnapshot();
  if (
    !cfg.signal_id &&
    (cfg.method === 'direct' || cfg.method === 'equal_weight' || cfg.method === 'rolling_icir') &&
    cfg.factors.length === 0 &&
    !cfg.ad_hoc_expr
  ) {
    showToast('尚未构建任何因子或选择外部信号，请先在 2. Factors 或 3. Predictions 输入信号源', 'warn');
    return;
  }

  store.isRunningBacktest = true;
  store.runningMarket = market;
  const btn = document.getElementById('runBacktestBtn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '回测任务运行中...';
  }
  const pBox = document.getElementById('btProgressBox');
  if (pBox) pBox.classList.remove('hidden');
  updateBacktestProgressUI(2, '正在提交异步回测任务...', market);

  if (store.backendOnline) {
    try {
      const accepted = await apiFetch(closedLoopApiPath(market, 'backtest/start'), {
        method: 'POST',
        body: JSON.stringify(cfg)
      });
      const taskId = accepted.task_id;
      updateBacktestProgressUI(4, '任务已启动 (' + taskId + ')，正在等待服务端进度推送...', market);

      await new Promise((resolve, reject) => {
        if (activeSubscriptionCancel) {
          activeSubscriptionCancel();
          activeSubscriptionCancel = null;
        }
        activeSubscriptionCancel = subscribeBacktestTask(market, taskId, {
          onProgress: (snap) => {
            const prog = snap.progress || {};
            const elapsedTxt = prog.elapsed_sec != null ? (' · 已耗时 ' + prog.elapsed_sec + 's') : '';
            const msg = (prog.stage || '正在执行回测...') + elapsedTxt;
            updateBacktestProgressUI(prog.pct || 5, msg, market);
          },
          onCompleted: (res) => {
            activeSubscriptionCancel = null;
            const newId = ms.runs.length + 1;
            res.id = newId;
            res.market = market;
            ms.runs.push(res);
            ms.currentRunId = newId;

            store.isRunningBacktest = false;
            store.runningMarket = null;
            updateBacktestProgressUI(100, '回测完成 (耗时 ' + res.elapsed_sec + 's)', market);
            if (getMarket() === market) {
              renderStage5ExecSummary(res, market);
              store.hooks.updateStepCompletionDots();
              store.hooks.renderReturnsView();
            }
            showToast('[' + getSchema(market).label + '] Run #' + newId + ' 全链路真实回测完成！', 'ok');
            resolve(res);
          },
          onFailed: (err) => {
            activeSubscriptionCancel = null;
            reject(err);
          }
        });
      });
    } catch (err) {
      store.isRunningBacktest = false;
      store.runningMarket = null;
      updateBacktestProgressUI(0, '回测失败: ' + err.message, market);
      showToast('回测执行失败: ' + err.message, 'warn');
    } finally {
      store.isRunningBacktest = false;
      store.runningMarket = null;
      if (btn) {
        btn.disabled = false;
        btn.textContent = '运行全链路回测 (Execute Backtest)';
      }
      const s6Banner = document.getElementById('stage6RunningBanner');
      if (s6Banner) s6Banner.classList.add('hidden');
    }
    return;
  }

  store.isRunningBacktest = false;
  store.runningMarket = null;
  updateBacktestProgressUI(100, '离线仿真完成', market);
  if (btn) {
    btn.disabled = false;
    btn.textContent = '运行全链路回测 (Execute Backtest)';
  }
  showToast('请启动 scripts/run_web.py 以执行真实 Rust 回测', 'warn');
}
