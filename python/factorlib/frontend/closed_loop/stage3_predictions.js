/**
 * Stage 3: Predictions — 多因子合成、外部 Parquet 与期货 CS/TS 诊断 (closed_loop/stage3_predictions.js)
 */

import { apiFetch, closedLoopApiPath, marketApiPath } from './api.js';
import { renderMiniQuantileSvg } from './charts.js';
import { getSchema } from './market_schema.js';
import { pollAsyncRunStatus } from './stage2_factors.js';
import {
  escapeHtml,
  getMarket,
  getMarketState,
  showToast,
  store
} from './state.js';

export function switchPredTab(tab) {
  const ms = getMarketState();
  ms.predTab = tab;
  ['direct', 'ml', 'dl', 'ext'].forEach((t) => {
    const tb = document.getElementById('ptab-' + t);
    const pn = document.getElementById('ppanel-' + t);
    if (tb) tb.classList.toggle('active', t === tab);
    if (pn) pn.classList.toggle('hidden', t !== tab);
  });
}

export function updateDirectWeight(id, val) {
  const ms = getMarketState();
  ms.directWeights[id] = parseFloat(val) || 0;
}

export function updateAdHocExpr(val) {
  const ms = getMarketState();
  ms.adHocExpr = val;
}

export function onFuturesDirectMethodChange(val) {
  const ms = getMarketState('futures');
  ms.directFuturesMethod = val || 'direct';
}

export function onFuturesStrategyStyleChange(style) {
  const norm = style === 'ts' ? 'ts' : 'cs';
  const ms = getMarketState('futures');
  ms.strategyStyle = norm;

  const s2Sel = document.getElementById('probeStyleSelect');
  const s3Sel = document.getElementById('futStrategyStyleSelect');
  const s4Sel = document.getElementById('futPosStyleSelect');
  if (s2Sel) s2Sel.value = norm;
  if (s3Sel) s3Sel.value = norm;
  if (s4Sel) s4Sel.value = norm;

  const zChk = document.getElementById('directZscoreCheck');
  if (zChk && getMarket() === 'futures') {
    zChk.checked = (norm === 'cs');
  }

  const netMin = document.getElementById('futNetMinInput');
  const netMax = document.getElementById('futNetMaxInput');
  if (netMin && netMax) {
    if (norm === 'ts') {
      if (netMin.value === '-0.05') netMin.value = '-2.0';
      if (netMax.value === '0.05') netMax.value = '2.0';
    } else {
      if (netMin.value === '-2.0') netMin.value = '-0.05';
      if (netMax.value === '2.0') netMax.value = '0.05';
    }
  }
}

export function syncStage3FactorsUI() {
  const market = getMarket();
  const ms = getMarketState(market);
  const directBox = document.getElementById('directFactorWeightsArea');
  const mlBox = document.getElementById('mlFactorCheckboxes');
  const dlBox = document.getElementById('dlFactorCheckboxes');
  if (!directBox || !mlBox || !dlBox) return;

  const exprPh = market === 'futures' ? '例如: cs_zscore(ry_ann)' : '例如: neg(ts_sum(c2c_ret, 5))';

  if (ms.factorPool.length === 0) {
    const draftExprEl = document.getElementById('factorExprInput');
    const draftExpr = draftExprEl ? draftExprEl.value.trim() : '';
    if (!ms.adHocExpr && draftExpr) ms.adHocExpr = draftExpr;
    directBox.innerHTML =
      '<div style="background:var(--bg-canvas); border:var(--border-soft); padding:12px;">' +
      '<div class="muted" style="font-size:12px; margin-bottom:8px;">第 2 步因子池当前为空。你可以返回第 2 步添加因子，或直接在此输入临时单因子 DSL 表达式透传：</div>' +
      '<input type="text" class="mono" value="' + escapeHtml(ms.adHocExpr) + '" placeholder="' + exprPh + '" oninput="updateAdHocExpr(this.value)" />' +
      '</div>';
    const emptyHint = '<span class="muted" style="font-size:12px;">第 2 步因子池为空（可返回第 2 步添加多个因子，或在下方下拉框直接选择已有 predictions.parquet）。</span>';
    mlBox.innerHTML = emptyHint;
    dlBox.innerHTML = emptyHint;
    return;
  }

  if (ms.factorPool.length === 1) {
    const f = ms.factorPool[0];
    directBox.innerHTML =
      '<div class="pool-item" style="margin-bottom:0;">' +
      '<div class="mono"><strong>' + escapeHtml(f.name) + '</strong> <span class="muted">(单因子直接透传，权重 = 1.0)</span></div>' +
      '<span class="mono muted" style="font-size:11.5px;">PASS-THROUGH</span>' +
      '</div>';
  } else {
    directBox.innerHTML = ms.factorPool
      .map((f) => {
        const w = ms.directWeights[f.id] != null ? ms.directWeights[f.id] : 1.0;
        return (
          '<div class="pool-item">' +
          '<div class="mono"><strong>' + escapeHtml(f.name) + '</strong> <span class="muted">[' + escapeHtml(f.type) + ']</span></div>' +
          '<div class="row-inline" style="flex-wrap:nowrap;">' +
          '<span class="muted" style="font-size:12px;">权重:</span>' +
          '<input type="number" step="0.1" class="mono" style="width:90px;" value="' + w + '" oninput="updateDirectWeight(' + f.id + ', this.value)" />' +
          '</div>' +
          '</div>'
        );
      })
      .join('');
  }

  const checksHtml = (prefix) =>
    ms.factorPool
      .map(
        (f) =>
          '<label class="row-inline" style="cursor:pointer; border:var(--border-soft); padding:5px 9px; background:var(--bg-canvas);">' +
          '<input type="checkbox" class="' + prefix + '-fcheck" value="' + f.id + '" checked />' +
          '<span class="mono" style="font-size:12px;">' + escapeHtml(f.name) + '</span>' +
          '</label>'
      )
      .join('');
  mlBox.innerHTML = checksHtml('ml');
  dlBox.innerHTML = checksHtml('dl');
}

export async function launchAsyncTrainingJob(kind) {
  const market = getMarket();
  const schema = getSchema(market);
  if (!store.backendOnline) {
    showToast('离线模式下无法启动后台 Python 训练子进程，请使用在线合成', 'warn');
    return;
  }
  const statusEl = document.getElementById(kind + 'AsyncJobStatus');
  const target = kind === 'ml'
    ? (document.getElementById('mlTargetInput').value.trim() || schema.defaultTargetLabel)
    : (document.getElementById('targetLabelInput').value.trim() || schema.defaultTargetLabel);

  const params = kind === 'ml'
    ? {
        model: document.getElementById('mlModelSelect').value,
        start_year: parseInt(document.getElementById('mlStartYear').value, 10) || 2023,
        end_year: parseInt(document.getElementById('mlEndYear').value, 10) || 2026
      }
    : {
        model: document.getElementById('dlArchSelect').value,
        seq_len: parseInt(document.getElementById('dlSeqLen').value, 10) || 20,
        epochs: parseInt(document.getElementById('dlEpochs').value, 10) || 18,
        n_folds: parseInt(document.getElementById('dlFolds').value, 10) || 4,
        n_seeds: parseInt(document.getElementById('dlSeeds').value, 10) || 3,
        lr: parseFloat(document.getElementById('dlLr').value) || 0.001,
        batch_size: parseInt(document.getElementById('dlBatchSize').value, 10) || 256
      };

  try {
    if (statusEl) statusEl.textContent = '正在启动后台 ' + kind.toUpperCase() + ' 训练子进程...';
    const res = await apiFetch(marketApiPath(market, 'runs'), {
      method: 'POST',
      body: JSON.stringify({
        kind,
        target_label: target,
        seed: 42,
        params
      })
    });
    const pidTag = res.pid != null ? (' (PID=' + res.pid + ')') : '';
    if (statusEl) statusEl.textContent = '运行中: ' + res.run_id + pidTag;
    showToast('已启动后台 ' + kind.toUpperCase() + ' 训练任务: ' + res.run_id + pidTag, 'ok');
    pollAsyncRunStatus(market, res.run_id, statusEl, kind, res.pid);
  } catch (err) {
    if (statusEl) statusEl.textContent = '启动失败: ' + err.message;
    showToast('启动训练进程失败: ' + err.message, 'warn');
  }
}

export function buildStage1DataPayload(market) {
  const m = market || getMarket();
  const ms = getMarketState(m);
  const schema = getSchema(m);

  if (m === 'futures') {
    const verEl = document.getElementById('futVersionSelect');
    const pathEl = document.getElementById('futPanelPathInput');
    const acEl = document.getElementById('futAssetClassSelect');
    const clkEl = document.getElementById('futExecClockSelect') || document.getElementById('futStage1ClockSelect');
    const advEl = document.getElementById('futMinAdv20Input');
    const ldEl = document.getElementById('futMinListedInput');
    const expEl = document.getElementById('futMinExpInput');
    const evEl = document.getElementById('futMinExecVolRateInput');
    const lotEl = document.getElementById('futFilterOversizedLotCheck');
    return {
      version: (verEl && verEl.value) || ms.futuresMeta.version || 'v2',
      panel_path: (pathEl && pathEl.value.trim()) || null,
      start_date: document.getElementById('startDateInput').value,
      end_date: document.getElementById('endDateInput').value,
      target_label: document.getElementById('targetLabelInput').value.trim() || schema.defaultTargetLabel,
      asset_class: (acEl && acEl.value) || ms.futuresMeta.assetClass || 'all',
      sectors: ms.futuresMeta.selectedSectors.slice(),
      exec_clock: (clkEl && clkEl.value) || ms.futuresMeta.execClock || 'day_open_30m',
      min_adv20_turnover: advEl && advEl.value !== '' ? parseFloat(advEl.value) : null,
      min_listed_days: ldEl && ldEl.value !== '' ? parseInt(ldEl.value, 10) : null,
      min_days_to_expiry: expEl && expEl.value !== '' ? parseInt(expEl.value, 10) : null,
      min_exec_volume_20d_rate: evEl && evEl.value !== '' ? parseFloat(evEl.value) : null,
      filter_oversized_lot: lotEl ? !!lotEl.checked : true
    };
  }

  const bridgeAlignEl = document.querySelector('input[name="bridgeAlign"]:checked');
  const bridgeAlign = bridgeAlignEl ? bridgeAlignEl.value : 'T_close';
  return {
    rq_path: document.getElementById('rqPathInput').value.trim(),
    barra_path: document.getElementById('barraPathInput').value.trim(),
    start_date: document.getElementById('startDateInput').value,
    end_date: document.getElementById('endDateInput').value,
    target_label: document.getElementById('targetLabelInput').value.trim() || schema.defaultTargetLabel,
    normalize_code: document.getElementById('normalizeCodeCheck').checked,
    bridge_alignment: bridgeAlign,
    min_symbol_match_ratio: parseFloat(document.getElementById('minMatchRatioInput').value) || 0.90
  };
}

export function buildStage3RequestPayload() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const exprInput = document.getElementById('factorExprInput');
  const adhoc = ms.adHocExpr.trim() || (exprInput ? exprInput.value.trim() : '');

  let effMethod = ms.predTab;
  if (market === 'futures' && ms.predTab === 'direct') {
    const dirSel = document.getElementById('futDirectMethodSelect');
    effMethod = (dirSel && dirSel.value) || ms.directFuturesMethod || 'direct';
  }

  const payload = {
    data: buildStage1DataPayload(market),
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
    }
  };
  if (market === 'futures') {
    payload.strategy_style = ms.strategyStyle || 'cs';
  }
  return payload;
}

export function renderPredictionReadyCard(sig, market) {
  const readyArea = document.getElementById('signalReadyArea');
  if (!readyArea) return;
  if (!sig) {
    readyArea.classList.add('hidden');
    return;
  }
  const titleEl = document.getElementById('sigReadyTitle');
  const shapeLblEl = document.getElementById('sigOutShapeLabel');
  const covLblEl = document.getElementById('sigOutCovLabel');
  if (market === 'futures') {
    if (titleEl) titleEl.textContent = '✓ 期货预测信号已就绪 (14 因子风险剥离与 CS/TS 诊断完成)';
    if (shapeLblEl) shapeLblEl.textContent = '期货面板维度 (T × N)';
    if (covLblEl) covLblEl.textContent = '有效截面非空覆盖率';
  } else {
    if (titleEl) titleEl.textContent = '✓ 预测信号已就绪并投影至 barra (SignalBridge Audit Passed)';
    if (shapeLblEl) shapeLblEl.textContent = 'barra 矩阵维度 (T × N)';
    if (covLblEl) covLblEl.textContent = '标的映射率 / 非空覆盖率';
  }

  document.getElementById('sigOutSource').textContent = sig.source || '—';
  document.getElementById('sigOutShape').textContent = sig.shape || '—';
  document.getElementById('sigOutCov').textContent = market === 'futures'
    ? ((Number(sig.coverage) || 0).toFixed(1) + '% 非空')
    : ((Number(sig.symbolMatchRatio) || 100).toFixed(1) + '% 映射 / ' + (Number(sig.coverage) || 0).toFixed(1) + '% 非空');
  document.getElementById('sigOutIc').textContent =
    (Number(sig.rankIC) || 0).toFixed(4) + ' (特质 ' + (Number(sig.idioRankIC) || 0).toFixed(4) + ')';

  const futDiagEl = document.getElementById('futSigDiagStrip');
  if (futDiagEl) {
    if (market === 'futures' && (sig.tsMetrics || (sig.quantiles && sig.quantiles.length))) {
      futDiagEl.classList.remove('hidden');
      const ts = sig.tsMetrics || {};
      const miniSvg = renderMiniQuantileSvg(sig.quantiles || []);
      futDiagEl.innerHTML =
        '<div class="grid-2" style="align-items:center;">' +
        '<div class="mono" style="font-size:12px;">' +
        '<div><span class="muted">流派模式:</span> <strong>' + escapeHtml((sig.strategyStyle || 'cs').toUpperCase()) + '</strong> · <span class="muted">目标标签:</span> <strong>' + escapeHtml(sig.targetLabel || 'y_5') + '</strong></div>' +
        '<div style="margin-top:4px;"><span class="muted">TS 方向胜率:</span> <strong>' + (ts.direction_win_rate != null ? ts.direction_win_rate + '%' : '—') + '</strong> · <span class="muted">Lag-1 自相关:</span> <strong>' + (ts.signal_autocorr != null ? ts.signal_autocorr : '—') + '</strong> · <span class="muted">平均持有:</span> <strong>' + (ts.avg_holding_days != null ? ts.avg_holding_days + 'd' : '—') + '</strong></div>' +
        '</div>' +
        '<div>' + miniSvg + '</div>' +
        '</div>';
    } else {
      futDiagEl.classList.add('hidden');
      futDiagEl.innerHTML = '';
    }
  }

  readyArea.classList.remove('hidden');
}

export async function generatePredictionSignal() {
  const market = getMarket();
  const ms = getMarketState(market);
  const btn = document.getElementById('genSignalBtn');
  const payload = buildStage3RequestPayload();

  if (store.backendOnline) {
    if (btn) {
      btn.disabled = true;
      btn.textContent = market === 'futures' ? '正在计算期货预测信号与风险诊断...' : '正在求值并执行 SignalBridge 桥接...';
    }
    try {
      const res = await apiFetch(closedLoopApiPath(market, 'predictions'), {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      ms.predictionSignal = {
        signal_id: res.signal_id,
        source: res.source,
        method: res.method,
        strategyStyle: res.strategy_style || ms.strategyStyle,
        targetLabel: res.target_label || payload.data.target_label,
        shape: res.shape,
        coverage: res.coverage,
        symbolMatchRatio: res.symbol_match_ratio != null ? res.symbol_match_ratio : 100.0,
        rankIC: res.rank_ic,
        icir: res.icir,
        idioRankIC: res.idio_rank_ic,
        idioIcir: res.idio_icir,
        quantiles: res.quantiles || [],
        tsMetrics: res.ts_metrics || null,
        bridgeAudit: res.bridge_audit || null
      };
      if (market === getMarket()) {
        renderPredictionReadyCard(ms.predictionSignal, market);
        store.hooks.updateStepCompletionDots();
      }
      showToast('预测信号生成完成 (RankIC=' + Number(res.rank_ic || 0).toFixed(4) + ')', 'ok');
    } catch (err) {
      if (payload.method === 'dl') {
        const dlStatus = document.getElementById('dlAsyncJobStatus');
        if (dlStatus) {
          dlStatus.innerHTML = '<span style="color:var(--accent-red);font-weight:700;">' + escapeHtml(err.message) + '</span>';
        }
      }
      showToast('信号生成失败: ' + err.message, 'warn');
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = market === 'futures' ? '生成期货预测信号并诊断' : '生成预测信号并桥接审计';
      }
    }
    return;
  }

  if (ms.predTab === 'direct' && ms.factorPool.length === 0 && !payload.ad_hoc_expr) {
    showToast('因子池为空且未填写临时表达式，请先输入因子', 'warn');
    return;
  }
  ms.predictionSignal = {
    signal_id: market === 'futures' ? 'fut_sig_offline' : 'sig_offline',
    source: ms.predTab === 'ext'
      ? ('外部 Parquet: ' + payload.ext.parquet_path.split('/').pop())
      : ('合成信号 (' + payload.method + ')'),
    method: payload.method,
    strategyStyle: ms.strategyStyle,
    targetLabel: payload.data.target_label,
    shape: market === 'futures' ? '726 × 97' : '680 × 5478',
    coverage: 96.4,
    symbolMatchRatio: 98.2,
    rankIC: 0.054,
    icir: 1.92,
    idioRankIC: 0.049,
    quantiles: [-0.08, -0.02, 0.01, 0.05, 0.11],
    tsMetrics: market === 'futures' ? { direction_win_rate: 53.2, signal_autocorr: 0.62, avg_holding_days: 7.4 } : null
  };
  renderPredictionReadyCard(ms.predictionSignal, market);
  store.hooks.updateStepCompletionDots();
  showToast('预测信号矩阵已生成 (离线预览)', 'ok');
}
