/**
 * 3-Tab 导出弹窗 (YAML / CLI / StrategyBase) 与分市场清空重置 (closed_loop/export_modal.js)
 */

import { apiFetch, closedLoopApiPath } from './api.js';
import { getSchema } from './market_schema.js';
import { renderPostprocessList, renderFactorPool } from './stage2_factors.js';
import { renderPredictionReadyCard } from './stage3_predictions.js';
import {
  onOptModeChange,
  renderSectorBounds,
  renderStyleBounds,
  switchPosTab,
  validateCustomStrategyConfigJson
} from './stage4_positions.js';
import {
  captureConfigSnapshot,
  onFeeModeChange,
  onFutFeeModeChange,
  updateCashHint
} from './stage5_orders.js';
import { renderReturnsView } from './stage6_returns.js';
import {
  getMarket,
  getMarketState,
  resetMarketState,
  restoreFormDraftForMarket,
  showToast,
  store
} from './state.js';

export function switchExportTab(tab) {
  const ms = getMarketState();
  ms.exportTab = tab;
  ['yaml', 'cli', 'strategy'].forEach((t) => {
    const el = document.getElementById('exptab-' + t);
    if (el) el.classList.toggle('active', t === tab);
  });
  renderExportPreContent();
}

export function renderExportPreContent() {
  const ms = getMarketState();
  const pre = document.getElementById('yamlCodePre');
  if (!pre) return;
  if (ms.exportTab === 'cli') {
    pre.textContent = ms.exportArtifacts.cli_command || '# 正在生成 CLI 命令...';
  } else if (ms.exportTab === 'strategy') {
    pre.textContent = ms.exportArtifacts.strategy_py || '# 正在生成策略源码...';
  } else {
    pre.textContent = ms.exportArtifacts.combined_yaml || '# 正在生成 YAML 配置...';
  }
}

export async function openYamlModal(runId) {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);

  let cfg = null;
  if (runId != null) {
    const found = ms.runs.find((r) => r.id === runId);
    if (found) cfg = found.config;
    document.getElementById('yamlModalTitle').textContent =
      'Run #' + runId + ' 配置快照 · CLI · ' + schema.exportTitlePrefix;
  } else {
    cfg = captureConfigSnapshot();
    document.getElementById('yamlModalTitle').textContent =
      '当前' + schema.label + '工作台配置 · CLI · ' + schema.exportTitlePrefix;
  }

  const tab3El = document.getElementById('exptab-strategy');
  if (tab3El) tab3El.textContent = schema.exportTab3Label;

  const cashHintEl = document.getElementById('exportCashSemanticsHint');
  if (cashHintEl && cfg && cfg.orders) {
    if (market === 'futures') {
      cashHintEl.textContent =
        '期货执行与保证金口径: 时钟 exec_clock = ' + (cfg.orders.exec_clock || 'day_open_30m') +
        ' · 最大保证金率 = ' + ((Number(cfg.orders.max_margin_ratio) || 0.5) * 100).toFixed(0) + '%' +
        ' (安全垫 ×' + (cfg.orders.margin_safety_multiplier || 1.1) + ') · 费率模式 = ' + (cfg.orders.fee_mode || 'realistic');
    } else {
      const effInv = Number(
        cfg.orders.invest_ratio != null
          ? cfg.orders.invest_ratio
          : (cfg.orders.reserve_cash != null ? cfg.orders.reserve_cash : 1.0)
      );
      const cashRes = Math.max(0.0, 1.0 - effInv);
      cashHintEl.textContent =
        '仓位与现金口径说明: 目标仓位 invest_ratio = ' + effInv.toFixed(4) +
        ' (' + (effInv * 100).toFixed(1) + '%) · 实际预留现金 cash_reserve_ratio = ' + cashRes.toFixed(4) +
        ' (' + (cashRes * 100).toFixed(1) + '%)，原生 backtest.yaml 不含歧义 reserve_cash 字段';
    }
  }

  document.getElementById('yamlModal').classList.remove('hidden');

  if (store.backendOnline) {
    try {
      const res = await apiFetch(closedLoopApiPath(market, 'export'), {
        method: 'POST',
        body: JSON.stringify({
          data: cfg.data,
          factors: cfg.factors_meta || {
            pool: cfg.factors || [],
            current_postprocess: cfg.current_postprocess || []
          },
          ad_hoc_expr: cfg.ad_hoc_expr,
          predictions: cfg.predictions,
          ext: cfg.ext,
          positions: cfg.positions,
          orders: cfg.orders
        })
      });
      ms.exportArtifacts = {
        combined_yaml: res.combined_yaml || res.backtest_yaml || '',
        cli_command: res.cli_command || '',
        strategy_py: res.strategy_py || ''
      };
      renderExportPreContent();
      return;
    } catch (_) {
      // Fallback local generation below
    }
  }

  const cliFallback = market === 'futures'
    ? ('.venv/bin/python scripts/run_futures_backtest.py --start ' + cfg.data.start_date + ' --end ' + cfg.data.end_date)
    : ('.venv/bin/python scripts/run_stocks_backtest.py --start-date ' + cfg.data.start_date + ' --end-date ' + cfg.data.end_date);
  ms.exportArtifacts = {
    combined_yaml: '# configs/' + market + '/backtest.yaml\n' + JSON.stringify(cfg, null, 2),
    cli_command: cliFallback,
    strategy_py: '# 请连接后端服务生成完整策略源码'
  };
  renderExportPreContent();
}

export function closeYamlModal() {
  const modal = document.getElementById('yamlModal');
  if (modal) modal.classList.add('hidden');
}

export function copyExportText() {
  const text = document.getElementById('yamlCodePre').textContent;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => showToast('已复制到剪贴板', 'ok'));
  } else {
    showToast('已复制内容', 'ok');
  }
}

export function downloadExportFile() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const text = document.getElementById('yamlCodePre').textContent;
  const fname = schema.exportFilenames[ms.exportTab] || schema.exportFilenames.yaml;
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fname;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast('已下载 ' + fname, 'ok');
}

export function openResetModal() {
  const modal = document.getElementById('resetModal');
  if (modal) modal.classList.remove('hidden');
}

export function closeResetModal() {
  const modal = document.getElementById('resetModal');
  if (modal) modal.classList.add('hidden');
}

export function confirmResetAll() {
  const market = getMarket();
  const ms = resetMarketState(market);
  restoreFormDraftForMarket(market);

  if (market === 'stocks') {
    const cm = document.getElementById('cashModeSelect');
    const rc = document.getElementById('reserveCashInput');
    if (cm) cm.value = 'invest_ratio';
    if (rc) rc.value = '0.98';
    updateCashHint();
    const asymRadio = document.querySelector('input[name="feeModeRadio"][value="asymmetric"]');
    if (asymRadio) asymRadio.checked = true;
    onFeeModeChange();
  } else {
    const futRealRadio = document.querySelector('input[name="futFeeModeRadio"][value="realistic"]');
    if (futRealRadio) futRealRadio.checked = true;
    onFutFeeModeChange();
  }

  onOptModeChange();
  switchPosTab(ms.posTab);
  validateCustomStrategyConfigJson(false);

  [
    'signalReadyArea',
    'execSummaryBox',
    'btProgressBox',
    'oneDaySolveResultBox',
    'futRuleSolveResultBox',
    'customSolveResultBox',
    'stage6RunningBanner'
  ].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.add('hidden');
  });

  renderPostprocessList();
  renderFactorPool();
  renderStyleBounds();
  if (market === 'futures') renderSectorBounds();
  renderPredictionReadyCard(null, market);
  renderReturnsView();
  store.hooks.updateTuningBanner();
  store.hooks.updateStepCompletionDots();
  closeResetModal();
  store.hooks.goToStage(1);
  showToast(getSchema(market).label + '工作台已重置为初始零预设空白状态', 'ok');
}
