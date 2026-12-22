/**
 * 应用入口：初始化、顶部 [A股 | 期货] 市场切换与六阶闭环总调度 (closed_loop/app.js)
 */

import { apiFetch, closedLoopApiPath, resolveApiBase } from './api.js';
import { getSchema } from './market_schema.js';
import {
  applyStage1Status,
  onFutAssetClassChange,
  onFutStage1ClockChange,
  onFutVersionChange,
  onSelectDiscoveredParquet,
  populateDiscoveredParquetSelects,
  populateDiscoveredStrategiesSelect,
  renderFuturesSectors,
  renderTargetLabelQuickTags,
  saveDataAndNext,
  setTargetLabel,
  syncDataPanels,
  syncExtQuickSelectWithPath,
  toggleFutSector
} from './stage1_data.js';
import {
  addFactorToPool,
  addPostprocessRow,
  importFactorsFromRegistry,
  importSingleRegFactor,
  loadFullCatalogFromBackend,
  movePostprocessRow,
  onProbeStyleChange,
  removeFactorFromPool,
  removePostprocessRow,
  renderDictionary,
  renderFactorPool,
  renderPostprocessList,
  runGpMining,
  runProbeCheck,
  saveCurrentFactorToRegistry,
  switchDictTab,
  switchFactorTab,
  updatePostprocessOp,
  updatePostprocessParam
} from './stage2_factors.js';
import {
  generatePredictionSignal,
  launchAsyncTrainingJob,
  onFuturesDirectMethodChange,
  onFuturesStrategyStyleChange,
  renderPredictionReadyCard,
  switchPredTab,
  syncStage3FactorsUI,
  updateAdHocExpr,
  updateDirectWeight
} from './stage3_predictions.js';
import {
  addSectorBoundRow,
  addStyleBoundRow,
  applyFutTurnoverRecommended,
  applyLpRecommendedCap,
  loadWorkspaceStrategyFile,
  onOptModeChange,
  onUploadStrategyFile,
  removeSectorBoundRow,
  removeStyleBoundRow,
  renderSectorBounds,
  renderStyleBounds,
  runOneDaySolveDiagnostic,
  switchPosTab,
  toggleBenchProxyFields,
  toggleExtModule,
  updateLpCapGuidance,
  updateSectorBoundSector,
  updateSectorBoundVal,
  updateStyleBoundFactor,
  updateStyleBoundVal,
  updateTurnoverGuidance,
  validateCustomStrategyConfigJson
} from './stage4_positions.js';
import {
  captureConfigSnapshot,
  executeFullBacktest,
  onCashModeChange,
  onFeeModeChange,
  onFutFeeModeChange,
  renderStage5ExecSummary,
  selectFeeMode,
  selectFutFeeMode,
  updateCashHint
} from './stage5_orders.js';
import {
  pinBaseline,
  renderReturnsView,
  selectRunView
} from './stage6_returns.js';
import {
  closeResetModal,
  closeYamlModal,
  confirmResetAll,
  copyExportText,
  downloadExportFile,
  openResetModal,
  openYamlModal,
  switchExportTab
} from './export_modal.js';
import {
  formatPct,
  getMarket,
  getMarketState,
  restoreFormDraftForMarket,
  saveFormDraftForMarket,
  showToast,
  store
} from './state.js';

export function goToStage(num) {
  const ms = getMarketState();
  ms.currentStage = num;
  for (let i = 1; i <= 6; i++) {
    const sp = document.getElementById('stage-' + i);
    const nb = document.getElementById('nav-step-' + i);
    if (sp) sp.classList.toggle('active', i === num);
    if (nb) nb.classList.toggle('active', i === num);
  }
  if (num === 3) {
    syncStage3FactorsUI();
  }
  if (num === 4) {
    updateLpCapGuidance();
  }
  if (num === 5) {
    updateLpCapGuidance();
  }
  if (num === 6) {
    renderReturnsView();
  }
  if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}

export function updateStepCompletionDots() {
  const ms = getMarketState();
  const s1 = document.getElementById('nav-step-1');
  const s2 = document.getElementById('nav-step-2');
  const s3 = document.getElementById('nav-step-3');
  const s4 = document.getElementById('nav-step-4');
  const s5 = document.getElementById('nav-step-5');
  const s6 = document.getElementById('nav-step-6');
  if (s1) s1.classList.add('done');
  if (s2) s2.classList.toggle('done', ms.factorPool.length > 0);
  if (s3) s3.classList.toggle('done', ms.predictionSignal !== null);
  if (s4) s4.classList.toggle('done', ms.runs.length > 0 || ms.predictionSignal !== null);
  if (s5) s5.classList.toggle('done', ms.runs.length > 0);
  if (s6) s6.classList.toggle('done', ms.runs.length > 0);

  const adjGroup = document.getElementById('adjLabelGroup');
  const pMain = document.getElementById('adjPathMain');
  const pBranch = document.getElementById('adjPathBranch');
  const pillTxt = document.getElementById('adjPillText');

  if (adjGroup && pMain && pBranch && pillTxt) {
    if (ms.runs.length > 0) {
      adjGroup.classList.remove('adj-disabled');
      adjGroup.classList.add('adj-clickable');
      pMain.setAttribute('stroke', '#C83E2B');
      pBranch.setAttribute('stroke', '#C83E2B');
      pMain.setAttribute('marker-end', 'url(#adjArrowDownRed)');
      pBranch.setAttribute('marker-end', 'url(#adjArrowDownRed)');
      pillTxt.textContent = 'Adjustment 调优反馈 (点击以 Run #' + ms.currentRunId + ' 为基线调参)';
    } else {
      adjGroup.classList.add('adj-disabled');
      adjGroup.classList.remove('adj-clickable');
      pMain.setAttribute('stroke', '#1C2B45');
      pBranch.setAttribute('stroke', '#1C2B45');
      pMain.setAttribute('marker-end', 'url(#adjArrowDown)');
      pBranch.setAttribute('marker-end', 'url(#adjArrowDown)');
      pillTxt.textContent = 'Adjustment (参数 / 风控 / 模型反馈调优)';
    }
  }

  const iterEl = document.getElementById('iterCounterBadge');
  if (iterEl) iterEl.textContent = '迭代次数: ' + ms.runs.length;
}

export function triggerAdjustmentFromTopBar() {
  const ms = getMarketState();
  if (ms.runs.length === 0) return;
  enterAdjustment(4);
}

export function enterAdjustment(targetStage) {
  const ms = getMarketState();
  if (ms.currentRunId != null) {
    ms.baselineRunId = ms.currentRunId;
    updateTuningBanner();
  }
  goToStage(targetStage);
  showToast('已锁定 Run #' + ms.baselineRunId + ' 为基线，修改参数后重新回测即可对比增量', 'ok');
}

export function clearBaseline() {
  const ms = getMarketState();
  ms.baselineRunId = null;
  updateTuningBanner();
  if (ms.currentStage === 6) renderReturnsView();
  showToast('已解除基线锁定');
}

export function updateTuningBanner() {
  const ms = getMarketState();
  const banner = document.getElementById('tuningBanner');
  if (!banner) return;
  if (ms.baselineRunId != null) {
    const base = ms.runs.find((r) => r.id === ms.baselineRunId);
    if (base) {
      document.getElementById('tuningBannerText').textContent =
        '已锁定 Run #' + base.id + ' 为对比基线（年化 ' + formatPct(base.annReturn, true) + ' / Sharpe ' + Number(base.sharpe || 0).toFixed(2) + '），修改参数后前往 5. Orders 重新回测即可查看增量变化。';
      banner.classList.remove('hidden');
      return;
    }
  }
  banner.classList.add('hidden');
}

export function applyMarketUI(market) {
  const m = market === 'futures' ? 'futures' : 'stocks';
  const ms = getMarketState(m);
  const schema = getSchema(m);

  // Header switcher & titles
  document.title = schema.pageTitle;
  const brandSub = document.getElementById('brandMarketTitle');
  if (brandSub) brandSub.textContent = schema.brandSubtitle;
  ['stocks', 'futures'].forEach((mk) => {
    const btn = document.getElementById('mktBtn-' + mk);
    if (btn) btn.classList.toggle('active', mk === m);
  });

  // Toggle market-only DOM sections
  document.querySelectorAll('[data-market-only]').forEach((el) => {
    const target = el.getAttribute('data-market-only');
    el.classList.toggle('hidden', target !== m);
  });

  // Stage headings & placeholders
  const s1h = document.getElementById('stage1Title');
  const s2DictH = document.getElementById('stage2DictTitle');
  const s3h = document.getElementById('stage3Title');
  const s3d = document.getElementById('stage3Desc');
  const s4h = document.getElementById('stage4Title');
  const s5h = document.getElementById('stage5Title');
  const s6h = document.getElementById('stage6Title');
  if (s1h) s1h.textContent = schema.stage1Title;
  if (s2DictH) s2DictH.textContent = schema.stage2DictTitle;
  if (s3h) s3h.textContent = schema.stage3Title;
  if (s3d) s3d.textContent = schema.stage3Desc;
  if (s4h) s4h.textContent = schema.stage4Title;
  if (s5h) s5h.textContent = schema.stage5Title;
  if (s6h) s6h.textContent = schema.stage6Title;

  const exprInput = document.getElementById('factorExprInput');
  if (exprInput) exprInput.placeholder = schema.stage2ExprPlaceholder;
  const genBtn = document.getElementById('genSignalBtn');
  if (genBtn) genBtn.textContent = m === 'futures' ? '生成期货预测信号并诊断' : '生成预测信号并桥接审计';

  // Position tab labels
  ['qp', 'rule', 'custom'].forEach((t) => {
    const tb = document.getElementById('postab-' + t);
    if (tb && schema.posTabLabels[t]) tb.textContent = schema.posTabLabels[t];
  });

  // Restore shared DOM inputs & render market-specific views
  restoreFormDraftForMarket(m);
  renderTargetLabelQuickTags(m);

  if (m === 'futures') {
    const acSel = document.getElementById('futAssetClassSelect');
    if (acSel) acSel.value = ms.futuresMeta.assetClass || 'all';
    const verSel = document.getElementById('futVersionSelect');
    if (verSel) verSel.value = ms.futuresMeta.version || 'v2';
    const clk1 = document.getElementById('futStage1ClockSelect');
    if (clk1) clk1.value = ms.futuresMeta.execClock || 'day_open_30m';
    const clk5 = document.getElementById('futExecClockSelect');
    if (clk5) clk5.value = ms.futuresMeta.execClock || 'day_open_30m';
    renderFuturesSectors();
    renderSectorBounds();
    const s2Style = document.getElementById('probeStyleSelect');
    const s3Style = document.getElementById('futStrategyStyleSelect');
    const s4Style = document.getElementById('futPosStyleSelect');
    if (s2Style) s2Style.value = ms.strategyStyle || 'cs';
    if (s3Style) s3Style.value = ms.strategyStyle || 'cs';
    if (s4Style) s4Style.value = ms.strategyStyle || 'cs';
    const evInp = document.getElementById('futMinExecVolRateInput');
    if (evInp) evInp.value = ms.futuresMeta.minExecVolRate || '0.80';
    const lotChk = document.getElementById('futFilterOversizedLotCheck');
    if (lotChk) lotChk.checked = ms.futuresMeta.filterOversizedLot !== false;
    const dirMethodSel = document.getElementById('futDirectMethodSelect');
    if (dirMethodSel) dirMethodSel.value = ms.directFuturesMethod || 'direct';
    onFutFeeModeChange();
  } else {
    onFeeModeChange();
    updateCashHint();
  }

  populateDiscoveredParquetSelects(ms.availableParquets);
  populateDiscoveredStrategiesSelect(ms.availableStrategies);

  switchFactorTab(ms.factorTab);
  switchDictTab(ms.dictTab);
  switchPredTab(ms.predTab);
  switchPosTab(ms.posTab);
  renderPostprocessList();
  renderFactorPool();
  renderDictionary();
  syncStage3FactorsUI();
  renderPredictionReadyCard(ms.predictionSignal, m);
  renderStyleBounds();
  validateCustomStrategyConfigJson(false);
  updateLpCapGuidance();
  updateTurnoverGuidance();

  const lastRun = ms.runs.find((r) => r.id === ms.currentRunId) || ms.runs[ms.runs.length - 1] || null;
  renderStage5ExecSummary(lastRun, m);
  if (!store.isRunningBacktest || store.runningMarket !== m) {
    const pBox = document.getElementById('btProgressBox');
    const s6Banner = document.getElementById('stage6RunningBanner');
    if (pBox) pBox.classList.add('hidden');
    if (s6Banner) s6Banner.classList.add('hidden');
  }
  ['oneDaySolveResultBox', 'futRuleSolveResultBox', 'customSolveResultBox'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.add('hidden');
  });
  renderReturnsView();
  updateTuningBanner();
  updateStepCompletionDots();
  goToStage(ms.currentStage);
}

export async function switchMarket(targetMarket) {
  const next = targetMarket === 'futures' ? 'futures' : 'stocks';
  const prev = getMarket();
  if (next === prev) return;

  saveFormDraftForMarket(prev);
  store.activeMarket = next;
  applyMarketUI(next);

  const ms = getMarketState(next);
  if (store.backendOnline && !ms.initializedFromBackend) {
    try {
      const st = await apiFetch(closedLoopApiPath(next, 'status'));
      ms.initializedFromBackend = true;
      applyStage1Status(st, next);
      await loadFullCatalogFromBackend(next);
    } catch (err) {
      showToast('切换至' + getSchema(next).label + '工作台，但拉取后端状态失败: ' + err.message, 'warn');
    }
  }
  showToast('已切换至「' + getSchema(next).label + '」六阶闭环工作台', 'ok');
}

async function initWorkbenchConnection() {
  const dot = document.getElementById('backendStatusDot');
  const txt = document.getElementById('backendStatusText');
  resolveApiBase();

  const market = getMarket();
  const ms = getMarketState(market);
  try {
    const st = await apiFetch(closedLoopApiPath(market, 'status'));
    store.backendOnline = true;
    ms.initializedFromBackend = true;
    if (dot) dot.className = 'status-dot online';
    if (txt) txt.textContent = '后端引擎: 在线 (FastAPI + Rust)';
    applyStage1Status(st, market);
    await loadFullCatalogFromBackend(market);
  } catch (_) {
    store.backendOnline = false;
    if (dot) dot.className = 'status-dot offline';
    if (txt) txt.textContent = '本地离线模式 (可启动 scripts/run_web.py 连接 Rust 内核)';
    const rsEl = document.getElementById('stRiskStore');
    const solEl = document.getElementById('stSolvers');
    const pqEl = document.getElementById('stParquetCount');
    if (rsEl) rsEl.textContent = '离线预设 (42×42)';
    if (solEl) solEl.textContent = '离线仿真';
    if (pqEl) pqEl.textContent = '1 个默认路径';
  }
}

// Register cross-module hooks
store.hooks = {
  goToStage,
  updateStepCompletionDots,
  updateTuningBanner,
  renderReturnsView,
  renderStage5ExecSummary,
  applyStage1Status,
  syncStage3FactorsUI,
  renderFactorPool,
  renderDictionary,
  updateLpCapGuidance,
  captureConfigSnapshot,
  loadCatalog: loadFullCatalogFromBackend
};

// Expose handlers on window for inline HTML attributes
Object.assign(window, {
  switchMarket,
  goToStage,
  triggerAdjustmentFromTopBar,
  enterAdjustment,
  clearBaseline,
  setTargetLabel,
  syncDataPanels,
  saveDataAndNext,
  toggleFutSector,
  onFutAssetClassChange,
  onFutVersionChange,
  onFutStage1ClockChange,
  switchFactorTab,
  switchDictTab,
  renderDictionary,
  addPostprocessRow,
  updatePostprocessOp,
  updatePostprocessParam,
  movePostprocessRow,
  removePostprocessRow,
  runProbeCheck,
  onProbeStyleChange,
  addFactorToPool,
  saveCurrentFactorToRegistry,
  importFactorsFromRegistry,
  importSingleRegFactor,
  runGpMining,
  removeFactorFromPool,
  switchPredTab,
  updateDirectWeight,
  updateAdHocExpr,
  onFuturesDirectMethodChange,
  onFuturesStrategyStyleChange,
  launchAsyncTrainingJob,
  syncExtQuickSelectWithPath,
  onSelectDiscoveredParquet,
  generatePredictionSignal,
  switchPosTab,
  updateLpCapGuidance,
  applyLpRecommendedCap,
  updateTurnoverGuidance,
  applyFutTurnoverRecommended,
  onOptModeChange,
  loadWorkspaceStrategyFile,
  onUploadStrategyFile,
  validateCustomStrategyConfigJson,
  toggleBenchProxyFields,
  toggleExtModule,
  addStyleBoundRow,
  updateStyleBoundFactor,
  updateStyleBoundVal,
  removeStyleBoundRow,
  addSectorBoundRow,
  updateSectorBoundSector,
  updateSectorBoundVal,
  removeSectorBoundRow,
  runOneDaySolveDiagnostic,
  onCashModeChange,
  updateCashHint,
  selectFeeMode,
  onFeeModeChange,
  selectFutFeeMode,
  onFutFeeModeChange,
  executeFullBacktest,
  selectRunView,
  pinBaseline,
  openYamlModal,
  closeYamlModal,
  switchExportTab,
  copyExportText,
  downloadExportFile,
  openResetModal,
  closeResetModal,
  confirmResetAll
});

function bootApp() {
  let initialMarket = 'stocks';
  if (typeof window !== 'undefined' && window.location && window.location.search) {
    const params = new URLSearchParams(window.location.search);
    if (params.get('market') === 'futures') initialMarket = 'futures';
  }
  store.activeMarket = initialMarket;
  applyMarketUI(initialMarket);
  initWorkbenchConnection();
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootApp);
  } else {
    bootApp();
  }
}
