/**
 * 分市场严格隔离状态容器与通用工具函数 (closed_loop/state.js)
 */

import { getSchema, FUTURES_SECTORS } from './market_schema.js';

function createMarketState(market) {
  const schema = getSchema(market);
  return {
    market,
    initializedFromBackend: false,
    currentStage: 1,
    factorTab: 'expr',
    dictTab: 'vars',
    predTab: 'direct',
    posTab: schema.defaultPosTab,
    exportTab: 'yaml',

    dictVars: schema.fallbackVars.slice(),
    dictOps: schema.fallbackOps.slice(),

    // Stage 1 futures extras
    futuresMeta: {
      version: 'v2',
      panelPath: '',
      assetClass: 'all',
      selectedSectors: FUTURES_SECTORS.slice(),
      execClock: 'day_open_30m',
      minAdv20: '50000000',
      minListedDays: '60',
      minDaysToExpiry: '5',
      minExecVolRate: '0.80',
      filterOversizedLot: true
    },

    // Stage 2 dynamic collections (strictly empty at start)
    postprocess: [],
    factorPool: [],
    customStrategySourcePath: '',
    nextFactorId: 1,
    probeHtml: '',

    // Stage 3 state
    directWeights: {},
    directFuturesMethod: 'direct',
    strategyStyle: 'cs',
    adHocExpr: '',
    predictionSignal: null,

    // Stage 4 dynamic constraints (strictly empty at start)
    styleBounds: [],
    sectorBounds: [],

    // Stage 6 runs & Adjustment baseline
    runs: [],
    currentRunId: null,
    baselineRunId: null,

    exportArtifacts: {
      combined_yaml: '',
      cli_command: '',
      strategy_py: ''
    },

    // Saved shared DOM values across market switches
    formDraft: null,
    availableParquets: [],
    availableStrategies: []
  };
}

export const store = {
  activeMarket: 'stocks',
  backendOnline: false,
  apiBase: '',
  isRunningBacktest: false,
  runningMarket: null,
  markets: {
    stocks: createMarketState('stocks'),
    futures: createMarketState('futures')
  },
  // Cross-module callbacks registered by app.js to eliminate circular dependencies
  hooks: {
    goToStage: () => {},
    updateStepCompletionDots: () => {},
    updateTuningBanner: () => {},
    renderReturnsView: () => {},
    renderStage5ExecSummary: () => {},
    applyStage1Status: () => {},
    syncStage3FactorsUI: () => {},
    renderFactorPool: () => {},
    renderDictionary: () => {},
    updateLpCapGuidance: () => {}
  }
};

export function getMarket() {
  return store.activeMarket;
}

export function getMarketState(market) {
  const m = market || store.activeMarket;
  return store.markets[m === 'futures' ? 'futures' : 'stocks'];
}

export function resetMarketState(market) {
  const m = market === 'futures' ? 'futures' : 'stocks';
  store.markets[m] = createMarketState(m);
  return store.markets[m];
}

export function escapeHtml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function formatPct(val, withSign) {
  const num = Number(val) || 0;
  const sign = withSign && num > 0 ? '+' : '';
  return sign + (num * 100).toFixed(2) + '%';
}

export function showToast(msg, type) {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = 'toast-item' + (type ? ' ' + type : '');
  const span = document.createElement('span');
  span.textContent = msg;
  const closeBtn = document.createElement('button');
  closeBtn.className = 'toast-close';
  closeBtn.type = 'button';
  closeBtn.setAttribute('aria-label', '关闭提示');
  closeBtn.textContent = '×';
  closeBtn.onclick = () => el.remove();
  el.appendChild(span);
  el.appendChild(closeBtn);
  stack.appendChild(el);
  setTimeout(() => {
    if (!el.parentNode) return;
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.25s ease';
    setTimeout(() => el.remove(), 260);
  }, 3200);
}

const SHARED_VALUE_IDS = [
  'startDateInput',
  'endDateInput',
  'targetLabelInput',
  'factorNameInput',
  'factorExprInput',
  'pyFactorNameInput',
  'factorPyInput',
  'gpPop',
  'gpGen',
  'gpIslands',
  'gpSeed',
  'gpConfigPath',
  'dictSearchInput',
  'mlTargetInput',
  'mlModelSelect',
  'mlPurgeInput',
  'mlStartYear',
  'mlEndYear',
  'mlExistingParquet',
  'mlHyperparams',
  'dlArchSelect',
  'dlSeqLen',
  'dlEpochs',
  'dlFolds',
  'dlSeeds',
  'dlLr',
  'dlBatchSize',
  'dlExistingParquet',
  'extQuickSelect',
  'extParquetPath',
  'extAlignOverride',
  'solverPriority',
  'solverThreads',
  'slackPenalty',
  'optModeSelect',
  'riskAversionInput',
  'turnoverPenaltyInput',
  'maxSingleW',
  'maxActiveW',
  'maxDailyTo',
  'hysteresisBandInput',
  'industryDevInput',
  'shaperPower',
  'shaperIndW',
  'shaperVolW',
  'shaperMemory',
  'horizonPersist',
  'horizonDiscount',
  'asymBuyPen',
  'asymSellPen',
  'asymBuyHurdle',
  'stressWindow',
  'stressCumret',
  'stressZ',
  'stressVolMult',
  'stressPowerScale',
  'stressSizeTilt',
  'customStratQuickSelect',
  'customStrategyClass',
  'customStrategyConfig',
  'customStrategyCode'
];

const SHARED_CHECK_IDS = [
  'directZscoreCheck',
  'allowSlackCheck',
  'specificRiskCheck',
  'extShaperCheck',
  'extHorizonCheck',
  'extAsymToCheck',
  'extStressCheck'
];

export function saveFormDraftForMarket(market) {
  const ms = getMarketState(market);
  const values = {};
  const checks = {};
  SHARED_VALUE_IDS.forEach((id) => {
    const el = document.getElementById(id);
    if (el) values[id] = el.value;
  });
  SHARED_CHECK_IDS.forEach((id) => {
    const el = document.getElementById(id);
    if (el) checks[id] = Boolean(el.checked);
  });
  const probeEl = document.getElementById('probeResultArea');
  if (probeEl) ms.probeHtml = probeEl.innerHTML;
  ms.formDraft = { values, checks };
}

export function restoreFormDraftForMarket(market) {
  const ms = getMarketState(market);
  const schema = getSchema(market);

  if (ms.formDraft) {
    const { values, checks } = ms.formDraft;
    Object.entries(values || {}).forEach(([id, val]) => {
      const el = document.getElementById(id);
      if (el && val != null) el.value = val;
    });
    Object.entries(checks || {}).forEach(([id, checked]) => {
      const el = document.getElementById(id);
      if (el) el.checked = Boolean(checked);
    });
  } else {
    // First visit to this market: apply market defaults cleanly
    const setVal = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.value = v;
    };
    const setChk = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.checked = Boolean(v);
    };
    setVal('startDateInput', schema.defaultDates.start);
    setVal('endDateInput', schema.defaultDates.end);
    setVal('targetLabelInput', schema.defaultTargetLabel);
    setVal('mlTargetInput', schema.defaultTargetLabel);
    setVal('mlStartYear', market === 'futures' ? '2022' : '2023');
    setVal('mlEndYear', market === 'futures' ? '2024' : '2026');
    setVal('factorNameInput', '');
    setVal('factorExprInput', '');
    setVal('pyFactorNameInput', '');
    setVal('factorPyInput', schema.stage2PyPlaceholder);
    setVal('gpConfigPath', schema.defaultGpConfigPath);
    setVal('dictSearchInput', '');
    setVal('extParquetPath', schema.defaultExtPath);
    setVal('optModeSelect', 'qp');
    setVal('riskAversionInput', schema.defaultRiskAversion);
    setVal('turnoverPenaltyInput', schema.defaultTurnoverPenalty);
    setVal('maxSingleW', schema.defaultMaxSingleW);
    setVal('maxActiveW', '');
    setVal('maxDailyTo', '');
    setVal('hysteresisBandInput', '');
    setVal('industryDevInput', '');
    setVal('customStrategyClass', '');
    setVal('customStrategyConfig', schema.defaultCustomConfigJson);
    setVal('customStrategyCode', schema.defaultCustomCode);

    setChk('directZscoreCheck', market === 'futures');
    setChk('allowSlackCheck', true);
    setChk('specificRiskCheck', true);
    ['extShaperCheck', 'extHorizonCheck', 'extAsymToCheck', 'extStressCheck'].forEach((id) => {
      setChk(id, false);
    });
    ['extShaperBody', 'extHorizonBody', 'extAsymToBody', 'extStressBody'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.classList.add('hidden');
    });
  }

  // Sync optMode disabled state without clobbering value
  const optModeEl = document.getElementById('optModeSelect');
  const raEl = document.getElementById('riskAversionInput');
  const srEl = document.getElementById('specificRiskCheck');
  if (optModeEl && raEl && srEl) {
    const isLp = optModeEl.value === 'lp';
    raEl.disabled = isLp;
    srEl.disabled = isLp;
  }

  // Restore probe box
  const probeEl = document.getElementById('probeResultArea');
  if (probeEl) {
    probeEl.innerHTML = ms.probeHtml ||
      '<span class="muted">尚未执行 Probe。完成因子编写后点击「检查因子 (Probe)」，将调用后端返回依赖字段、4 级预热窗口、覆盖率与截面分布直方图。</span>';
  }
}
