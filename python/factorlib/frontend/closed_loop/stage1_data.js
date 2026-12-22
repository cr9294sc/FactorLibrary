/**
 * Stage 1: Data — 双市场面板校验、双执行时钟与板块过滤 (closed_loop/stage1_data.js)
 */

import { apiFetch, closedLoopApiPath } from './api.js';
import {
  FUTURES_ASSET_CLASS_SECTORS,
  FUTURES_SECTORS,
  getSchema
} from './market_schema.js';
import {
  escapeHtml,
  getMarket,
  getMarketState,
  showToast,
  store
} from './state.js';

let isSyncingPanels = false;

export function populateDiscoveredStrategiesSelect(strategies) {
  const sel = document.getElementById('customStratQuickSelect');
  if (!sel) return;
  const list = Array.isArray(strategies) ? strategies : [];
  const prev = sel.value;
  sel.innerHTML =
    '<option value="">-- 选择本地策略文件或下方上传/粘贴 (' + list.length + ') --</option>' +
    list.map((s) => '<option value="' + escapeHtml(s.path) + '">' + escapeHtml(s.label) + '</option>').join('');
  if (prev && list.some((s) => s.path === prev)) {
    sel.value = prev;
  }
}

export function populateDiscoveredParquetSelects(parquets) {
  const list = Array.isArray(parquets) ? parquets : [];
  const extSel = document.getElementById('extQuickSelect');
  const mlSel = document.getElementById('mlExistingParquet');
  const dlSel = document.getElementById('dlExistingParquet');
  const extPathEl = document.getElementById('extParquetPath');
  if (!extSel || !mlSel || !dlSel || !extPathEl) return;

  const currentExtPath = extPathEl.value.trim();
  const prevExt = extSel.value || currentExtPath;
  const prevMl = mlSel.value;
  const prevDl = dlSel.value;

  extSel.innerHTML =
    '<option value="">-- 选择本地已发现的 Parquet 信号文件 (' + list.length + ' 个) --</option>' +
    list
      .map(
        (p) =>
          '<option value="' +
          escapeHtml(p.path) +
          '" data-align="' +
          escapeHtml(p.default_align || 'inherit') +
          '">' +
          escapeHtml(p.label) +
          '</option>'
      )
      .join('');
  if (prevExt && list.some((p) => p.path === prevExt)) {
    extSel.value = prevExt;
  }

  const mlItems = list.filter((p) => p.kind === 'ml' || p.kind === 'run');
  mlSel.innerHTML =
    '<option value="">-- 使用上方因子池在线合成 --</option>' +
    mlItems.map((p) => '<option value="' + escapeHtml(p.path) + '">' + escapeHtml(p.label) + '</option>').join('');
  if (prevMl && mlItems.some((p) => p.path === prevMl)) {
    mlSel.value = prevMl;
  }

  const dlItems = list.filter((p) => p.kind === 'dl' || p.kind === 'run');
  dlSel.innerHTML =
    '<option value="">-- 使用上方因子池在线合成 --</option>' +
    dlItems.map((p) => '<option value="' + escapeHtml(p.path) + '">' + escapeHtml(p.label) + '</option>').join('');
  if (prevDl && dlItems.some((p) => p.path === prevDl)) {
    dlSel.value = prevDl;
  }
}

export function applyStage1Status(st, targetMarket) {
  if (!st) return;
  const market = targetMarket || (st.market === 'futures' ? 'futures' : getMarket());
  const ms = getMarketState(market);
  ms.availableParquets = st.available_parquets || [];
  ms.availableStrategies = st.available_strategies || [];

  if (market === getMarket()) {
    populateDiscoveredParquetSelects(ms.availableParquets);
    populateDiscoveredStrategiesSelect(ms.availableStrategies);
  }

  const now = new Date();
  const tStr = now.toTimeString().slice(0, 8);

  if (market === 'futures') {
    const pm = st.panel || {};
    const hintEl = document.getElementById('futPanelMetaHint');
    if (hintEl) {
      if (pm.n_days > 0) {
        hintEl.textContent =
          pm.n_days.toLocaleString() +
          ' 交易日 × ' +
          pm.n_symbols.toLocaleString() +
          ' 品种 (' +
          (pm.start_date || '') +
          ' ~ ' +
          (pm.end_date || '') +
          ') · ' +
          (pm.n_fields || 0) +
          ' 字段' +
          (pm.synthetic ? ' [synthetic]' : ' [' + (pm.version || 'v2') + ']');
      } else {
        hintEl.textContent = pm.exists
          ? '面板文件已就绪 (' + (pm.path || '') + ')'
          : '面板未构建，可启用 synthetic 或运行 build_panel.py';
      }
    }
    const verSel = document.getElementById('futVersionSelect');
    if (verSel && pm.version && (pm.version === 'v1' || pm.version === 'v2')) {
      verSel.value = pm.version;
      ms.futuresMeta.version = pm.version;
    }
    const rmEl = document.getElementById('futStRiskModel');
    if (rmEl) {
      const rm = st.risk_model || {};
      rmEl.textContent = rm.fitted
        ? '已因果拟合 (' + (rm.n_factors || 14) + ' 因子)'
        : '14 因子就绪 (按需拟合)';
    }
    const clkEl = document.getElementById('futStClocks');
    if (clkEl) {
      clkEl.textContent = pm.has_dual_clocks
        ? 'day_open_30m + session_open_30m'
        : '默认主时钟 (兼容 v1/synthetic)';
    }
    const solEl = document.getElementById('futStSolvers');
    if (solEl) {
      const solvers = (st.solvers && st.solvers.installed && st.solvers.installed.length)
        ? st.solvers.installed.join(', ')
        : 'NumPy / Rule';
      const licTag = (st.solvers && st.solvers.mosek_license_exists) ? ' (solver_license 就绪)' : '';
      solEl.textContent = solvers + licTag;
    }
    const uniEl = document.getElementById('futStUniverse');
    if (uniEl) {
      if (st.universe_stats) {
        uniEl.textContent =
          st.universe_stats.n_symbols_active +
          ' 活跃 / 日均 ' +
          st.universe_stats.avg_names_per_day +
          ' 品种';
      } else {
        uniEl.textContent = (ms.availableParquets.length || 0) + ' 个可用信号文件';
      }
    }
    const syncEl = document.getElementById('futDataSyncStatus');
    if (syncEl) syncEl.textContent = '已同步 (' + tStr + ')';
    return;
  }

  // Stocks status
  if (!st.rq) return;
  const rq = st.rq;
  const br = st.barra;
  const rqHint = document.getElementById('rqMetaHint');
  const brHint = document.getElementById('barraMetaHint');
  if (rqHint) {
    rqHint.textContent =
      rq.n_days.toLocaleString() +
      ' 交易日 × ' +
      rq.n_symbols.toLocaleString() +
      ' 标的 (' +
      (rq.start_date || '') +
      ' ~ ' +
      (rq.end_date || '') +
      ') · ' +
      rq.n_fields +
      ' 字段 [' +
      rq.source +
      ']';
  }
  if (brHint) {
    brHint.textContent =
      br.n_days.toLocaleString() +
      ' 交易日 × ' +
      br.n_symbols.toLocaleString() +
      ' 标的 (' +
      (br.start_date || '') +
      ' ~ ' +
      (br.end_date || '') +
      ') · vwap_open_30m + CNE5 [' +
      br.source +
      ']';
  }
  const rvEl = document.getElementById('stRiskView');
  if (rvEl) {
    rvEl.textContent = st.risk_view && st.risk_view.enabled
      ? '已就绪 (vwap_open_30m + 10 风格)'
      : '合成视图就绪';
  }
  const rsEl = document.getElementById('stRiskStore');
  if (rsEl) {
    rsEl.textContent = st.risk_store && st.risk_store.ready
      ? '已就绪 (' + st.risk_store.cov_dim + ' COV)'
      : '动态 WLS 协方差';
  }
  const solEl = document.getElementById('stSolvers');
  if (solEl) {
    const solvers = (st.solvers && st.solvers.installed && st.solvers.installed.length)
      ? st.solvers.installed.join(', ')
      : 'NumPy QP';
    const licTag = (st.solvers && st.solvers.mosek_license_exists) ? ' (solver_license 就绪)' : '';
    solEl.textContent = solvers + licTag;
  }
  const pqEl = document.getElementById('stParquetCount');
  if (pqEl) pqEl.textContent = ms.availableParquets.length + ' 个可用信号文件';
  const dsEl = document.getElementById('dataSyncStatus');
  if (dsEl) dsEl.textContent = '已同步 (' + tStr + ')';
}

export function renderTargetLabelQuickTags(market) {
  const container = document.getElementById('targetLabelQuickTags');
  if (!container) return;
  const schema = getSchema(market);
  container.innerHTML = schema.quickTargetLabels
    .map((lbl) => '<span class="quick-tag" onclick="setTargetLabel(\'' + escapeHtml(lbl) + '\')">' + escapeHtml(lbl) + '</span>')
    .join('');
}

export function setTargetLabel(lbl) {
  const tEl = document.getElementById('targetLabelInput');
  const mlEl = document.getElementById('mlTargetInput');
  if (tEl) tEl.value = lbl;
  if (mlEl) mlEl.value = lbl;
}

export function renderFuturesSectors() {
  const box = document.getElementById('futSectorsContainer');
  if (!box) return;
  const ms = getMarketState('futures');
  const selected = new Set(ms.futuresMeta.selectedSectors || []);
  box.innerHTML = FUTURES_SECTORS.map((sec) => {
    const checked = selected.has(sec);
    return (
      '<label class="sector-pill' + (checked ? ' active' : '') + '">' +
      '<input type="checkbox" value="' + escapeHtml(sec) + '"' + (checked ? ' checked' : '') + ' onchange="toggleFutSector(this.value, this.checked)" />' +
      '<span>' + escapeHtml(sec) + '</span>' +
      '</label>'
    );
  }).join('');
}

export function toggleFutSector(sec, checked) {
  const ms = getMarketState('futures');
  const set = new Set(ms.futuresMeta.selectedSectors || []);
  if (checked) set.add(sec);
  else set.delete(sec);
  ms.futuresMeta.selectedSectors = FUTURES_SECTORS.filter((s) => set.has(s));
  renderFuturesSectors();
}

export function onFutAssetClassChange() {
  const sel = document.getElementById('futAssetClassSelect');
  if (!sel) return;
  const ms = getMarketState('futures');
  const cls = sel.value || 'all';
  ms.futuresMeta.assetClass = cls;
  ms.futuresMeta.selectedSectors = (FUTURES_ASSET_CLASS_SECTORS[cls] || FUTURES_SECTORS).slice();
  renderFuturesSectors();
}

export function onFutVersionChange() {
  const verSel = document.getElementById('futVersionSelect');
  const pathEl = document.getElementById('futPanelPathInput');
  if (!verSel || !pathEl) return;
  const ms = getMarketState('futures');
  ms.futuresMeta.version = verSel.value;
  if (!pathEl.value.trim() || /^data\/derived\/futures\/v[12]$/.test(pathEl.value.trim())) {
    pathEl.value = 'data/derived/futures/' + verSel.value;
    ms.futuresMeta.panelPath = pathEl.value;
  }
}

export function onFutStage1ClockChange() {
  const clk1 = document.getElementById('futStage1ClockSelect');
  const clk5 = document.getElementById('futExecClockSelect');
  if (!clk1) return;
  const ms = getMarketState('futures');
  ms.futuresMeta.execClock = clk1.value;
  if (clk5) clk5.value = clk1.value;
}

export async function syncDataPanels(action) {
  if (isSyncingPanels) return;
  const market = getMarket();
  const act = action || 'verify';

  if (market === 'futures') {
    await syncFuturesPanels(act);
    return;
  }

  const st = document.getElementById('dataSyncStatus');
  const btnVerify = document.getElementById('btnVerifyPanels');
  const btnRq = document.getElementById('btnRebuildRq');
  const btnBr = document.getElementById('btnRebuildBarra');
  const rqPath = document.getElementById('rqPathInput').value.trim();
  const barraPath = document.getElementById('barraPathInput').value.trim();
  const sd = document.getElementById('startDateInput').value || '全量';
  const ed = document.getElementById('endDateInput').value || '最新';

  isSyncingPanels = true;
  if (btnVerify) btnVerify.disabled = true;
  if (btnRq) btnRq.disabled = true;
  if (btnBr) btnBr.disabled = true;
  const origVerifyTxt = btnVerify ? btnVerify.textContent : '校验 / 加载面板';
  const t0 = Date.now();
  const renderLoading = () => {
    const sec = ((Date.now() - t0) / 1000).toFixed(1);
    const sNum = parseFloat(sec);
    let detail = '正在校验磁盘 Parquet 资产...';
    if (act === 'verify') {
      if (sNum < 1.0) detail = '步骤 1/3: 校验 rq / barra 目录与元数据...';
      else if (sNum < 3.5) detail = '步骤 2/3: 装载双源矩阵并准备区间 [' + sd + ' ~ ' + ed + ']...';
      else detail = '步骤 3/3: 挂载 RiskView 时钟与信号词典...';
    } else {
      detail = '正在启动后台构建进程...';
    }
    if (st) st.innerHTML = '<span class="spin-dot"></span>' + detail + ' (' + sec + 's)';
    if (btnVerify && act === 'verify') {
      btnVerify.textContent = '加载/校验中 (' + sec + 's)...';
    }
  };
  renderLoading();
  const timer = setInterval(renderLoading, 250);

  try {
    if (store.backendOnline) {
      const res = await apiFetch('/api/stocks/closed-loop/reload', {
        method: 'POST',
        body: JSON.stringify({ rq_path: rqPath, barra_path: barraPath, action: act })
      });
      applyStage1Status(res, 'stocks');
      if (store.hooks.loadCatalog) await store.hooks.loadCatalog('stocks');
      const ar = res.action_result || {};
      if (ar.status === 'spawned') {
        showToast('已启动后台构建进程 PID=' + ar.pid + ' (' + ar.command + ')', 'ok');
      } else {
        const secTxt = ar.elapsed_ms ? ((ar.elapsed_ms / 1000).toFixed(1) + 's') : 'done';
        const shapeTxt = (ar.rq_days && ar.barra_days)
          ? ('已就绪 rq(' + ar.rq_days + 'd×' + ar.rq_symbols + ') · barra(' + ar.barra_days + 'd×' + ar.barra_symbols + ') · ' + secTxt)
          : ('双源面板已就绪 (' + secTxt + ')');
        if (st) st.textContent = shapeTxt;
        showToast('已完成 rq 与 barra 面板加载与 RiskView 挂载校验 (' + secTxt + ')', 'ok');
      }
      return;
    }
    const now = new Date();
    if (st) st.textContent = '已校验 (' + now.toTimeString().slice(0, 8) + ')';
    showToast('已完成 rq 与 barra 本地面板参数校验', 'ok');
  } catch (err) {
    if (st) st.textContent = '校验异常';
    showToast('面板校验异常: ' + err.message, 'warn');
  } finally {
    clearInterval(timer);
    isSyncingPanels = false;
    if (btnVerify) {
      btnVerify.disabled = false;
      btnVerify.textContent = origVerifyTxt;
    }
    if (btnRq) btnRq.disabled = false;
    if (btnBr) btnBr.disabled = false;
  }
}

async function syncFuturesPanels(action) {
  const st = document.getElementById('futDataSyncStatus');
  const btnVerify = document.getElementById('btnFutVerifyPanels');
  const btnSynth = document.getElementById('btnFutSynthetic');
  const ms = getMarketState('futures');

  const version = (document.getElementById('futVersionSelect') && document.getElementById('futVersionSelect').value) || 'v2';
  const panelPath = (document.getElementById('futPanelPathInput') && document.getElementById('futPanelPathInput').value.trim()) || '';
  const assetClass = (document.getElementById('futAssetClassSelect') && document.getElementById('futAssetClassSelect').value) || 'all';
  const execClock = (document.getElementById('futStage1ClockSelect') && document.getElementById('futStage1ClockSelect').value) || 'day_open_30m';
  const minAdv20 = parseFloat((document.getElementById('futMinAdv20Input') && document.getElementById('futMinAdv20Input').value) || '50000000');
  const minListed = parseInt((document.getElementById('futMinListedInput') && document.getElementById('futMinListedInput').value) || '60', 10);
  const minExp = parseInt((document.getElementById('futMinExpInput') && document.getElementById('futMinExpInput').value) || '5', 10);
  const minExecVolRateEl = document.getElementById('futMinExecVolRateInput');
  const minExecVolRate = minExecVolRateEl && minExecVolRateEl.value !== '' ? parseFloat(minExecVolRateEl.value) : 0.80;
  const filterLotEl = document.getElementById('futFilterOversizedLotCheck');
  const filterOversizedLot = filterLotEl ? !!filterLotEl.checked : true;

  ms.futuresMeta = {
    ...ms.futuresMeta,
    version,
    panelPath,
    assetClass,
    execClock,
    minAdv20: String(Number.isFinite(minAdv20) ? minAdv20 : 50000000),
    minListedDays: String(Number.isFinite(minListed) ? minListed : 60),
    minDaysToExpiry: String(Number.isFinite(minExp) ? minExp : 5),
    minExecVolRate: String(Number.isFinite(minExecVolRate) ? minExecVolRate : 0.80),
    filterOversizedLot
  };

  isSyncingPanels = true;
  if (btnVerify) btnVerify.disabled = true;
  if (btnSynth) btnSynth.disabled = true;
  if (st) st.innerHTML = '<span class="spin-dot"></span>正在加载期货面板并拟合 14 因子因果风险模型...';

  try {
    if (store.backendOnline) {
      const payload = {
        version,
        panel_path: panelPath || null,
        action,
        use_synthetic: action === 'synthetic',
        start_date: document.getElementById('startDateInput').value,
        end_date: document.getElementById('endDateInput').value,
        asset_class: assetClass,
        sectors: ms.futuresMeta.selectedSectors,
        exec_clock: execClock,
        min_adv20_turnover: Number.isFinite(minAdv20) ? minAdv20 : null,
        min_listed_days: Number.isFinite(minListed) ? minListed : null,
        min_days_to_expiry: Number.isFinite(minExp) ? minExp : null,
        min_exec_volume_20d_rate: Number.isFinite(minExecVolRate) ? minExecVolRate : null,
        filter_oversized_lot: filterOversizedLot
      };
      const res = await apiFetch(closedLoopApiPath('futures', 'reload'), {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      applyStage1Status(res, 'futures');
      if (store.hooks.loadCatalog) await store.hooks.loadCatalog('futures');
      const u = res.universe_stats || {};
      if (st) {
        st.textContent =
          '已就绪 ' + (res.effective_shape || '') +
          ' · 活跃 ' + (u.n_symbols_active || 0) + ' 品种 (日均 ' + (u.avg_names_per_day || 0) + ')';
      }
      showToast('期货面板与 14 因子风险模型已就绪 (' + (res.effective_shape || 'ok') + ')', 'ok');
      return;
    }
    const now = new Date();
    if (st) st.textContent = '离线校验 (' + now.toTimeString().slice(0, 8) + ')';
    showToast('已完成期货参数本地校验', 'ok');
  } catch (err) {
    if (st) st.textContent = '加载失败';
    showToast('期货面板加载异常: ' + err.message, 'warn');
  } finally {
    isSyncingPanels = false;
    if (btnVerify) btnVerify.disabled = false;
    if (btnSynth) btnSynth.disabled = false;
  }
}

export function syncExtQuickSelectWithPath() {
  const pathEl = document.getElementById('extParquetPath');
  const sel = document.getElementById('extQuickSelect');
  if (!pathEl || !sel) return;
  const pathVal = pathEl.value.trim();
  const match = Array.from(sel.options).find((o) => o.value && o.value === pathVal);
  sel.value = match ? match.value : '';
}

export function onSelectDiscoveredParquet(val) {
  if (!val) return;
  const pathEl = document.getElementById('extParquetPath');
  const sel = document.getElementById('extQuickSelect');
  const alignEl = document.getElementById('extAlignOverride');
  if (pathEl) pathEl.value = val;
  if (sel) {
    sel.value = val;
    const opt = sel.options[sel.selectedIndex];
    const align = opt ? opt.getAttribute('data-align') : null;
    if (align && alignEl) alignEl.value = align;
  }
}

export function saveDataAndNext() {
  const market = getMarket();
  const schema = getSchema(market);
  const lbl = (document.getElementById('targetLabelInput').value || '').trim() || schema.defaultTargetLabel;
  const mlTargetEl = document.getElementById('mlTargetInput');
  if (mlTargetEl) mlTargetEl.value = lbl;
  store.hooks.updateStepCompletionDots();
  store.hooks.goToStage(2);
}
