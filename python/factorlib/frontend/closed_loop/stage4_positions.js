/**
 * Stage 4: Positions — 组合构建、动态风控约束、市场感知 LP 引导与单日诊断 (closed_loop/stage4_positions.js)
 */

import { apiFetch, closedLoopApiPath } from './api.js';
import {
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

export function switchPosTab(tab) {
  const ms = getMarketState();
  ms.posTab = tab;
  ['qp', 'rule', 'custom'].forEach((t) => {
    const tb = document.getElementById('postab-' + t);
    const pn = document.getElementById('pospanel-' + t);
    if (tb) tb.classList.toggle('active', t === tab);
    if (pn) pn.classList.toggle('hidden', t !== tab);
  });
  updateLpCapGuidance();
  updateTurnoverGuidance();
}

export function updateTurnoverGuidance() {
  const market = getMarket();
  const ms = getMarketState(market);
  const banner = document.getElementById('futTurnoverAdviceBanner');
  if (!banner) return;
  const toEl = document.getElementById('turnoverPenaltyInput');
  const val = toEl ? parseFloat(toEl.value) : NaN;
  const lowTurnoverPen = market === 'futures' && ms.posTab === 'qp' && (Number.isNaN(val) || val < 0.001);
  banner.classList.toggle('hidden', !lowTurnoverPen);
}

export function applyFutTurnoverRecommended() {
  const toEl = document.getElementById('turnoverPenaltyInput');
  if (toEl) {
    toEl.value = '0.003';
    updateTurnoverGuidance();
    showToast('已套用期货推荐换手惩罚 γ = 0.003', 'ok');
  }
}

/**
 * Bug #4 修复：依据当前市场动态推荐纯 LP 单标的权重上限（A股 0.015 / 期货 0.12），
 * 并在未设上限或上限过高时于表单、单日诊断按钮旁及 Stage 5 回测按钮旁同步展示醒目引导与一键套用。
 */
export function updateLpCapGuidance() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const lpCap = schema.lpCap;
  const optSel = document.getElementById('optModeSelect');
  const maxSingleEl = document.getElementById('maxSingleW');
  const banner = document.getElementById('lpCapAdviceBanner');
  const textEl = document.getElementById('lpCapAdviceText');
  const btnEl = document.getElementById('lpCapAdviceBtn');
  const solveBadge = document.getElementById('lpSolveRiskBadge');
  const btBadge = document.getElementById('lpBacktestRiskBadge');

  const isLp = optSel && optSel.value === 'lp';
  if (maxSingleEl) {
    maxSingleEl.placeholder = isLp ? lpCap.placeholderLp : lpCap.placeholderDefault;
  }

  const val = maxSingleEl ? parseFloat(maxSingleEl.value) : NaN;
  const needsAdvice = isLp && (Number.isNaN(val) || val <= 0 || val > lpCap.warnAbove);

  if (textEl) {
    textEl.innerHTML =
      '<strong>[LP 集中度提示]</strong> 纯线性规划 (LP) 无二阶方差风险惩罚，若 ' +
      '<span class="mono">max_single_weight</span> 留空或过高将极度集中持仓；' +
      schema.label + '建议限制' + lpCap.unitLabel + '在 <strong>' + lpCap.rangeText +
      '</strong>（如 <span class="mono">' + lpCap.recommendedStr + '</span>）。';
  }
  if (btnEl) {
    btnEl.textContent = '一键填入推荐上限 (' + lpCap.recommendedStr + ')';
  }
  if (banner) {
    banner.classList.toggle('hidden', !needsAdvice);
  }

  const showBtnBadge = needsAdvice && ms.posTab === 'qp';
  [solveBadge, btBadge].forEach((badge) => {
    if (!badge) return;
    badge.classList.toggle('hidden', !showBtnBadge);
    const spanEl = badge.querySelector('.lp-risk-text');
    const applyBtn = badge.querySelector('button');
    if (spanEl) {
      spanEl.textContent = 'LP 未设' + lpCap.unitLabel + ' (推荐 ' + lpCap.recommendedStr + ')';
    }
    if (applyBtn) {
      applyBtn.textContent = '套用 ' + lpCap.recommendedStr;
    }
  });
}

export function applyLpRecommendedCap() {
  const market = getMarket();
  const schema = getSchema(market);
  const maxSingleEl = document.getElementById('maxSingleW');
  if (maxSingleEl) {
    maxSingleEl.value = schema.lpCap.recommendedStr;
    updateLpCapGuidance();
    showToast(
      '已填入纯 LP 推荐' + schema.lpCap.unitLabel + ': ' + schema.lpCap.recommendedStr,
      'ok'
    );
  }
}

export function onOptModeChange() {
  const modeSel = document.getElementById('optModeSelect');
  if (!modeSel) return;
  const mode = modeSel.value;
  const isLp = mode === 'lp';
  const raInput = document.getElementById('riskAversionInput');
  const srCheck = document.getElementById('specificRiskCheck');
  if (raInput) {
    raInput.disabled = isLp;
    if (isLp) {
      raInput.dataset.prevVal = raInput.value;
      raInput.value = '0';
    } else if (raInput.dataset.prevVal != null) {
      raInput.value = raInput.dataset.prevVal;
    }
  }
  if (srCheck) {
    srCheck.disabled = isLp;
    if (isLp) {
      srCheck.checked = false;
    } else if (raInput && raInput.dataset.prevVal != null) {
      srCheck.checked = true;
    }
  }
  updateLpCapGuidance();
  updateTurnoverGuidance();
}

export async function loadWorkspaceStrategyFile(pathVal) {
  const market = getMarket();
  const ms = getMarketState(market);
  if (!pathVal) return;
  if (!store.backendOnline) {
    showToast('离线模式下请使用本地文件上传或手动粘贴源码', 'warn');
    return;
  }
  try {
    const res = await apiFetch(
      closedLoopApiPath(market, 'strategy-source?path=' + encodeURIComponent(pathVal))
    );
    document.getElementById('customStrategyCode').value = res.code || '';
    ms.customStrategySourcePath = res.path || pathVal;
    showToast('已加载策略源码: ' + ms.customStrategySourcePath, 'ok');
  } catch (err) {
    showToast('加载策略文件失败: ' + err.message, 'warn');
  }
}

export function onUploadStrategyFile(inputEl) {
  const ms = getMarketState();
  const file = inputEl && inputEl.files && inputEl.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function (ev) {
    document.getElementById('customStrategyCode').value = String(ev.target.result || '');
    ms.customStrategySourcePath = file.name;
    showToast('已读取本地策略文件: ' + file.name, 'ok');
  };
  reader.readAsText(file, 'utf-8');
}

export function validateCustomStrategyConfigJson(notify) {
  const ta = document.getElementById('customStrategyConfig');
  const badge = document.getElementById('customStrategyConfigStatus');
  if (!ta) return { ok: true, value: {} };
  const raw = (ta.value || '').trim();
  if (!raw) {
    ta.classList.remove('input-invalid');
    if (badge) {
      badge.className = 'mono json-valid-ok';
      badge.textContent = '✓ 空配置 (使用策略 DEFAULTS)';
    }
    return { ok: true, value: {} };
  }
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('根结构必须为 JSON 对象 {...}');
    }
    ta.classList.remove('input-invalid');
    const nKeys = Object.keys(parsed).length;
    if (badge) {
      badge.className = 'mono json-valid-ok';
      badge.textContent = '✓ JSON 格式合法 (' + nKeys + ' 项参数)';
    }
    return { ok: true, value: parsed };
  } catch (err) {
    ta.classList.add('input-invalid');
    if (badge) {
      badge.className = 'mono json-valid-err';
      badge.textContent = '✕ JSON 语法错误: ' + err.message;
    }
    if (notify) {
      showToast('策略配置 JSON 语法错误: ' + err.message, 'warn');
    }
    return { ok: false, error: err.message, value: {} };
  }
}

export function parseCustomStrategyConfigJson() {
  const res = validateCustomStrategyConfigJson(false);
  return res.ok ? res.value : {};
}

export function toggleBenchProxyFields() {
  const sel = document.getElementById('benchModeSelect');
  const box = document.getElementById('benchProxyFields');
  if (sel && box) {
    box.classList.toggle('hidden', sel.value !== 'mkt_cap_proxy');
  }
}

export function toggleExtModule(bodyId, checked) {
  const el = document.getElementById(bodyId);
  if (el) el.classList.toggle('hidden', !checked);
}

/* Dynamic Style Bounds (10 Barra for stocks, 6 Futures styles for futures) */
export function addStyleBoundRow() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const used = ms.styleBounds.map((s) => s.factor);
  const nextFactor = schema.styles.find((f) => !used.includes(f)) || schema.styles[0];
  ms.styleBounds.push({ factor: nextFactor, bound: schema.defaultStyleBound });
  renderStyleBounds();
}

export function updateStyleBoundFactor(idx, val) {
  const ms = getMarketState();
  if (ms.styleBounds[idx]) ms.styleBounds[idx].factor = val;
}

export function updateStyleBoundVal(idx, val) {
  const ms = getMarketState();
  if (ms.styleBounds[idx]) ms.styleBounds[idx].bound = val;
}

export function removeStyleBoundRow(idx) {
  const ms = getMarketState();
  ms.styleBounds.splice(idx, 1);
  renderStyleBounds();
}

export function renderStyleBounds() {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const box = document.getElementById('styleBoundsContainer');
  if (!box) return;
  const labelDesc = market === 'futures'
    ? '当前无任何期货 6 风格净暴露约束（所有风格默认完全自由，点击右侧按需添加）。'
    : '当前无任何 Barra 风格偏离硬约束（所有 10 个 CNE5 风格默认完全自由，点击右侧按需添加）。';

  if (ms.styleBounds.length === 0) {
    box.innerHTML =
      '<div class="empty-box">' +
      '<span>' + labelDesc + '</span>' +
      '<button class="btn btn-sm" onclick="addStyleBoundRow()">+ 添加风格约束</button>' +
      '</div>';
    return;
  }
  box.innerHTML = ms.styleBounds
    .map((item, idx) => {
      const opts = schema.styles
        .map((s) => '<option value="' + s + '"' + (s === item.factor ? ' selected' : '') + '>' + s + '</option>')
        .join('');
      return (
        '<div class="style-bound-row">' +
        '<select class="mono" onchange="updateStyleBoundFactor(' + idx + ', this.value)">' + opts + '</select>' +
        '<input type="number" class="mono" step="0.05" min="0" value="' + escapeHtml(item.bound) + '" placeholder="偏离上限 (±σ)" oninput="updateStyleBoundVal(' + idx + ', this.value)" />' +
        '<button class="btn btn-sm btn-danger-outline" onclick="removeStyleBoundRow(' + idx + ')">删除</button>' +
        '</div>'
      );
    })
    .join('');
}

/* Futures-specific Dynamic Sector Bounds (7 Primary Sectors) */
export function addSectorBoundRow() {
  const ms = getMarketState('futures');
  const used = ms.sectorBounds.map((s) => s.sector);
  const nextSector = FUTURES_SECTORS.find((f) => !used.includes(f)) || FUTURES_SECTORS[0];
  ms.sectorBounds.push({ sector: nextSector, bound: '0.30' });
  renderSectorBounds();
}

export function updateSectorBoundSector(idx, val) {
  const ms = getMarketState('futures');
  if (ms.sectorBounds[idx]) ms.sectorBounds[idx].sector = val;
}

export function updateSectorBoundVal(idx, val) {
  const ms = getMarketState('futures');
  if (ms.sectorBounds[idx]) ms.sectorBounds[idx].bound = val;
}

export function removeSectorBoundRow(idx) {
  const ms = getMarketState('futures');
  ms.sectorBounds.splice(idx, 1);
  renderSectorBounds();
}

export function renderSectorBounds() {
  const ms = getMarketState('futures');
  const box = document.getElementById('futSectorBoundsContainer');
  if (!box) return;
  if (ms.sectorBounds.length === 0) {
    box.innerHTML =
      '<div class="empty-box">' +
      '<span>当前无任何 7 板块净暴露硬约束（所有板块敞口默认自由，点击右侧按需添加）。</span>' +
      '<button class="btn btn-sm" onclick="addSectorBoundRow()">+ 添加板块约束</button>' +
      '</div>';
    return;
  }
  box.innerHTML = ms.sectorBounds
    .map((item, idx) => {
      const opts = FUTURES_SECTORS
        .map((s) => '<option value="' + escapeHtml(s) + '"' + (s === item.sector ? ' selected' : '') + '>' + escapeHtml(s) + '</option>')
        .join('');
      return (
        '<div class="style-bound-row">' +
        '<select class="mono" onchange="updateSectorBoundSector(' + idx + ', this.value)">' + opts + '</select>' +
        '<input type="number" class="mono" step="0.05" min="0" value="' + escapeHtml(item.bound) + '" placeholder="板块净暴露上限 (±)，如 0.30" oninput="updateSectorBoundVal(' + idx + ', this.value)" />' +
        '<button class="btn btn-sm btn-danger-outline" onclick="removeSectorBoundRow(' + idx + ')">删除</button>' +
        '</div>'
      );
    })
    .join('');
}

export async function runOneDaySolveDiagnostic() {
  const market = getMarket();
  const ms = getMarketState(market);
  const isCustom = ms.posTab === 'custom';
  const isRule = ms.posTab === 'rule';

  if (isCustom) {
    const v = validateCustomStrategyConfigJson(true);
    if (!v.ok) {
      document.getElementById('customStrategyConfig').focus();
      return;
    }
  }

  let boxId = 'oneDaySolveResultBox';
  let btnId = 'testSolveDayBtn';
  if (isCustom) {
    boxId = 'customSolveResultBox';
    btnId = 'testCustomSolveBtn';
  } else if (isRule && market === 'futures') {
    boxId = 'futRuleSolveResultBox';
    btnId = 'testFutRuleSolveBtn';
  }
  const box = document.getElementById(boxId);
  const btn = document.getElementById(btnId);
  if (!box) return;
  box.classList.remove('hidden');
  box.innerHTML = '<span class="mono muted"><span class="spin-dot"></span>正在执行单截面日求解诊断...</span>';

  const cfg = store.hooks.captureConfigSnapshot ? store.hooks.captureConfigSnapshot() : {};
  if (store.backendOnline) {
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch(closedLoopApiPath(market, 'solve-day'), {
        method: 'POST',
        body: JSON.stringify({
          data: cfg.data,
          positions: cfg.positions,
          orders: cfg.orders,
          signal_id: ms.predictionSignal ? ms.predictionSignal.signal_id : null
        })
      });
      if (res.status === 'error') {
        box.innerHTML = '<span class="mono" style="color:var(--accent-red);">单日求解诊断失败: ' + escapeHtml(res.error || '未知错误') + '</span>';
        return;
      }
      if (market === 'futures') {
        const stExp = (res.style_exposures || [])
          .map((s) => s.factor + ':' + (s.exposure >= 0 ? '+' : '') + Number(s.exposure || 0).toFixed(3))
          .join(' · ');
        const secExp = (res.sector_exposures || [])
          .map((s) => s.sector + ':' + (s.exposure >= 0 ? '+' : '') + Number(s.exposure || 0).toFixed(3))
          .join(' · ');
        box.innerHTML =
          '<div class="row-between" style="margin-bottom:6px;">' +
          '<strong class="mono" style="color:var(--ok-green);">[SOLVED] 截面日 ' + escapeHtml(res.date) + ' · 模式/求解器: ' + escapeHtml(res.solver_used) + ' (' + escapeHtml(res.solve_status) + ')</strong>' +
          '<span class="mono muted" style="font-size:11.5px;">耗时: ' + res.solve_ms + ' ms · Fallback Level: ' + res.fallback_level + '</span>' +
          '</div>' +
          '<div class="grid-4 mono" style="font-size:12px;">' +
          '<div><span class="muted" style="display:block;font-size:11px;">持仓品种 (多 / 空)</span><strong>' + res.n_pos + ' (' + (res.n_long || 0) + 'L / ' + (res.n_short || 0) + 'S)</strong></div>' +
          '<div><span class="muted" style="display:block;font-size:11px;">单品种最大权重</span><strong>' + ((Number(res.max_weight) || 0) * 100).toFixed(2) + '%</strong></div>' +
          '<div><span class="muted" style="display:block;font-size:11px;">总杠杆 / 净敞口</span><strong>' + Number(res.gross_leverage || 0).toFixed(2) + 'x / ' + (Number(res.net_exposure || 0) >= 0 ? '+' : '') + Number(res.net_exposure || 0).toFixed(3) + '</strong></div>' +
          '<div><span class="muted" style="display:block;font-size:11px;">预估保证金占用率</span><strong>' + ((Number(res.margin_utilization) || 0) * 100).toFixed(1) + '%</strong></div>' +
          '</div>' +
          '<div class="mono muted" style="font-size:11px; margin-top:8px; line-height:1.45;">6 风格暴露: ' + escapeHtml(stExp || '—') + '</div>' +
          '<div class="mono muted" style="font-size:11px; margin-top:4px; line-height:1.45;">7 板块净暴露: ' + escapeHtml(secExp || '—') + '</div>';
      } else {
        const expSummary = (res.style_exposures || [])
          .map((s) => s.factor + ':' + (s.exposure >= 0 ? '+' : '') + s.exposure.toFixed(3) + (s.bound != null ? ('(±' + s.bound + ')') : ''))
          .join(' · ');
        box.innerHTML =
          '<div class="row-between" style="margin-bottom:6px;">' +
          '<strong class="mono" style="color:var(--ok-green);">[SOLVED] 截面日 ' + escapeHtml(res.date) + ' · 求解器: ' + escapeHtml(res.solver_used) + ' (' + escapeHtml(res.solve_status) + ')</strong>' +
          '<span class="mono muted" style="font-size:11.5px;">耗时: ' + res.solve_ms + ' ms · Fallback Level: ' + res.fallback_level + '</span>' +
          '</div>' +
          '<div class="grid-3 mono" style="font-size:12px;">' +
          '<div><span class="muted" style="display:block;font-size:11px;">入选持仓股票数 (w &gt; 1e-6)</span><strong>' + res.n_pos + ' 只</strong></div>' +
          '<div><span class="muted" style="display:block;font-size:11px;">单票最大权重 (max_w)</span><strong>' + (res.max_weight * 100).toFixed(2) + '%</strong></div>' +
          '<div><span class="muted" style="display:block;font-size:11px;">权重总和 (sum_w)</span><strong>' + (res.sum_weights * 100).toFixed(1) + '%</strong></div>' +
          '</div>' +
          '<div class="mono muted" style="font-size:11px; margin-top:8px; line-height:1.45;">10 维风格暴露: ' + escapeHtml(expSummary) + '</div>';
      }
      showToast('单日求解验证完成 (solver=' + res.solver_used + ', n_pos=' + res.n_pos + ')', 'ok');
    } catch (err) {
      box.innerHTML = '<span class="mono" style="color:var(--accent-red);">单日求解诊断失败: ' + escapeHtml(err.message) + '</span>';
    } finally {
      if (btn) btn.disabled = false;
    }
    return;
  }

  box.innerHTML = market === 'futures'
    ? '<strong class="mono" style="color:var(--ok-green);">[离线预览] solver: CLARABEL · status: optimal · n_pos: 36 品种 · gross_leverage: 1.85x · margin: 22.4%</strong>'
    : '<strong class="mono" style="color:var(--ok-green);">[离线预览] solver: MOSEK · status: optimal · n_pos: 142 只 · max_w: 2.00%</strong>';
}
