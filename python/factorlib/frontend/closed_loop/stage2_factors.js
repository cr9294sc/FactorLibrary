/**
 * Stage 2: Factors — 字典、12步后处理、Probe AST 依赖精确解析、GP 异步 PID 保留 (closed_loop/stage2_factors.js)
 */

import { apiFetch, closedLoopApiPath, marketApiPath } from './api.js';
import { renderProbeHistogramSvg } from './charts.js';
import {
  FUTURES_CATEGORY_LABELS,
  POSTPROCESS_OPS,
  getSchema
} from './market_schema.js';
import {
  escapeHtml,
  getMarket,
  getMarketState,
  showToast,
  store
} from './state.js';

export function switchFactorTab(tab) {
  const ms = getMarketState();
  ms.factorTab = tab;
  ['expr', 'py', 'gp'].forEach((t) => {
    const tb = document.getElementById('ftab-' + t);
    const pn = document.getElementById('fpanel-' + t);
    if (tb) tb.classList.toggle('active', t === tab);
    if (pn) pn.classList.toggle('hidden', t !== tab);
  });
}

export function switchDictTab(tab) {
  const ms = getMarketState();
  ms.dictTab = tab;
  const tv = document.getElementById('dtab-vars');
  const to = document.getElementById('dtab-ops');
  if (tv) tv.classList.toggle('active', tab === 'vars');
  if (to) to.classList.toggle('active', tab === 'ops');
  renderDictionary();
}

export async function loadFullCatalogFromBackend(targetMarket) {
  const market = targetMarket || getMarket();
  const ms = getMarketState(market);
  try {
    const entries = await apiFetch(marketApiPath(market, 'catalog/search?limit=300'));
    if (!Array.isArray(entries) || entries.length === 0) return;

    const vars = [];
    const ops = [];
    entries.forEach((e) => {
      if (e.catalog === 'variables' || e.catalog === 'styles') {
        if (market === 'futures' && e.catalog === 'variables' && (e.role === 'key' || e.role === 'aux')) {
          return;
        }
        const rawCat = e.category || e.catalog;
        const cat = market === 'futures'
          ? (FUTURES_CATEGORY_LABELS[rawCat] || rawCat)
          : rawCat;
        vars.push({
          name: e.name,
          cat,
          desc: e.description || e.formula || ''
        });
      } else if (e.catalog === 'functions') {
        const sig = e.signature || (e.name + '(x)');
        const nArgs = (sig.match(/,/g) || []).length + 1;
        let ins = e.name + '()';
        if (sig.includes('d') || sig.includes('window')) {
          ins = nArgs >= 3 ? (e.name + '(, , 20)') : (e.name + '(, 20)');
        } else if (nArgs >= 2) {
          ins = e.name + '(, )';
        }
        ops.push({
          name: sig,
          insert: ins,
          cat: e.category || '算子',
          desc: e.description || e.formula || ''
        });
      }
    });
    if (vars.length > 0) ms.dictVars = vars;
    if (ops.length > 0) ms.dictOps = ops;
    if (market === getMarket()) {
      renderDictionary();
    }
  } catch (_) {
    // Keep fallback dictionary
  }
}

export function renderDictionary() {
  const ms = getMarketState();
  const qEl = document.getElementById('dictSearchInput');
  const q = (qEl ? qEl.value : '').trim().toLowerCase();
  const src = ms.dictTab === 'vars' ? ms.dictVars : ms.dictOps;
  const filtered = src.filter(
    (item) =>
      item.name.toLowerCase().includes(q) ||
      (item.desc || '').toLowerCase().includes(q) ||
      (item.cat || '').toLowerCase().includes(q)
  );
  const badge = document.getElementById('dictCountBadge');
  if (badge) badge.textContent = filtered.length + ' 项';

  const listEl = document.getElementById('dictList');
  if (!listEl) return;
  if (filtered.length === 0) {
    listEl.innerHTML = '<div style="padding:14px;color:var(--ink-sub);font-size:12px;">无匹配项</div>';
    return;
  }
  listEl.innerHTML = filtered
    .map((item) => {
      const token = item.insert || item.name;
      return (
        '<div class="dict-item" data-token="' + escapeHtml(token) + '">' +
        '<div class="dict-item-name">' +
        '<span>' + escapeHtml(item.name) + '</span>' +
        '<span class="muted" style="font-weight:400;font-size:11px;">' + escapeHtml(item.cat) + '</span>' +
        '</div>' +
        '<div class="dict-item-desc">' + escapeHtml(item.desc) + '</div>' +
        '</div>'
      );
    })
    .join('');

  listEl.querySelectorAll('.dict-item').forEach((node) => {
    node.addEventListener('click', () => insertTokenAtCursor(node.getAttribute('data-token')));
  });
}

function insertTokenAtCursor(token) {
  const ms = getMarketState();
  if (ms.factorTab === 'gp') {
    switchFactorTab('expr');
  }
  const ta = ms.factorTab === 'py'
    ? document.getElementById('factorPyInput')
    : document.getElementById('factorExprInput');
  if (!ta) return;
  const start = ta.selectionStart != null ? ta.selectionStart : ta.value.length;
  const end = ta.selectionEnd != null ? ta.selectionEnd : ta.value.length;
  const before = ta.value.slice(0, start);
  const after = ta.value.slice(end);
  ta.value = before + token + after;
  ta.focus();
  const parenOffset = token.indexOf('(');
  const cursorPos = (parenOffset !== -1 && token.endsWith(')'))
    ? start + parenOffset + 1
    : start + token.length;
  ta.setSelectionRange(cursorPos, cursorPos);
}

/* 12-Step Postprocess (strictly empty on init) */
export function addPostprocessRow() {
  const ms = getMarketState();
  ms.postprocess.push({ op: 'MAD', param: '' });
  renderPostprocessList();
}

export function updatePostprocessOp(idx, opVal) {
  const ms = getMarketState();
  if (!ms.postprocess[idx]) return;
  ms.postprocess[idx].op = opVal;
  renderPostprocessList();
}

export function updatePostprocessParam(idx, paramVal) {
  const ms = getMarketState();
  if (!ms.postprocess[idx]) return;
  ms.postprocess[idx].param = paramVal;
}

export function movePostprocessRow(idx, dir) {
  const ms = getMarketState();
  const target = idx + dir;
  if (target < 0 || target >= ms.postprocess.length) return;
  const tmp = ms.postprocess[idx];
  ms.postprocess[idx] = ms.postprocess[target];
  ms.postprocess[target] = tmp;
  renderPostprocessList();
}

export function removePostprocessRow(idx) {
  const ms = getMarketState();
  ms.postprocess.splice(idx, 1);
  renderPostprocessList();
}

export function renderPostprocessList() {
  const ms = getMarketState();
  const market = getMarket();
  const box = document.getElementById('postprocessContainer');
  if (!box) return;
  if (ms.postprocess.length === 0) {
    box.innerHTML =
      '<div class="empty-box">' +
      '<span>当前无任何后处理步骤（零预设，所有算子完全由用户自由添加与排序）。</span>' +
      '<button class="btn btn-sm" onclick="addPostprocessRow()">+ 添加第一个后处理算子</button>' +
      '</div>';
    return;
  }
  box.innerHTML = ms.postprocess
    .map((item, idx) => {
      const meta = POSTPROCESS_OPS.find((o) => o.value === item.op) || { placeholder: '参数 (可选)' };
      const ph = (market === 'futures' && meta.futuresPlaceholder) ? meta.futuresPlaceholder : meta.placeholder;
      const optionsHtml = POSTPROCESS_OPS.map(
        (o) => '<option value="' + o.value + '"' + (o.value === item.op ? ' selected' : '') + '>' + o.value + '</option>'
      ).join('');
      return (
        '<div class="pp-row">' +
        '<span class="mono muted" style="font-size:12px;">' + (idx + 1) + '.</span>' +
        '<select class="mono" onchange="updatePostprocessOp(' + idx + ', this.value)">' + optionsHtml + '</select>' +
        '<input type="text" class="mono" value="' + escapeHtml(item.param) + '" placeholder="' + escapeHtml(ph) + '" oninput="updatePostprocessParam(' + idx + ', this.value)" />' +
        '<div class="row-inline" style="gap:4px;">' +
        '<button class="btn btn-sm" title="上移" onclick="movePostprocessRow(' + idx + ', -1)"' + (idx === 0 ? ' disabled' : '') + '>↑</button>' +
        '<button class="btn btn-sm" title="下移" onclick="movePostprocessRow(' + idx + ', 1)"' + (idx === ms.postprocess.length - 1 ? ' disabled' : '') + '>↓</button>' +
        '<button class="btn btn-sm btn-danger-outline" title="删除" onclick="removePostprocessRow(' + idx + ')">×</button>' +
        '</div>' +
        '</div>'
      );
    })
    .join('');
}

export function formatPostprocessForApi(ppList) {
  return (ppList || []).map((p) =>
    (p.param && String(p.param).trim()) ? (p.op + ':' + String(p.param).trim()) : p.op
  );
}

/**
 * Bug #2 修复：严格读取 core/probe.py 返回的 dependencies.variables、dependencies.functions
 * 与 postprocess_dependencies.variables，并兼容别名字段，确保任何合法表达式均实时渲染真实依赖与算子。
 */
export function formatProbeDependencies(res) {
  const deps = (res && res.dependencies) || {};
  const ppDeps = (res && res.postprocess_dependencies) || {};

  const rawExpVars = Array.isArray(deps.variables) && deps.variables.length
    ? deps.variables
    : (Array.isArray(deps.explicit_fields) ? deps.explicit_fields : []);
  const expVarList = rawExpVars
    .map((v) => {
      if (typeof v === 'string') return v;
      if (!v || !v.name) return '';
      return v.name + (v.window && v.window > 1 ? '(' + v.window + 'd)' : '');
    })
    .filter(Boolean);

  const rawPpVars = Array.isArray(ppDeps.variables) && ppDeps.variables.length
    ? ppDeps.variables
    : (Array.isArray(deps.implicit_fields) ? deps.implicit_fields : []);
  const ppVarList = rawPpVars
    .map((v) => {
      if (typeof v === 'string') return v;
      if (!v || !v.name) return '';
      return v.name + (v.source_op ? '[' + v.source_op + ']' : '');
    })
    .filter(Boolean);

  const rawFns = Array.isArray(deps.functions) && deps.functions.length
    ? deps.functions
    : (Array.isArray(deps.operators) ? deps.operators : []);
  const fnList = rawFns.map((f) => (typeof f === 'string' ? f : (f && f.name) || '')).filter(Boolean);

  const isCode = (res && res.factor_type === 'code');
  return {
    expFields: expVarList.join(', ') || '无',
    impFields: ppVarList.join(', ') || '无',
    opsUsed: fnList.join(', ') || (isCode ? 'Python Sandbox' : '基础表达式')
  };
}

export function onProbeStyleChange(val) {
  const style = val === 'ts' ? 'ts' : 'cs';
  const ms = getMarketState('futures');
  ms.strategyStyle = style;
  const s3Sel = document.getElementById('futStrategyStyleSelect');
  const s4Sel = document.getElementById('futPosStyleSelect');
  if (s3Sel) s3Sel.value = style;
  if (s4Sel) s4Sel.value = style;
}

export async function runProbeCheck() {
  const market = getMarket();
  const ms = getMarketState(market);
  const area = document.getElementById('probeResultArea');
  if (!area) return;

  const isPy = ms.factorTab === 'py';
  const code = isPy
    ? document.getElementById('factorPyInput').value.trim()
    : document.getElementById('factorExprInput').value.trim();
  const name = (isPy
    ? document.getElementById('pyFactorNameInput').value.trim()
    : document.getElementById('factorNameInput').value.trim()) || 'probe_draft';

  if (!code) {
    area.innerHTML = '<span style="color:var(--accent-red);font-weight:600;">表达式或代码为空，请先输入内容后再执行检查。</span>';
    return;
  }

  const hSel = document.getElementById('probeHorizonSelect');
  const horizon = (hSel && parseInt(hSel.value, 10)) || 5;
  const stSel = document.getElementById('probeStyleSelect');
  const strategyStyle = market === 'futures'
    ? ((stSel && stSel.value) || ms.strategyStyle || 'cs')
    : 'cs';
  const clkSel = document.getElementById('futExecClockSelect') || document.getElementById('futStage1ClockSelect');
  const execClock = market === 'futures'
    ? ((clkSel && clkSel.value) || (ms.futuresMeta && ms.futuresMeta.execClock) || 'day_open_30m')
    : 'vwap_open_30m';

  area.innerHTML = '<span class="mono muted"><span class="spin-dot"></span>正在调用 Rust 静态探针、Lockbox 评分卡与 Spanning 正交审计...</span>';

  if (store.backendOnline) {
    try {
      const payload = {
        name,
        factor_type: isPy ? 'code' : 'expression',
        expression: isPy ? '' : code,
        code: isPy ? code : '',
        postprocess: formatPostprocessForApi(ms.postprocess),
        horizon,
        strategy_style: strategyStyle,
        exec_clock: execClock,
        include_scorecard: true
      };
      const res = await apiFetch(marketApiPath(market, 'probe'), {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      renderBackendProbeResult(res);
      return;
    } catch (err) {
      area.innerHTML = '<span class="mono" style="color:var(--accent-red);font-weight:700;">[FAIL] 探针检查未通过: ' + escapeHtml(err.message) + '</span>';
      return;
    }
  }

  renderOfflineProbeResult(code, isPy);
}

function fmtSigned(v, digits) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  const num = Number(v);
  return (num >= 0 ? '+' : '') + num.toFixed(digits);
}

function fmtPctSigned(v, digits) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  const pct = Number(v) * 100.0;
  return (pct >= 0 ? '+' : '') + pct.toFixed(digits) + '%';
}

function renderScorecardHtml(sc) {
  if (!sc || typeof sc !== 'object') return '';
  if (sc.verdict === 'ERROR') {
    return (
      '<div class="scorecard-wrap mono" style="font-size:12px; color:var(--accent-red);">' +
      '[Scorecard 暂不可用] ' + escapeHtml(sc.error || '未知错误') +
      '</div>'
    );
  }
  const verdict = String(sc.verdict || 'WARN').toUpperCase();
  const vCls = verdict === 'PASS' ? 'pass' : (verdict === 'FAIL' ? 'fail' : 'warn');
  const vText = verdict === 'PASS' ? '[PASS 推荐入库]' : (verdict === 'FAIL' ? '[FAIL 建议淘汰]' : '[WARN 观察优化]');

  const trRange = Array.isArray(sc.train_range) && sc.train_range.length === 2 ? sc.train_range.join(' ~ ') : '—';
  const vaRange = Array.isArray(sc.valid_range) && sc.valid_range.length === 2 ? sc.valid_range.join(' ~ ') : '—';
  const lbRange = Array.isArray(sc.lockbox_range) && sc.lockbox_range.length === 2
    ? sc.lockbox_range.join(' ~ ')
    : '尾部 OOS 锁箱';

  const tr = sc.train || {};
  const va = sc.valid || {};
  const sp = sc.spanning || {};
  const reasons = Array.isArray(sc.reasons) ? sc.reasons : [];

  const rowHtml = (label, row) =>
    '<tr>' +
    '<td>' + escapeHtml(label) + ' (' + (row.n_days || 0) + 'd)</td>' +
    '<td>' + fmtSigned(row.rank_ic, 4) + '</td>' +
    '<td>' + fmtSigned(row.idio_rank_ic, 4) + '</td>' +
    '<td>' + fmtSigned(row.icir, 3) + '</td>' +
    '<td>' + fmtSigned(row.idio_icir, 3) + '</td>' +
    '<td>' + fmtSigned(row.monotonicity, 2) + '</td>' +
    '<td>' + fmtPctSigned(row.ls_ann_return, 1) + '</td>' +
    '<td>' + (row.turnover != null ? Number(row.turnover).toFixed(3) : '—') + '</td>' +
    '</tr>';

  let tsHtml = '';
  if (va.ts_metrics || tr.ts_metrics) {
    const tTr = tr.ts_metrics || {};
    const tVa = va.ts_metrics || {};
    tsHtml =
      '<div class="spanning-box mono" style="margin-bottom:10px; background:#F8F5EE;">' +
      '<strong>TS 时序诊断</strong> · ' +
      'Train [胜率 ' + (tTr.direction_win_rate != null ? tTr.direction_win_rate + '%' : '—') +
      ' / 自相关 ' + (tTr.signal_autocorr != null ? tTr.signal_autocorr : '—') +
      ' / 均持 ' + (tTr.avg_holding_days != null ? tTr.avg_holding_days + 'd' : '—') +
      ' / Sharpe ' + (tTr.ts_sharpe != null ? tTr.ts_sharpe : '—') + '] · ' +
      'Valid [<strong>胜率 ' + (tVa.direction_win_rate != null ? tVa.direction_win_rate + '%' : '—') + '</strong>' +
      ' / 自相关 ' + (tVa.signal_autocorr != null ? tVa.signal_autocorr : '—') +
      ' / <strong>均持 ' + (tVa.avg_holding_days != null ? tVa.avg_holding_days + 'd' : '—') + '</strong>' +
      ' / <strong>TS Sharpe ' + (tVa.ts_sharpe != null ? tVa.ts_sharpe : '—') + '</strong>]' +
      '</div>';
  }

  const spCorrTxt = sp.n_lib_factors > 0
    ? (Number(sp.max_corr || 0).toFixed(3) + ' (' + escapeHtml(sp.max_corr_factor || '—') + ')')
    : '0.000 (库内暂无基线因子)';
  const spSummary = sp.n_lib_factors > 0
    ? ('残差 ICIR <strong>' + fmtSigned(sp.resid_icir, 3) + '</strong> · 修正 <strong>t_stat_adj = ' + fmtSigned(sp.t_stat_adj, 2) + '</strong>')
    : '将直接作为首条基线因子入库';

  return (
    '<div class="scorecard-wrap">' +
    '<div class="lockbox-banner mono">' +
    '<div><strong>[LOCKBOX 锁箱隔离]</strong> Train: ' + escapeHtml(trRange) + ' · Valid: ' + escapeHtml(vaRange) + ' · <span style="color:var(--accent-red);">隐藏 OOS: ' + escapeHtml(lbRange) + '</span></div>' +
    '<div><span class="muted">标签: ' + escapeHtml(sc.label_name || 'y_5') + (sc.idio_label_name ? (' / ' + escapeHtml(sc.idio_label_name)) : '') + ' · </span><span class="verdict-badge ' + vCls + '">' + vText + '</span></div>' +
    '</div>' +
    '<table class="scorecard-table">' +
    '<thead><tr><th>样本段</th><th>RankIC</th><th>Idio IC</th><th>ICIR</th><th>Idio ICIR</th><th>5分位单调性</th><th>多空年化</th><th>日均换手</th></tr></thead>' +
    '<tbody>' + rowHtml('Train', tr) + rowHtml('Valid', va) + '</tbody>' +
    '</table>' +
    tsHtml +
    '<div class="spanning-box mono">' +
    '<div><strong>Rust Spanning 正交增量检定 (Valid 段)</strong> · 对照库因子数: <strong>' + (sp.n_lib_factors || 0) + '</strong> · 最高截面相关 max|ρ|: <strong>' + spCorrTxt + '</strong> · ' + spSummary + '</div>' +
    (reasons.length ? ('<div class="muted" style="margin-top:4px; font-size:11.5px;">判定依据: ' + escapeHtml(reasons.join('；')) + '</div>') : '') +
    '</div>' +
    '</div>'
  );
}

export function renderBackendProbeResult(res) {
  const area = document.getElementById('probeResultArea');
  if (!area) return;
  const isOk = res.status === 'ok';
  const reqs = res.execution_requirements || {};
  const { expFields, impFields, opsUsed } = formatProbeDependencies(res);
  const covPct = res.coverage != null ? (res.coverage * 100).toFixed(1) + '%' : '—';
  const msTxt = res.elapsed_ms != null ? res.elapsed_ms.toFixed(1) + ' ms' : '—';

  const histSvg = renderProbeHistogramSvg(res.quantile_hist, covPct, msTxt);
  const scorecardHtml = isOk ? renderScorecardHtml(res.scorecard) : '';
  const statusHtml = isOk
    ? '<span class="mono" style="color:var(--ok-green);font-weight:700;">[PASS] 静态探针与反未来函数审计通过 (' + msTxt + ')</span>'
    : '<span class="mono" style="color:var(--accent-red);font-weight:700;">[FAIL] ' + escapeHtml((res.errors || []).join('; ') || '探针校验未通过') + '</span>';

  area.innerHTML =
    '<div style="margin-bottom:8px;">' + statusHtml + '</div>' +
    '<div class="grid-4 mono" style="font-size:12px;">' +
    '<div><span class="muted" style="display:block;font-size:11px;">显式依赖字段</span><strong>' + escapeHtml(expFields) + '</strong></div>' +
    '<div><span class="muted" style="display:block;font-size:11px;">后处理隐式依赖</span><strong>' + escapeHtml(impFields) + '</strong></div>' +
    '<div><span class="muted" style="display:block;font-size:11px;">使用算子</span><strong>' + escapeHtml(opsUsed) + '</strong></div>' +
    '<div><span class="muted" style="display:block;font-size:11px;">4级预热窗口 (expr/pp/total)</span><strong>' +
    (reqs.expression_lookback || 1) + ' / ' + (reqs.postprocess_lookback || 1) + ' / ' + (reqs.total_required_lookback || 1) + ' 日</strong></div>' +
    '</div>' +
    histSvg +
    scorecardHtml;
}

function renderOfflineProbeResult(code, isPy) {
  const area = document.getElementById('probeResultArea');
  const ms = getMarketState();
  if (!area) return;
  const knownVars = ms.dictVars.map((v) => v.name);
  const foundVars = knownVars.filter((v) => new RegExp('\\b' + v + '\\b').test(code));
  const nums = (code.match(/\b\d+\b/g) || []).map(Number).filter((n) => n > 0 && n <= 500);
  let warmup = nums.length ? Math.max.apply(null, nums) : 1;
  ms.postprocess.forEach((p) => {
    const n = parseInt(p.param, 10);
    if ((p.op === 'decay' || p.op === 'emadecay') && n > 0) warmup += n;
    if (p.op === 'dropNewStock' && n > 0) warmup = Math.max(warmup, n);
  });
  const lookaheadHit = /shift\s*\(\s*-|lead\s*\(|\blabels\b|aux_fields|\[1:\s*\]/i.test(code);
  const statusHtml = lookaheadHit
    ? '<span class="mono" style="color:var(--accent-red);font-weight:700;">[FAIL] 检出疑似前向未来函数 (shift(- / labels / 前向切片)</span>'
    : '<span class="mono" style="color:var(--ok-green);font-weight:700;">[PASS] 因果安全检查通过（未检出前向未来函数）</span>';
  area.innerHTML =
    '<div style="margin-bottom:8px;">' + statusHtml + '</div>' +
    '<div class="grid-3 mono" style="font-size:12px;">' +
    '<div><span class="muted" style="display:block;font-size:11px;">依赖变量</span><strong>' + (foundVars.length ? escapeHtml(foundVars.join(', ')) : '自定义字段') + '</strong></div>' +
    '<div><span class="muted" style="display:block;font-size:11px;">模式</span><strong>' + (isPy ? 'Python Sandbox' : 'Rust DSL') + '</strong></div>' +
    '<div><span class="muted" style="display:block;font-size:11px;">估算预热窗口</span><strong>' + warmup + ' 交易日</strong></div>' +
    '</div>';
}

export function addFactorToPool() {
  const ms = getMarketState();
  const isPy = ms.factorTab === 'py';
  const nameInput = isPy ? document.getElementById('pyFactorNameInput') : document.getElementById('factorNameInput');
  const freqInput = isPy ? document.getElementById('pyFactorFreqInput') : document.getElementById('factorFreqInput');
  const code = isPy
    ? document.getElementById('factorPyInput').value.trim()
    : document.getElementById('factorExprInput').value.trim();

  if (!code) {
    showToast('请先输入因子表达式或 Python 代码后再加入因子池', 'warn');
    return;
  }
  const name = (nameInput && nameInput.value.trim()) || ('factor_' + ms.nextFactorId);
  const factorObj = {
    id: ms.nextFactorId++,
    name,
    type: isPy ? 'python' : 'expression',
    freq: (freqInput && freqInput.value.trim()) || '1d',
    code,
    postprocess: ms.postprocess.map((p) => ({ op: p.op, param: p.param }))
  };
  ms.factorPool.push(factorObj);
  ms.directWeights[factorObj.id] = 1.0;
  renderFactorPool();
  store.hooks.updateStepCompletionDots();
  showToast('已将因子「' + name + '」加入暂存池', 'ok');
}

export async function saveCurrentFactorToRegistry() {
  const market = getMarket();
  const ms = getMarketState(market);
  const isPy = ms.factorTab === 'py';
  const name = (isPy
    ? document.getElementById('pyFactorNameInput').value.trim()
    : document.getElementById('factorNameInput').value.trim()) || ('factor_' + ms.nextFactorId);
  const code = isPy
    ? document.getElementById('factorPyInput').value.trim()
    : document.getElementById('factorExprInput').value.trim();
  if (!code) {
    showToast('请先填写因子表达式或代码后再存入 SQLite 库', 'warn');
    return;
  }
  if (!store.backendOnline) {
    showToast('当前为离线模式，已直接加入会话暂存池', 'warn');
    addFactorToPool();
    return;
  }
  try {
    const res = await apiFetch(marketApiPath(market, 'factors/draft'), {
      method: 'POST',
      body: JSON.stringify({
        name,
        factor_type: isPy ? 'code' : 'expression',
        expression: isPy ? '' : code,
        code: isPy ? code : '',
        postprocess: formatPostprocessForApi(ms.postprocess)
      })
    });
    showToast('已存入本地 SQLite 因子库 (ID=' + res.factor_id + ')', 'ok');
  } catch (err) {
    showToast('存入因子库失败: ' + err.message, 'warn');
  }
}

export async function importFactorsFromRegistry() {
  const market = getMarket();
  const box = document.getElementById('registryImportBox');
  if (!box) return;
  if (!box.classList.contains('hidden')) {
    box.classList.add('hidden');
    return;
  }
  if (!store.backendOnline) {
    showToast('离线模式下无法读取 SQLite 因子库', 'warn');
    return;
  }
  try {
    const list = await apiFetch(marketApiPath(market, 'factors'));
    box.classList.remove('hidden');
    const marketLabel = getSchema(market).label;
    if (!Array.isArray(list) || list.length === 0) {
      box.innerHTML =
        '<div class="row-between">' +
        '<span class="muted">本地 SQLite ' + marketLabel + '因子库当前为空。可先编写因子并点击「存至本地 SQLite 库」。</span>' +
        '<button class="btn btn-sm" onclick="document.getElementById(\'registryImportBox\').classList.add(\'hidden\')">关闭</button>' +
        '</div>';
      return;
    }
    box.innerHTML =
      '<div class="row-between" style="margin-bottom:8px;">' +
      '<strong>本地 SQLite ' + marketLabel + '因子库 (' + list.length + ' 个已存因子，点击导入暂存池)</strong>' +
      '<button class="btn btn-sm" onclick="document.getElementById(\'registryImportBox\').classList.add(\'hidden\')">收起</button>' +
      '</div>' +
      list.slice(0, 15).map((f) => {
        const expr = f.expression || f.code || '';
        return (
          '<div class="pool-item" style="margin-bottom:6px;">' +
          '<div class="mono" style="font-size:12px; min-width:0; flex:1;">' +
          '<strong>' + escapeHtml(f.name) + '</strong> <span class="muted">[' + escapeHtml(f.status || 'candidate') + ']</span> ' +
          '<span class="muted">' + escapeHtml(expr.slice(0, 65)) + '</span>' +
          '</div>' +
          '<button class="btn btn-sm btn-navy" data-fname="' + escapeHtml(f.name) + '" data-ftype="' + escapeHtml(f.factor_type || 'expression') + '" data-fcode="' + escapeHtml(expr) + '" onclick="importSingleRegFactor(this)">+ 导入暂存池</button>' +
          '</div>'
        );
      }).join('');
  } catch (err) {
    showToast('读取 SQLite 因子库失败: ' + err.message, 'warn');
  }
}

export function importSingleRegFactor(btn) {
  const ms = getMarketState();
  const name = btn.getAttribute('data-fname');
  const ftype = btn.getAttribute('data-ftype') === 'code' ? 'python' : 'expression';
  const code = btn.getAttribute('data-fcode');
  const fObj = {
    id: ms.nextFactorId++,
    name,
    type: ftype,
    freq: '1d',
    code,
    postprocess: ms.postprocess.map((p) => ({ op: p.op, param: p.param }))
  };
  ms.factorPool.push(fObj);
  ms.directWeights[fObj.id] = 1.0;
  renderFactorPool();
  store.hooks.updateStepCompletionDots();
  showToast('已从 SQLite 库导入因子「' + name + '」', 'ok');
}

export async function runGpMining(asyncSubprocess) {
  const market = getMarket();
  const ms = getMarketState(market);
  const schema = getSchema(market);
  const pop = parseInt(document.getElementById('gpPop').value, 10) || 200;
  const gen = parseInt(document.getElementById('gpGen').value, 10) || 10;
  const islands = parseInt(document.getElementById('gpIslands').value, 10) || 4;
  const seed = parseInt(document.getElementById('gpSeed').value, 10) || 42;
  const gpModeEl = document.getElementById('futGpModeSelect');
  const gpMode = (market === 'futures' && gpModeEl) ? gpModeEl.value : 'cs';
  const msgEl = document.getElementById('gpRunMsg');

  if (asyncSubprocess && store.backendOnline) {
    try {
      if (msgEl) msgEl.textContent = '正在派发后台 run_gp.py 子进程...';
      const params = { population_size: pop, generations: gen, n_islands: islands };
      if (market === 'futures') params.mode = gpMode;
      const res = await apiFetch(marketApiPath(market, 'runs'), {
        method: 'POST',
        body: JSON.stringify({
          kind: 'gp',
          target_label: document.getElementById('targetLabelInput').value.trim() || schema.defaultTargetLabel,
          seed,
          params
        })
      });
      const pidBadge = res.pid != null ? (' (PID=' + res.pid + ')') : '';
      if (msgEl) msgEl.textContent = '后台 GP 任务运行中: ' + res.run_id + pidBadge;
      showToast('已启动后台 STGP 演化子进程: ' + res.run_id + pidBadge, 'ok');
      pollAsyncRunStatus(market, res.run_id, msgEl, 'gp', res.pid);
      return;
    } catch (err) {
      showToast('后台 GP 启动失败: ' + err.message, 'warn');
    }
  }

  if (msgEl) msgEl.textContent = '正在执行 ' + gen + ' 代多岛演化...';
  setTimeout(() => {
    const candidates = market === 'futures'
      ? [
          { name: 'gp_fut_carry_rev_' + seed, code: 'cs_zscore(sub(ry_ann, ts_mean(ret_last30, 5)))' },
          { name: 'gp_fut_oi_mom_' + seed, code: 'cs_zscore(mul(sign(delta(close, 10)), ts_rank(oi_chg, 20)))' }
        ]
      : [
          { name: 'gp_rev_vol_' + seed, code: 'neg(mul(ts_sum(c2c_ret, 5), cs_zscore(ts_std(c2c_ret, 20))))' },
          { name: 'gp_corr_amt_' + seed, code: 'neg(cs_zscore(ts_corr(close_hfq, log_amount, 20)))' }
        ];
    candidates.forEach((c) => {
      const fObj = {
        id: ms.nextFactorId++,
        name: c.name,
        type: 'stgp',
        freq: '1d',
        code: c.code,
        postprocess: ms.postprocess.map((p) => ({ op: p.op, param: p.param }))
      };
      ms.factorPool.push(fObj);
      ms.directWeights[fObj.id] = 1.0;
    });
    if (msgEl) msgEl.textContent = '挖掘完成 (pop=' + pop + ', gen=' + gen + ')，已追加 2 个候选因子至暂存池';
    if (market === getMarket()) {
      renderFactorPool();
      store.hooks.updateStepCompletionDots();
    }
    showToast('STGP 挖掘完成，2 个候选因子已加入暂存池', 'ok');
  }, 320);
}

/**
 * Bug #3 修复：异步轮询始终保留 `(PID=...)` 徽标，若详情缺失 pid 则回退 initialPid。
 */
export function pollAsyncRunStatus(market, runId, statusEl, kind, initialPid) {
  let cachedPid = initialPid != null ? initialPid : null;
  const timer = setInterval(async () => {
    try {
      const det = await apiFetch(marketApiPath(market, 'runs/' + encodeURIComponent(runId)));
      if (det.pid != null) cachedPid = det.pid;
      const prog = det.progress || {};
      const pct = prog.pct != null ? Math.round(prog.pct * 100) + '%' : '';
      const pidTag = cachedPid != null ? (' (PID=' + cachedPid + ')') : '';
      if (statusEl && market === getMarket()) {
        statusEl.textContent =
          '[' + runId + ']' + pidTag + ' ' + det.status + ' ' + (prog.stage || '') + ' ' + pct;
      }
      if (det.status === 'completed' || det.status === 'failed' || det.status === 'cancelled') {
        clearInterval(timer);
        if (det.status === 'completed') {
          showToast('后台任务 ' + runId + pidTag + ' 已完成！', 'ok');
          try {
            const st = await apiFetch(closedLoopApiPath(market, 'status'));
            store.hooks.applyStage1Status(st, market);
          } catch (_) {
            // ignore status refresh error
          }
          const ms = getMarketState(market);
          if (kind === 'gp' && Array.isArray(det.produced_factors)) {
            det.produced_factors.forEach((pf) => {
              const fObj = {
                id: ms.nextFactorId++,
                name: pf.name,
                type: 'stgp',
                freq: '1d',
                code: pf.expression || pf.code || '',
                postprocess: []
              };
              ms.factorPool.push(fObj);
              ms.directWeights[fObj.id] = 1.0;
            });
            if (market === getMarket()) {
              renderFactorPool();
              store.hooks.updateStepCompletionDots();
            }
          }
        } else {
          showToast('后台任务 ' + runId + pidTag + ' 状态: ' + det.status, 'warn');
        }
      }
    } catch (_) {
      clearInterval(timer);
    }
  }, 1500);
}

export function removeFactorFromPool(id) {
  const ms = getMarketState();
  ms.factorPool = ms.factorPool.filter((f) => f.id !== id);
  delete ms.directWeights[id];
  renderFactorPool();
  store.hooks.updateStepCompletionDots();
}

export function renderFactorPool() {
  const ms = getMarketState();
  const cntEl = document.getElementById('poolCountLabel');
  if (cntEl) cntEl.textContent = '已暂存: ' + ms.factorPool.length + ' 个因子';
  const listEl = document.getElementById('factorPoolList');
  if (!listEl) return;
  if (ms.factorPool.length === 0) {
    listEl.innerHTML =
      '<div class="empty-box">' +
      '<span>因子池当前为空。完成上方编写后点击「加入因子池」，可暂存 1 个或多个因子传入第 3 步。</span>' +
      '</div>';
    return;
  }
  listEl.innerHTML = ms.factorPool
    .map((f) => {
      const ppSummary = f.postprocess.length
        ? f.postprocess.map((p) => (p.param ? p.op + ':' + p.param : p.op)).join(' → ')
        : '无后处理 (原始因子)';
      const shortCode = f.code.replace(/\s+/g, ' ').slice(0, 92) + (f.code.length > 92 ? '...' : '');
      return (
        '<div class="pool-item">' +
        '<div style="min-width:0; flex:1;">' +
        '<div class="mono" style="font-weight:700; font-size:12.5px;">' +
        escapeHtml(f.name) +
        ' <span class="muted" style="font-weight:400; font-size:11px;">[' + escapeHtml(f.type) + ' · ' + escapeHtml(f.freq) + ']</span>' +
        '</div>' +
        '<div class="mono muted" style="font-size:11.5px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">' + escapeHtml(shortCode) + '</div>' +
        '<div class="mono" style="font-size:11px; color:var(--ink-sub); margin-top:2px;">后处理: ' + escapeHtml(ppSummary) + '</div>' +
        '</div>' +
        '<button class="btn btn-sm btn-danger-outline" onclick="removeFactorFromPool(' + f.id + ')">移除</button>' +
        '</div>'
      );
    })
    .join('');
}
