/**
 * Stage 6: Returns & Adjustment — 双市场绩效监控、14因子/Barra 归因与迭代历史 (closed_loop/stage6_returns.js)
 */

import {
  renderBarraStyleSvg,
  renderCostSvg,
  renderEquitySvg,
  renderFuturesFactorAttrSvg,
  renderLeverageMarginSvg,
  renderQuantileSvg
} from './charts.js';
import {
  escapeHtml,
  formatPct,
  getMarket,
  getMarketState,
  showToast,
  store
} from './state.js';

function renderDelta(elId, diff, suffix, higherIsBetter, base, decimals) {
  const el = document.getElementById(elId);
  if (!el) return;
  if (diff == null || !base) {
    el.textContent = '';
    el.className = 'kpi-delta';
    return;
  }
  const dec = decimals != null ? decimals : 2;
  const sign = diff > 0 ? '+' : '';
  const isGood = higherIsBetter ? diff >= 0 : diff <= 0;
  el.textContent = sign + diff.toFixed(dec) + suffix + ' vs Run #' + base.id;
  el.className = 'kpi-delta ' + (isGood ? 'delta-pos' : 'delta-neg');
}

function renderYearlyTable(cur, market) {
  const tbody = document.getElementById('yearlyTableBody');
  if (!tbody) return;
  const rows = cur.yearlyStats || [];
  const badgeEl = document.getElementById('bridgeAuditSummaryBadge');
  if (badgeEl) {
    if (market === 'futures') {
      const es = cur.execStats || {};
      badgeEl.textContent =
        '时钟: ' + (cur.execClock || 'day_open_30m') + ' · 成交 ' + (es.totalTrades || 0) + ' 笔 · 换月 ' + (es.totalRolls || 0) + ' 次';
    } else if (cur.bridgeAudit) {
      const ba = cur.bridgeAudit;
      badgeEl.textContent =
        'SignalBridge: ' + ba.date_overlap_count + '日 × ' + ba.symbol_match_count + '股 (' + (ba.symbol_match_ratio * 100).toFixed(1) + '% 映射)';
    } else {
      badgeEl.textContent = '';
    }
  }

  if (rows.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted">暂无分年度统计</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map(
      (r) =>
        '<tr>' +
        '<td><strong>' + escapeHtml(r.year) + '</strong> <span class="muted">(' + r.days + 'd)</span></td>' +
        '<td style="color:' + (r.total_return >= 0 ? 'var(--accent-red)' : 'var(--ok-green)') + ';">' + formatPct(r.total_return, true) + '</td>' +
        '<td>' + formatPct(r.bench_return, true) + '</td>' +
        '<td style="font-weight:700;color:' + (r.excess_return >= 0 ? 'var(--accent-red)' : 'var(--ok-green)') + ';">' + formatPct(r.excess_return, true) + '</td>' +
        '<td>' + Number(r.sharpe || 0).toFixed(2) + '</td>' +
        '<td>' + formatPct(r.max_dd, false) + '</td>' +
        '<td>' + formatPct(r.daily_turnover, false) + '</td>' +
        '</tr>'
    )
    .join('');
}

function renderFuturesSymbolContrib(cur, market) {
  const card = document.getElementById('futSymbolContribCard');
  if (!card) return;
  if (market !== 'futures') {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');

  const topBody = document.getElementById('futTopSymbolsBody');
  const botBody = document.getElementById('futBottomSymbolsBody');
  const blkWrap = document.getElementById('futBlockedChips');
  const topList = cur.topSymbols || [];
  const botList = cur.bottomSymbols || [];

  const renderRows = (arr) => {
    if (!arr.length) return '<tr><td colspan="2" class="muted">暂无品种贡献数据</td></tr>';
    return arr
      .map((item) => {
        const val = Number(item.contribution) || 0;
        const color = val >= 0 ? 'var(--accent-red)' : 'var(--ok-green)';
        return (
          '<tr>' +
          '<td><strong>' + escapeHtml(item.symbol) + '</strong></td>' +
          '<td style="color:' + color + ';">' + formatPct(val, true) + '</td>' +
          '</tr>'
        );
      })
      .join('');
  };

  if (topBody) topBody.innerHTML = renderRows(topList);
  if (botBody) botBody.innerHTML = renderRows(botList);

  if (blkWrap) {
    const es = cur.execStats || {};
    blkWrap.innerHTML =
      '<span class="blocked-chip">总成交: <strong>' + (es.totalTrades || 0) + '</strong></span>' +
      '<span class="blocked-chip">换月次: <strong>' + (es.totalRolls || 0) + '</strong></span>' +
      '<span class="blocked-chip">涨停买阻断: <strong>' + (es.blockedLimitUp || 0) + '</strong></span>' +
      '<span class="blocked-chip">跌停卖阻断: <strong>' + (es.blockedLimitDown || 0) + '</strong></span>' +
      '<span class="blocked-chip">单边市阻断: <strong>' + (es.blockedUnilateral || 0) + '</strong></span>' +
      '<span class="blocked-chip">无成交阻断: <strong>' + (es.blockedNoVolume || 0) + '</strong></span>' +
      '<span class="blocked-chip">换月延迟阻断: <strong>' + (es.blockedRoll || 0) + '</strong></span>' +
      '<span class="blocked-chip">强平去杠杆日: <strong>' + (es.forcedDeleverageDays || 0) + '</strong></span>';
  }
}

function renderHistoryTable(ms) {
  const tbody = document.getElementById('historyTableBody');
  if (!tbody) return;
  tbody.innerHTML = ms.runs
    .slice()
    .reverse()
    .map((r) => {
      const isCur = r.id === ms.currentRunId;
      const isBase = r.id === ms.baselineRunId;
      return (
        '<tr style="' + (isCur ? 'background:var(--bg-muted);font-weight:600;' : '') + '">' +
        '<td>Run #' + r.id + (isCur ? ' <span style="color:var(--accent-red);">[当前]</span>' : '') + (isBase ? ' <span style="color:var(--ok-green);">[基线]</span>' : '') + '</td>' +
        '<td style="font-family:var(--font-sans); max-width:210px; overflow:hidden; text-overflow:ellipsis;">' + escapeHtml(r.signalSummary) + '</td>' +
        '<td>' + escapeHtml(r.posSummary) + '</td>' +
        '<td>' + escapeHtml(r.feeSummary) + '</td>' +
        '<td style="color:' + (r.annReturn >= 0 ? 'var(--accent-red)' : 'var(--ok-green)') + ';">' + formatPct(r.annReturn, true) + '</td>' +
        '<td>' + Number(r.sharpe || 0).toFixed(2) + '</td>' +
        '<td>' + formatPct(r.maxDD, false) + '</td>' +
        '<td>' + formatPct(r.dailyTurnover, false) + '</td>' +
        '<td>' +
        '<div class="row-inline" style="gap:5px;">' +
        '<button class="btn btn-sm" onclick="selectRunView(' + r.id + ')">查看</button>' +
        '<button class="btn btn-sm" onclick="pinBaseline(' + r.id + ')">设为基线</button>' +
        '<button class="btn btn-sm" onclick="openYamlModal(' + r.id + ')">导出配置/策略</button>' +
        '</div>' +
        '</td>' +
        '</tr>'
      );
    })
    .join('');
}

export function renderReturnsView() {
  const market = getMarket();
  const ms = getMarketState(market);
  const emptyEl = document.getElementById('returnsEmptyState');
  const dashEl = document.getElementById('returnsDashboard');
  if (!emptyEl || !dashEl) return;

  if (ms.runs.length === 0) {
    emptyEl.classList.remove('hidden');
    dashEl.classList.add('hidden');
    return;
  }
  emptyEl.classList.add('hidden');
  dashEl.classList.remove('hidden');

  const cur = ms.runs.find((r) => r.id === ms.currentRunId) || ms.runs[ms.runs.length - 1];
  const base = (ms.baselineRunId != null && ms.baselineRunId !== cur.id)
    ? ms.runs.find((r) => r.id === ms.baselineRunId)
    : null;

  document.getElementById('adjCurrentRunLabel').textContent = 'Run #' + cur.id;
  document.getElementById('adjBaselineLabel').textContent = base ? ('vs 基线 Run #' + base.id) : '(无对比基线)';
  document.getElementById('legendBaseline').classList.toggle('hidden', !base);

  const benchLegend = document.getElementById('legendBenchText');
  if (benchLegend) {
    benchLegend.textContent = market === 'futures' ? '等权商品指数' : '基准指数';
  }

  const repBtn = document.getElementById('btnOpenReportHtml');
  const csvBtn = document.getElementById('btnDownloadCsv');
  if (repBtn && cur.reportUrl) {
    repBtn.href = store.apiBase + cur.reportUrl;
    repBtn.classList.remove('hidden');
  }
  if (csvBtn && cur.csvUrl) {
    csvBtn.href = store.apiBase + cur.csvUrl;
    csvBtn.setAttribute('download', (cur.run_folder || ('run_' + cur.id)) + '_daily_equity.csv');
    csvBtn.classList.remove('hidden');
  }

  // KPI cards
  document.getElementById('kpiAnnRet').textContent = formatPct(cur.annReturn, true);
  document.getElementById('kpiSharpe').textContent = Number(cur.sharpe || 0).toFixed(2);
  document.getElementById('kpiMaxDD').textContent = formatPct(cur.maxDD, false);
  document.getElementById('kpiTurnover').textContent = formatPct(cur.dailyTurnover, false);
  const idioTxt = cur.idioRankIC != null ? (' / ' + Number(cur.idioRankIC).toFixed(3)) : '';
  document.getElementById('kpiRankIC').textContent = Number(cur.rankIC || 0).toFixed(4) + idioTxt;

  const kpi6Lbl = document.getElementById('kpi6Label');
  const kpi6Val = document.getElementById('kpiCostDrag');
  const chart3Title = document.getElementById('chart3Title');
  const chart4Title = document.getElementById('chart4Title');

  if (market === 'futures') {
    if (kpi6Lbl) kpi6Lbl.textContent = '保证金率 / 平均杠杆';
    if (kpi6Val) {
      kpi6Val.textContent =
        ((Number(cur.avgMarginUtil) || 0) * 100).toFixed(1) + '% / ' + Number(cur.avgLeverage || 0).toFixed(2) + 'x';
    }
    if (chart3Title) chart3Title.textContent = '保证金占用率与多空名义杠杆';
    if (chart4Title) chart4Title.textContent = '期货 14 因子收益归因 (市场 + 6 风格 + 7 板块)';
  } else {
    if (kpi6Lbl) kpi6Lbl.textContent = '年化交易成本拖累';
    if (kpi6Val) kpi6Val.textContent = '-' + formatPct(cur.costDrag || 0, false);
    if (chart3Title) chart3Title.textContent = '五分位分层年化收益 (G1–G5)';
    if (chart4Title) chart4Title.textContent = 'Barra CNE5 10 维风格平均暴露监控';
  }

  renderDelta('deltaAnnRet', base ? (cur.annReturn - base.annReturn) * 100 : null, '%', true, base);
  renderDelta('deltaSharpe', base ? (cur.sharpe - base.sharpe) : null, '', true, base);
  renderDelta('deltaMaxDD', base ? (cur.maxDD - base.maxDD) * 100 : null, '%', true, base);
  renderDelta('deltaTurnover', base ? (cur.dailyTurnover - base.dailyTurnover) * 100 : null, '%', false, base);
  renderDelta('deltaRankIC', base ? (cur.rankIC - base.rankIC) : null, '', true, base, 4);

  if (market === 'futures') {
    if (base) {
      renderDelta('deltaCostDrag', ((cur.avgMarginUtil || 0) - (base.avgMarginUtil || 0)) * 100, '%', false, base);
    } else {
      const d6 = document.getElementById('deltaCostDrag');
      if (d6) {
        d6.className = 'kpi-delta muted';
        d6.textContent = 'Sortino ' + Number(cur.sortino || 0).toFixed(2) + ' · Calmar ' + Number(cur.calmar || 0).toFixed(2);
      }
    }
  } else {
    renderDelta('deltaCostDrag', base ? ((cur.costDrag || 0) - (base.costDrag || 0)) * 100 : null, '%', false, base);
  }

  renderEquitySvg(cur, base);
  renderCostSvg(cur, market);
  if (market === 'futures') {
    renderLeverageMarginSvg(cur);
    renderFuturesFactorAttrSvg(cur);
  } else {
    renderQuantileSvg(cur);
    renderBarraStyleSvg(cur);
  }
  renderYearlyTable(cur, market);
  renderFuturesSymbolContrib(cur, market);
  renderHistoryTable(ms);
}

export function selectRunView(id) {
  const ms = getMarketState();
  ms.currentRunId = id;
  renderReturnsView();
}

export function pinBaseline(id) {
  const ms = getMarketState();
  ms.baselineRunId = id;
  store.hooks.updateTuningBanner();
  renderReturnsView();
  showToast('已将 Run #' + id + ' 设为对比基线', 'ok');
}
