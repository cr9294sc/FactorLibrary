/**
 * 双市场原生 SVG 图表渲染组件 (closed_loop/charts.js)
 */

import { BARRA_STYLES } from './market_schema.js';
import { escapeHtml } from './state.js';

export function renderProbeHistogramSvg(quantileHist, covPct, msTxt) {
  if (!Array.isArray(quantileHist) || quantileHist.length === 0) return '';
  const counts = quantileHist.map((b) => Number((b && b.count != null ? b.count : b)) || 0);
  const maxC = Math.max(1, ...counts);
  const W = 420;
  const H = 56;
  const bw = W / counts.length;
  const bars = counts
    .map((c, i) => {
      const bh = Math.max(2, (c / maxC) * (H - 12));
      return (
        '<rect x="' +
        (i * bw + 1).toFixed(1) +
        '" y="' +
        (H - bh - 2).toFixed(1) +
        '" width="' +
        Math.max(2, bw - 2).toFixed(1) +
        '" height="' +
        bh.toFixed(1) +
        '" fill="#1C2B45" opacity="0.82"/>'
      );
    })
    .join('');
  return (
    '<div style="margin-top:10px; padding-top:8px; border-top:var(--border-soft);">' +
    '<div class="row-between mono" style="font-size:11px; margin-bottom:4px;">' +
    '<span class="muted">截面因子值 20 分箱分布直方图 (Quantile Histogram)</span>' +
    '<span>有效覆盖率: <strong>' +
    covPct +
    '</strong> · 耗时: <strong>' +
    msTxt +
    '</strong></span>' +
    '</div>' +
    '<svg width="100%" viewBox="0 0 420 56" style="display:block; background:var(--bg-canvas); border:var(--border-soft);">' +
    bars +
    '</svg>' +
    '</div>'
  );
}

export function renderMiniQuantileSvg(quantiles) {
  if (!Array.isArray(quantiles) || quantiles.length === 0) return '';
  const labels = ['G1', 'G2', 'G3', 'G4', 'G5'];
  const W = 280;
  const H = 64;
  const padT = 12;
  const padB = 16;
  const padL = 8;
  const padR = 8;
  const maxAbs = Math.max(0.02, ...quantiles.map((v) => Math.abs(Number(v) || 0))) * 1.2;
  const zeroY = padT + (H - padT - padB) * 0.56;
  const scale = ((H - padT - padB) * 0.48) / maxAbs;
  const colW = (W - padL - padR) / quantiles.length;

  let html =
    '<line x1="' +
    padL +
    '" y1="' +
    zeroY.toFixed(1) +
    '" x2="' +
    (W - padR) +
    '" y2="' +
    zeroY.toFixed(1) +
    '" stroke="#1C2B45" stroke-width="0.9"/>';
  quantiles.forEach((rawV, i) => {
    const v = Number(rawV) || 0;
    const bw = colW * 0.56;
    const x = padL + i * colW + (colW - bw) / 2;
    const h = Math.max(1.5, Math.abs(v) * scale);
    const y = v >= 0 ? zeroY - h : zeroY;
    const fill = i === quantiles.length - 1 ? '#C83E2B' : v >= 0 ? '#1C2B45' : '#8490A3';
    const txt = (v > 0 ? '+' : '') + (v * 100).toFixed(1) + '%';
    const txtY = v >= 0 ? y - 2 : y + h + 8;
    html +=
      '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + fill + '"/>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + txtY.toFixed(1) + '" text-anchor="middle" font-family="monospace" font-size="8.5" fill="#1C2B45">' + txt + '</text>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (H - 3) + '" text-anchor="middle" font-family="monospace" font-size="8.5" fill="#546278">' + (labels[i] || ('G' + (i + 1))) + '</text>';
  });
  return '<svg width="100%" viewBox="0 0 280 64" style="display:block; max-width:340px; background:var(--bg-card); border:var(--border-soft);">' + html + '</svg>';
}

export function renderEquitySvg(cur, base) {
  const svg = document.getElementById('equitySvg');
  const tooltip = document.getElementById('equityTooltip');
  const wrap = document.getElementById('equityChartWrap');
  if (!svg || !tooltip || !wrap) return;

  const W = 700;
  const H = 310;
  const padL = 48;
  const padR = 16;
  const eqTop = 14;
  const eqBot = 205;
  const ddTop = 228;
  const ddBot = 286;
  const plotW = W - padL - padR;

  const navArr = (cur.series && cur.series.nav && cur.series.nav.length) ? cur.series.nav : [1.0, 1.0];
  const benchArr = (cur.series && cur.series.bench && cur.series.bench.length === navArr.length)
    ? cur.series.bench
    : navArr.map(() => 1.0);
  const ddArr = (cur.series && cur.series.dd && cur.series.dd.length === navArr.length)
    ? cur.series.dd
    : navArr.map(() => 0.0);
  const baseNav = (base && base.series && base.series.nav && base.series.nav.length === navArr.length)
    ? base.series.nav
    : null;

  const allNav = navArr.concat(benchArr, baseNav || []);
  const minY = Math.min.apply(null, allNav) * 0.98;
  const maxY = Math.max.apply(null, allNav) * 1.02;
  const n = Math.max(2, navArr.length);

  const xOf = (i) => padL + (i / (n - 1)) * plotW;
  const yEq = (v) => eqBot - ((v - minY) / Math.max(0.005, maxY - minY)) * (eqBot - eqTop);

  const minDd = Math.min(-0.03, Math.min.apply(null, ddArr) * 1.15);
  const yDd = (v) => ddTop + (v / minDd) * (ddBot - ddTop);

  const linePath = (arr, yFn) =>
    arr.map((v, i) => (i === 0 ? 'M' : 'L') + xOf(i).toFixed(1) + ' ' + yFn(v).toFixed(1)).join(' ');

  let gridHtml = '';
  for (let g = 0; g <= 4; g++) {
    const val = minY + (maxY - minY) * (g / 4);
    const y = yEq(val).toFixed(1);
    gridHtml +=
      '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" stroke="#DFD8C8" stroke-width="1" stroke-dasharray="2 2"/>' +
      '<text x="' + (padL - 6) + '" y="' + (+y + 3) + '" text-anchor="end" font-family="monospace" font-size="10" fill="#546278">' + val.toFixed(2) + '</text>';
  }

  let xTicksHtml = '';
  [0, Math.floor(n * 0.25), Math.floor(n * 0.5), Math.floor(n * 0.75), n - 1].forEach((idx) => {
    const lbl = (cur.series && cur.series.labels && cur.series.labels[idx]) ? cur.series.labels[idx] : '';
    xTicksHtml +=
      '<text x="' + xOf(idx).toFixed(1) + '" y="' + (H - 4) + '" text-anchor="middle" font-family="monospace" font-size="10" fill="#546278">' +
      escapeHtml(lbl) +
      '</text>';
  });

  const ddArea =
    'M' + xOf(0).toFixed(1) + ' ' + ddTop + ' ' +
    ddArr.map((v, i) => 'L' + xOf(i).toFixed(1) + ' ' + yDd(v).toFixed(1)).join(' ') +
    ' L' + xOf(n - 1).toFixed(1) + ' ' + ddTop + ' Z';

  const basePathHtml = baseNav
    ? '<path d="' + linePath(baseNav, yEq) + '" fill="none" stroke="#1C2B45" stroke-width="1.5" stroke-dasharray="4 3"/>'
    : '';

  svg.innerHTML =
    gridHtml +
    '<line x1="' + padL + '" y1="' + eqBot + '" x2="' + (W - padR) + '" y2="' + eqBot + '" stroke="#1C2B45" stroke-width="1"/>' +
    '<path d="' + linePath(benchArr, yEq) + '" fill="none" stroke="#8490A3" stroke-width="1.4"/>' +
    basePathHtml +
    '<path d="' + linePath(navArr, yEq) + '" fill="none" stroke="#C83E2B" stroke-width="2"/>' +
    '<line x1="' + padL + '" y1="' + ddTop + '" x2="' + (W - padR) + '" y2="' + ddTop + '" stroke="#1C2B45" stroke-width="1"/>' +
    '<text x="' + (padL - 6) + '" y="' + (ddTop + 4) + '" text-anchor="end" font-family="monospace" font-size="9.5" fill="#546278">0%</text>' +
    '<text x="' + (padL - 6) + '" y="' + (ddBot + 2) + '" text-anchor="end" font-family="monospace" font-size="9.5" fill="#C83E2B">' + (minDd * 100).toFixed(1) + '%</text>' +
    '<path d="' + ddArea + '" fill="#C83E2B" fill-opacity="0.18" stroke="#C83E2B" stroke-width="1"/>' +
    xTicksHtml +
    '<line id="eqHoverLine" x1="0" y1="' + eqTop + '" x2="0" y2="' + ddBot + '" stroke="#1C2B45" stroke-width="1" stroke-dasharray="2 2" style="display:none;"/>' +
    '<circle id="eqHoverDot" cx="0" cy="0" r="3.5" fill="#C83E2B" stroke="#FBF9F4" stroke-width="1" style="display:none;"/>' +
    '<rect id="eqOverlay" x="' + padL + '" y="' + eqTop + '" width="' + plotW + '" height="' + (ddBot - eqTop) + '" fill="transparent" style="cursor:crosshair;"/>';

  const overlay = svg.getElementById('eqOverlay');
  const hLine = svg.getElementById('eqHoverLine');
  const hDot = svg.getElementById('eqHoverDot');
  if (!overlay) return;

  overlay.addEventListener('mousemove', (e) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
    const idx = Math.max(0, Math.min(n - 1, Math.round(((relX - padL) / plotW) * (n - 1))));
    const cx = xOf(idx);
    const cy = yEq(navArr[idx]);

    hLine.setAttribute('x1', cx);
    hLine.setAttribute('x2', cx);
    hLine.style.display = 'block';
    hDot.setAttribute('cx', cx);
    hDot.setAttribute('cy', cy);
    hDot.style.display = 'block';

    const baseTxt = baseNav ? ('<br/>基线: ' + baseNav[idx].toFixed(4)) : '';
    const labels = (cur.series && cur.series.labels) || [];
    tooltip.innerHTML =
      escapeHtml(labels[idx] || '') +
      '<br/>净值: ' + Number(navArr[idx] || 0).toFixed(4) +
      baseTxt +
      '<br/>基准: ' + Number(benchArr[idx] || 0).toFixed(4) +
      '<br/>回撤: ' + (Number(ddArr[idx] || 0) * 100).toFixed(2) + '%';
    tooltip.style.display = 'block';
    const wrapRect = wrap.getBoundingClientRect();
    const leftPx = Math.min(wrapRect.width - 145, Math.max(8, e.clientX - wrapRect.left + 12));
    tooltip.style.left = leftPx + 'px';
    tooltip.style.top = '10px';
  });

  overlay.addEventListener('mouseleave', () => {
    hLine.style.display = 'none';
    hDot.style.display = 'none';
    tooltip.style.display = 'none';
  });
}

export function renderCostSvg(cur, market) {
  const svg = document.getElementById('costSvg');
  if (!svg) return;

  let items;
  if (market === 'futures') {
    const attrSum = (cur.attribution && cur.attribution.summary) || {};
    items = [
      { label: '毛收益', val: Number(attrSum.ann_gross || cur.grossReturn || 0), color: '#1C2B45' },
      { label: '特质Alpha', val: Number(attrSum.ann_idio_alpha || 0), color: '#2A4B7C' },
      { label: '手续费', val: -Number(attrSum.ann_fee_drag || 0), color: '#C83E2B' },
      { label: '滑点', val: -Number(attrSum.ann_slippage_drag || 0), color: '#A65E14' },
      { label: '换月费', val: -Number(attrSum.ann_roll_cost_drag || 0), color: '#8490A3' },
      { label: '净收益', val: Number(attrSum.ann_net != null ? attrSum.ann_net : (cur.annReturn || 0)), color: '#206A46' }
    ];
  } else {
    const c = cur.costParts || { gross: 0, comm: 0, stamp: 0, slip: 0, net: 0 };
    const isFlat = (c.feeMode || cur.feeMode) === 'flat';
    items = isFlat
      ? [
          { label: '毛收益', val: Number(c.gross) || 0, color: '#1C2B45' },
          { label: '单边Flat费', val: -(Number(c.comm) || 0), color: '#C83E2B' },
          { label: '印花(含)', val: -(Number(c.stamp) || 0), color: '#A65E14' },
          { label: '滑点/摩擦', val: -(Number(c.slip) || 0), color: '#8490A3' },
          { label: '净收益', val: Number(c.net) || 0, color: '#206A46' }
        ]
      : [
          { label: '毛收益', val: Number(c.gross) || 0, color: '#1C2B45' },
          { label: '佣金/过户', val: -(Number(c.comm) || 0), color: '#C83E2B' },
          { label: '印花税', val: -(Number(c.stamp) || 0), color: '#A65E14' },
          { label: '滑点/摩擦', val: -(Number(c.slip) || 0), color: '#8490A3' },
          { label: '净收益', val: Number(c.net) || 0, color: '#206A46' }
        ];
  }

  const W = 360;
  const H = 135;
  const padT = 18;
  const padB = 22;
  const padL = 8;
  const padR = 8;
  const maxAbs = Math.max(0.05, ...items.map((d) => Math.abs(d.val))) * 1.25;
  const zeroY = padT + (H - padT - padB) * 0.62;
  const scale = ((H - padT - padB) * 0.55) / maxAbs;
  const colW = (W - padL - padR) / items.length;

  let html =
    '<line x1="' + padL + '" y1="' + zeroY.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + zeroY.toFixed(1) + '" stroke="#1C2B45" stroke-width="1"/>';
  items.forEach((d, i) => {
    const bw = colW * 0.56;
    const x = padL + i * colW + (colW - bw) / 2;
    const h = Math.max(2, Math.abs(d.val) * scale);
    const y = d.val >= 0 ? zeroY - h : zeroY;
    const txtY = d.val >= 0 ? y - 4 : y + h + 10;
    const txt = (d.val > 0 ? '+' : '') + (d.val * 100).toFixed(1) + '%';
    html +=
      '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + d.color + '"/>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + txtY.toFixed(1) + '" text-anchor="middle" font-family="monospace" font-size="9" font-weight="600" fill="#1C2B45">' + txt + '</text>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (H - 5) + '" text-anchor="middle" font-size="9.5" fill="#546278">' + escapeHtml(d.label) + '</text>';
  });
  svg.innerHTML = html;
}

export function renderQuantileSvg(cur) {
  const svg = document.getElementById('quantileSvg');
  if (!svg) return;
  const labels = ['G1 (Low)', 'G2', 'G3', 'G4', 'G5 (High)'];
  const vals = cur.quantiles || [0, 0, 0, 0, 0];
  const W = 360;
  const H = 135;
  const padT = 18;
  const padB = 22;
  const padL = 12;
  const padR = 12;
  const maxAbs = Math.max(0.05, ...vals.map((v) => Math.abs(v))) * 1.25;
  const zeroY = padT + (H - padT - padB) * 0.56;
  const scale = ((H - padT - padB) * 0.5) / maxAbs;
  const colW = (W - padL - padR) / vals.length;

  let html =
    '<line x1="' + padL + '" y1="' + zeroY.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + zeroY.toFixed(1) + '" stroke="#1C2B45" stroke-width="1"/>';
  vals.forEach((v, i) => {
    const bw = colW * 0.55;
    const x = padL + i * colW + (colW - bw) / 2;
    const h = Math.max(2, Math.abs(v) * scale);
    const y = v >= 0 ? zeroY - h : zeroY;
    const txtY = v >= 0 ? y - 4 : y + h + 10;
    const fill = i === 4 ? '#C83E2B' : v >= 0 ? '#1C2B45' : '#8490A3';
    const txt = (v > 0 ? '+' : '') + (v * 100).toFixed(1) + '%';
    html +=
      '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + fill + '"/>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + txtY.toFixed(1) + '" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="600" fill="#1C2B45">' + txt + '</text>' +
      '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (H - 5) + '" text-anchor="middle" font-family="monospace" font-size="10" fill="#1C2B45">' + labels[i] + '</text>';
  });
  svg.innerHTML = html;
}

export function renderLeverageMarginSvg(cur) {
  const svg = document.getElementById('quantileSvg');
  if (!svg) return;
  const s = cur.series || {};
  const gross = (s.gross_leverage && s.gross_leverage.length) ? s.gross_leverage : [0, 0];
  const margin = (s.margin_util && s.margin_util.length === gross.length) ? s.margin_util : gross.map(() => 0);
  const net = (s.net_exposure && s.net_exposure.length === gross.length) ? s.net_exposure : gross.map(() => 0);

  const W = 360;
  const H = 135;
  const padL = 34;
  const padR = 10;
  const padT = 16;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allV = gross.concat(margin, net, [0]);
  const minV = Math.min(-0.2, Math.min.apply(null, allV) * 1.1);
  const maxV = Math.max(0.5, Math.max.apply(null, allV) * 1.12);
  const n = Math.max(2, gross.length);

  const xOf = (i) => padL + (i / (n - 1)) * plotW;
  const yOf = (v) => padT + plotH - ((v - minV) / Math.max(0.1, maxV - minV)) * plotH;
  const line = (arr) => arr.map((v, i) => (i === 0 ? 'M' : 'L') + xOf(i).toFixed(1) + ' ' + yOf(v).toFixed(1)).join(' ');

  const zeroY = yOf(0).toFixed(1);
  svg.innerHTML =
    '<line x1="' + padL + '" y1="' + zeroY + '" x2="' + (W - padR) + '" y2="' + zeroY + '" stroke="#1C2B45" stroke-width="0.9"/>' +
    '<text x="' + (padL - 4) + '" y="' + (padT + 6) + '" text-anchor="end" font-family="monospace" font-size="8.5" fill="#546278">' + maxV.toFixed(1) + 'x</text>' +
    '<text x="' + (padL - 4) + '" y="' + (+zeroY + 3) + '" text-anchor="end" font-family="monospace" font-size="8.5" fill="#546278">0</text>' +
    '<path d="' + line(gross) + '" fill="none" stroke="#1C2B45" stroke-width="1.6"/>' +
    '<path d="' + line(margin) + '" fill="none" stroke="#C83E2B" stroke-width="1.4"/>' +
    '<path d="' + line(net) + '" fill="none" stroke="#206A46" stroke-width="1.2" stroke-dasharray="3 2"/>' +
    '<text x="' + padL + '" y="' + (H - 5) + '" font-family="monospace" font-size="9" fill="#1C2B45">■ 总杠杆</text>' +
    '<text x="' + (padL + 72) + '" y="' + (H - 5) + '" font-family="monospace" font-size="9" fill="#C83E2B">■ 保证金率</text>' +
    '<text x="' + (padL + 150) + '" y="' + (H - 5) + '" font-family="monospace" font-size="9" fill="#206A46">--- 净敞口</text>';
}

export function renderBarraStyleSvg(cur) {
  const svg = document.getElementById('barraStyleSvg');
  if (!svg) return;
  const styles = cur.barraStyles || BARRA_STYLES.map((s) => ({ factor: s, exposure: 0, bound: null }));
  const W = 520;
  const H = 190;
  const padL = 82;
  const padR = 64;
  const padT = 8;
  const padB = 8;
  const plotW = W - padL - padR;
  const midX = padL + plotW / 2;
  const maxExp = Math.max(0.25, ...styles.map((s) => Math.max(Math.abs(s.exposure || 0), s.bound || 0))) * 1.15;
  const rowH = (H - padT - padB) / Math.max(1, styles.length);

  let html =
    '<line x1="' + midX.toFixed(1) + '" y1="' + padT + '" x2="' + midX.toFixed(1) + '" y2="' + (H - padB) + '" stroke="#1C2B45" stroke-width="1"/>';
  styles.forEach((s, i) => {
    const yCenter = padT + i * rowH + rowH / 2;
    const val = Number(s.exposure) || 0;
    const barW = Math.max(1.5, (Math.abs(val) / maxExp) * (plotW / 2));
    const x = val >= 0 ? midX : midX - barW;
    const color = Math.abs(val) > 0.2 ? '#C83E2B' : '#1C2B45';
    const valTxt = (val >= 0 ? '+' : '') + val.toFixed(3) + (s.bound != null ? ' (±' + s.bound + ')' : '');
    html +=
      '<text x="' + (padL - 8) + '" y="' + (yCenter + 3.5).toFixed(1) + '" text-anchor="end" font-family="monospace" font-size="10.5" font-weight="600" fill="#1C2B45">' + escapeHtml(s.factor) + '</text>' +
      '<rect x="' + x.toFixed(1) + '" y="' + (yCenter - 4.5).toFixed(1) + '" width="' + barW.toFixed(1) + '" height="9" fill="' + color + '"/>' +
      '<text x="' + (W - padR + 6) + '" y="' + (yCenter + 3.5).toFixed(1) + '" text-anchor="start" font-family="monospace" font-size="10" fill="#546278">' + valTxt + '</text>';
  });
  svg.innerHTML = html;
}

export function renderFuturesFactorAttrSvg(cur) {
  const svg = document.getElementById('barraStyleSvg');
  if (!svg) return;
  const factors = (cur.attribution && Array.isArray(cur.attribution.factors))
    ? cur.attribution.factors
    : [];
  if (factors.length === 0) {
    svg.innerHTML = '<text x="260" y="95" text-anchor="middle" font-size="12" fill="#546278">暂无 14 因子归因数据</text>';
    return;
  }

  const W = 520;
  const H = 224;
  const padL = 96;
  const padR = 72;
  const padT = 6;
  const padB = 6;
  const plotW = W - padL - padR;
  const midX = padL + plotW / 2;
  const maxVal = Math.max(0.01, ...factors.map((f) => Math.abs(Number(f.ann_return != null ? f.ann_return : f.cum_return) || 0))) * 1.18;
  const rowH = (H - padT - padB) / factors.length;

  let html =
    '<line x1="' + midX.toFixed(1) + '" y1="' + padT + '" x2="' + midX.toFixed(1) + '" y2="' + (H - padB) + '" stroke="#1C2B45" stroke-width="1"/>';
  factors.forEach((f, i) => {
    const yCenter = padT + i * rowH + rowH / 2;
    const val = Number(f.ann_return != null ? f.ann_return : f.cum_return) || 0;
    const barW = Math.max(1.5, (Math.abs(val) / maxVal) * (plotW / 2));
    const x = val >= 0 ? midX : midX - barW;
    const color = f.category === 'market' ? '#8490A3' : (val >= 0 ? '#C83E2B' : '#206A46');
    const txt = (val >= 0 ? '+' : '') + (val * 100).toFixed(2) + '%';
    html +=
      '<text x="' + (padL - 8) + '" y="' + (yCenter + 3.2).toFixed(1) + '" text-anchor="end" font-family="monospace" font-size="10" font-weight="600" fill="#1C2B45">' + escapeHtml(f.factor) + '</text>' +
      '<rect x="' + x.toFixed(1) + '" y="' + (yCenter - 4).toFixed(1) + '" width="' + barW.toFixed(1) + '" height="8" fill="' + color + '"/>' +
      '<text x="' + (W - padR + 6) + '" y="' + (yCenter + 3.2).toFixed(1) + '" text-anchor="start" font-family="monospace" font-size="9.5" fill="#546278">' + txt + '</text>';
  });
  svg.setAttribute('viewBox', '0 0 520 224');
  svg.innerHTML = html;
}
