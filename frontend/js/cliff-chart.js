/**
 * TripGuard (行程防崩盾) — Piecewise Fee-Cliff & Forced-Deferral Loss Curve (Inline SVG)
 * Preserves signed monetary values (including negative fare_delta_cny), separates ticket
 * transaction cost from hotel_cancel_fee_cny, represents unavailable quotes as explicit path gaps,
 * computes Y-axis domains from both minima and maxima, and clamps t* badges inside viewport.
 */

import { formatCny, formatLocalTime, formatPct, minutesBetween, toNum } from "./state.js";

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Builds a step SVG path that splits cleanly into disjoint segments across null/unavailable gaps.
 */
function buildStepPathWithGaps(pts, xOf, yOf, getter) {
  const cmds = [];
  let prev = null;
  for (const p of pts) {
    const v = getter(p);
    if (v === null || !Number.isFinite(v)) {
      prev = null;
      continue;
    }
    const x = xOf(p._min);
    const y = yOf(v);
    if (prev === null) {
      cmds.push(`M ${x.toFixed(1)} ${y.toFixed(1)}`);
    } else {
      cmds.push(`L ${x.toFixed(1)} ${yOf(prev.v).toFixed(1)}`);
      cmds.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    prev = { m: p._min, v };
  }
  return cmds.join(" ");
}

export function renderCliffChart(container, { trip, feeCliff }) {
  if (!container) return;
  const rawCurve = feeCliff?.curve ?? [];
  if (!trip || rawCurve.length === 0) {
    container.innerHTML = `<div class="panel-sub">等待费率悬崖曲线计算...</div>`;
    return;
  }

  const tz = trip.timezone ?? "Asia/Shanghai";
  const originAt = trip.origin_at;
  const policy = feeCliff.policy;
  const hotelMin = minutesBetween(originAt, trip.terms.hotel_free_cancel_deadline);
  const cliffIso = policy?.decision_cliff_at ?? null;
  const cliffMin = cliffIso ? minutesBetween(originAt, cliffIso) : null;

  const points = rawCurve
    .map((cp) => {
      const feeNum = toNum(cp.fee_cny);
      const fareDeltaNum = toNum(cp.fare_delta_cny);
      const hotelNum = toNum(cp.hotel_cancel_fee_cny);
      const optLoss = toNum(cp.optimal?.expected_loss_cny) ?? 0;
      const holdAction = (cp.action_values ?? []).find((av) => av.action === "HOLD_FOREVER");
      const holdLoss = toNum(holdAction?.metrics?.expected_loss_cny);
      // Signed ticket transaction cost (fee + signed fare_delta); null when ticket quote unavailable
      const ticketTxCost =
        feeNum !== null && fareDeltaNum !== null
          ? feeNum + fareDeltaNum
          : feeNum !== null
            ? feeNum
            : null;
      return {
        ...cp,
        _min: minutesBetween(originAt, cp.at),
        _optLoss: optLoss,
        _holdLoss: holdLoss,
        _ticketTxCost: ticketTxCost,
        _feeNum: feeNum,
        _fareDeltaNum: fareDeltaNum,
        _hotelNum: hotelNum,
      };
    })
    .sort((a, b) => a._min - b._min);

  const minM = points[0]._min;
  const maxM = Math.max(minM + 10, points[points.length - 1]._min);
  const spanM = Math.max(1, maxM - minM);

  const yValues = points.flatMap((p) =>
    [p._optLoss, p._ticketTxCost, p._hotelNum, p._holdLoss].filter(
      (v) => v !== null && Number.isFinite(v)
    )
  );
  const rawYMin = Math.min(0, ...yValues);
  const rawYMax = Math.max(100, ...yValues);
  const yPad = Math.max(25, (rawYMax - rawYMin) * 0.12);
  const yMin = rawYMin < 0 ? Math.floor((rawYMin - yPad) / 50) * 50 : 0;
  const yMax = Math.ceil((rawYMax + yPad) / 50) * 50;
  const ySpan = Math.max(1, yMax - yMin);

  const width = 520;
  const height = 250;
  const padLeft = 62;
  const padRight = 24;
  const padTop = 34;
  const padBottom = 38;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xOf = (m) => padLeft + ((Math.max(minM, Math.min(maxM, m)) - minM) / spanM) * plotW;
  const yOf = (v) => padTop + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / ySpan) * plotH;

  const parts = [];
  parts.push(`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="费率悬崖与强制延迟损失曲线">`);

  // Horizontal gridlines
  for (let i = 0; i <= 4; i += 1) {
    const val = yMin + (ySpan * i) / 4;
    const y = yOf(val);
    parts.push(
      `<line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${padLeft + plotW}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" />`
    );
    parts.push(
      `<text x="${padLeft - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="10" class="mono">${val < 0 ? `-¥${Math.round(Math.abs(val))}` : `¥${Math.round(val)}`}</text>`
    );
  }

  // Zero-cost reference line if negative values appear
  if (yMin < 0 && yMax > 0) {
    const yZero = yOf(0);
    parts.push(
      `<line x1="${padLeft}" y1="${yZero.toFixed(1)}" x2="${padLeft + plotW}" y2="${yZero.toFixed(1)}" stroke="rgba(226,232,240,0.32)" stroke-width="1" />`
    );
  }

  // Hotel free-cancel deadline marker
  if (hotelMin >= minM && hotelMin <= maxM) {
    const hx = xOf(hotelMin);
    const flip = hx > padLeft + plotW - 96;
    parts.push(
      `<line x1="${hx.toFixed(1)}" y1="${padTop}" x2="${hx.toFixed(1)}" y2="${padTop + plotH}" stroke="#a78bfa" stroke-width="1.3" stroke-dasharray="3 3" />`
    );
    parts.push(
      `<text x="${(flip ? hx - 4 : hx + 4).toFixed(1)}" y="${padTop + 12}" text-anchor="${flip ? "end" : "start"}" fill="#a78bfa" font-size="9.5" class="mono">酒店线 ${escapeXml(formatLocalTime(trip.terms.hotel_free_cancel_deadline, tz))}</text>`
    );
  }

  // Separate hotel cancellation fee stepped curve (violet dotted)
  const hotelPath = buildStepPathWithGaps(points, xOf, yOf, (p) => p._hotelNum);
  if (hotelPath) {
    parts.push(
      `<path d="${hotelPath}" data-series="hotel-fee" fill="none" stroke="#a78bfa" stroke-width="1.4" stroke-dasharray="2 3" stroke-opacity="0.82" />`
    );
  }

  // Signed ticket transaction cost (fee + signed fare_delta) with explicit gaps on unavailable quotes
  const ticketPath = buildStepPathWithGaps(points, xOf, yOf, (p) => p._ticketTxCost);
  if (ticketPath) {
    parts.push(
      `<path d="${ticketPath}" data-series="ticket-tx" fill="none" stroke="#fbbf24" stroke-width="1.7" stroke-dasharray="5 3" stroke-opacity="0.92" />`
    );
  }

  // Static HOLD_FOREVER reference line if available
  const holdPath = buildStepPathWithGaps(points, xOf, yOf, (p) => p._holdLoss);
  if (holdPath) {
    parts.push(
      `<path d="${holdPath}" data-series="hold-loss" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="2 3" stroke-opacity="0.7" />`
    );
  }

  // Forced-deferral optimal expected loss stepped curve (cyan solid)
  const optPath = buildStepPathWithGaps(points, xOf, yOf, (p) => p._optLoss);
  if (optPath) {
    parts.push(
      `<path d="${optPath}" data-series="optimal-loss" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-linejoin="round" />`
    );
  }

  // Highlight exact decision_cliff_at (t*) with zero right-edge clipping
  if (cliffMin !== null && cliffMin >= minM && cliffMin <= maxM) {
    const cx = xOf(cliffMin);
    const nearest = points.reduce((best, p) =>
      Math.abs(p._min - cliffMin) < Math.abs(best._min - cliffMin) ? p : best
    );
    const cy = yOf(nearest._optLoss);

    parts.push(
      `<line x1="${cx.toFixed(1)}" y1="${padTop - 8}" x2="${cx.toFixed(1)}" y2="${padTop + plotH}" stroke="#fb7185" stroke-width="2" />`
    );
    parts.push(
      `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="rgba(251,113,133,0.28)" stroke="#fb7185" stroke-width="2" />`
    );

    const pillText = `t* ${formatLocalTime(cliffIso, tz)} · ${formatCny(nearest._optLoss, { digits: 0 })}`;
    const pillW = Math.max(96, pillText.length * 6.5 + 14);
    const rawBoxX = cx > padLeft + plotW - pillW - 12 ? cx - pillW - 6 : cx + 6;
    const boxX = Math.max(padLeft, Math.min(width - padRight - pillW, rawBoxX));
    const boxY = 6;
    parts.push(
      `<rect x="${boxX.toFixed(1)}" y="${boxY}" width="${pillW.toFixed(1)}" height="20" rx="10" fill="rgba(251,113,133,0.22)" stroke="#fb7185" stroke-width="1" />`
    );
    parts.push(
      `<text x="${(boxX + pillW / 2).toFixed(1)}" y="${boxY + 13.5}" text-anchor="middle" fill="#ffe4e6" font-size="10" font-weight="700" class="mono">${escapeXml(pillText)}</text>`
    );
  }

  // Interactive epoch nodes
  for (const p of points) {
    const x = xOf(p._min);
    const y = yOf(p._optLoss);
    const feeStr = p._feeNum !== null ? formatCny(p._feeNum) : "不可退改";
    const deltaStr = p._fareDeltaNum !== null ? formatCny(p._fareDeltaNum, { signed: true }) : "—";
    const txStr = p._ticketTxCost !== null ? formatCny(p._ticketTxCost, { signed: p._ticketTxCost < 0 }) : "不可报价";
    const tip = `${formatLocalTime(p.at, tz)} · 延迟最优损 ${formatCny(p._optLoss)} · 票务净交易 ${txStr} (费 ${feeStr}, 差价 ${deltaStr}) · 酒店罚金 ${formatCny(p._hotelNum)} · 准点 ${formatPct(p.optimal?.on_time_prob, 1)}`;
    parts.push(
      `<circle class="cliff-dot" data-tx="${p._ticketTxCost === null ? "" : p._ticketTxCost}" data-tip="${escapeXml(tip)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.2" fill="#0d1522" stroke="#22d3ee" stroke-width="2" />`
    );
  }

  // X-axis time ticks
  const tickCount = 4;
  for (let i = 0; i <= tickCount; i += 1) {
    const m = minM + (spanM * i) / tickCount;
    const x = xOf(m);
    const iso = new Date(Date.parse(originAt) + Math.round(m) * 60000).toISOString();
    const anchor = i === 0 ? "start" : i === tickCount ? "end" : "middle";
    parts.push(
      `<text x="${x.toFixed(1)}" y="${height - 14}" text-anchor="${anchor}" fill="#8b9bb4" font-size="10" class="mono">${escapeXml(formatLocalTime(iso, tz))}</text>`
    );
  }

  parts.push(
    `<text x="${padLeft}" y="${height - 2}" fill="#8b9bb4" font-size="9.2">青实线: W(t) · 黄虚线: 票务净交易(含负差价) · 紫点线: 酒店罚金 · 红线: t*</text>`
  );

  parts.push("</svg>");
  parts.push(`<div class="chart-tooltip" id="cliffTooltip"></div>`);
  container.innerHTML = parts.join("");

  const tooltip = container.querySelector("#cliffTooltip");
  container.querySelectorAll(".cliff-dot").forEach((el) => {
    el.addEventListener("mouseenter", (evt) => {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") ?? "";
      tooltip.classList.add("visible");
      const rect = container.getBoundingClientRect();
      tooltip.style.left = `${Math.min(rect.width - 245, Math.max(8, evt.clientX - rect.left + 10))}px`;
      tooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 52)}px`;
    });
    el.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.classList.remove("visible");
    });
  });
}
