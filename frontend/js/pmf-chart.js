/**
 * TripGuard (行程防崩盾) — Arrival PMF Distribution Chart (Inline SVG)
 * Classifies every arrival point BEFORE binning, splits bins strictly at the inclusive
 * hard_meeting_deadline (a <= T_meet is on-time; a > T_meet is late), and draws
 * SEPARATE STRANDED and ABORT absorption categories (D1 conservation).
 */

import { formatLocalTime, formatPct, minutesBetween, toNum } from "./state.js";

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Classify each arrival minute strictly against inclusive meetMin BEFORE binning,
 * splitting any bin that straddles meetMin into an on-time sub-bin (<= meetMin)
 * and a late sub-bin (>= meetMin + 1).
 */
export function classifyAndBinPmf(points, originAt, meetMin, binSizeMin) {
  const bins = new Map();
  for (const pt of points ?? []) {
    const p = toNum(pt.probability) ?? 0;
    if (p <= 0) continue;
    const m = minutesBetween(originAt, pt.at);
    const isOnTime = m <= meetMin;
    const rawStart = Math.floor(m / binSizeMin) * binSizeMin;
    const rawEnd = rawStart + binSizeMin - 1;
    const minStart = isOnTime ? rawStart : Math.max(rawStart, meetMin + 1);
    const minEnd = isOnTime ? Math.min(rawEnd, meetMin) : rawEnd;
    const key = `${isOnTime ? "on" : "late"}:${minStart}`;
    const existing = bins.get(key);
    if (existing) {
      existing.prob += p;
    } else {
      bins.set(key, {
        minStart,
        minEnd,
        minute: minStart,
        prob: p,
        isOnTime,
      });
    }
  }
  return Array.from(bins.values()).sort((a, b) => a.minStart - b.minStart);
}

export function renderPmfChart(
  container,
  { trip, strategyResult, baselineResult, strategyLabel }
) {
  if (!container) return;
  if (!trip || !strategyResult) {
    container.innerHTML = `<div class="panel-sub">等待到达分布计算...</div>`;
    return;
  }

  const tz = trip.timezone ?? "Asia/Shanghai";
  const originAt = trip.origin_at;
  const meetMin = minutesBetween(originAt, trip.terms.hard_meeting_deadline);
  const metrics = strategyResult.metrics;
  const activePts = strategyResult.arrival_pmf ?? [];
  const basePts = baselineResult?.arrival_pmf ?? [];

  const allMinutes = [meetMin];
  for (const pt of activePts) allMinutes.push(minutesBetween(originAt, pt.at));
  for (const pt of basePts) allMinutes.push(minutesBetween(originAt, pt.at));

  const rawMin = Math.min(...allMinutes);
  const rawMax = Math.max(...allMinutes);
  const minM = Math.max(0, Math.floor((rawMin - 15) / 10) * 10);
  const maxM = Math.ceil((rawMax + 20) / 10) * 10;
  const span = Math.max(20, maxM - minM);
  const binSize = span > 260 ? 10 : span > 120 ? 5 : 2;

  const activeBins = classifyAndBinPmf(activePts, originAt, meetMin, binSize);
  const baseBins = classifyAndBinPmf(basePts, originAt, meetMin, binSize);

  const strandP = toNum(metrics.strand_prob) ?? 0;
  const overflowP = toNum(metrics.horizon_overflow_prob) ?? 0;
  const abortP = toNum(metrics.abort_prob) ?? 0;
  const showAbortBar = abortP > 1e-9;

  const maxProb = Math.max(
    0.05,
    ...activeBins.map((b) => b.prob),
    ...baseBins.map((b) => b.prob),
    strandP,
    abortP
  );

  const width = 520;
  const height = 250;
  const padLeft = 44;
  const padRight = showAbortBar ? 116 : 84;
  const padTop = 30;
  const padBottom = 38;
  const plotW = width - padLeft - padRight - 12;
  const plotH = height - padTop - padBottom;

  const xOf = (m) => padLeft + ((m - minM) / span) * plotW;
  const yOf = (p) => padTop + plotH - (Math.min(p, maxProb) / maxProb) * plotH;

  const parts = [];
  parts.push(`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="到达时间概率分布图">`);

  // Horizontal gridlines
  for (let i = 0; i <= 4; i += 1) {
    const p = (maxProb * i) / 4;
    const y = yOf(p);
    parts.push(
      `<line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${padLeft + plotW}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" />`
    );
    parts.push(
      `<text x="${padLeft - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="10" class="mono">${formatPct(p, 0)}</text>`
    );
  }

  // On-time shaded zone left of inclusive deadline (meetMin + 0.5 visual boundary)
  const xMeet = Math.max(padLeft, Math.min(padLeft + plotW, xOf(meetMin + 0.5)));
  parts.push(
    `<rect x="${padLeft}" y="${padTop}" width="${Math.max(0, xMeet - padLeft).toFixed(1)}" height="${plotH}" fill="rgba(52,211,153,0.06)" />`
  );

  // Baseline overlay polyline (Hold / kappa=0 reference)
  if (baseBins.length > 0) {
    const polyPts = baseBins
      .map((b) => {
        const cx = xOf((b.minStart + b.minEnd + 1) / 2);
        return `${cx.toFixed(1)},${yOf(b.prob).toFixed(1)}`;
      })
      .join(" ");
    parts.push(
      `<polyline points="${polyPts}" fill="none" stroke="#a78bfa" stroke-width="1.8" stroke-dasharray="4 3" stroke-opacity="0.85" />`
    );
    for (const b of baseBins) {
      const cx = xOf((b.minStart + b.minEnd + 1) / 2);
      parts.push(
        `<circle cx="${cx.toFixed(1)}" cy="${yOf(b.prob).toFixed(1)}" r="2.5" fill="#a78bfa" fill-opacity="0.85" />`
      );
    }
  }

  // Active PMF bars (strictly split at meetMin)
  let cumProb = 0;
  for (const b of activeBins) {
    cumProb += b.prob;
    const x1 = xOf(b.minStart);
    const x2 = xOf(b.minEnd + 1);
    const rawW = Math.max(3.5, x2 - x1 - 1);
    const barW = Math.min(20, rawW);
    const x = b.isOnTime ? Math.min(x1, xMeet - barW) : Math.max(x1, xMeet + 0.5);
    const y = yOf(b.prob);
    const h = Math.max(1.5, padTop + plotH - y);
    const fill = b.isOnTime ? "#34d399" : "#fbbf24";
    const isoStart = new Date(Date.parse(originAt) + b.minStart * 60000).toISOString();
    const isoEnd = new Date(Date.parse(originAt) + b.minEnd * 60000).toISOString();
    const rangeLabel =
      b.minStart === b.minEnd
        ? `${formatLocalTime(isoStart, tz)} (+${b.minStart}m)`
        : `${formatLocalTime(isoStart, tz)}–${formatLocalTime(isoEnd, tz)}`;
    const tip = `${rangeLabel} · 区间概率 ${formatPct(b.prob, 2)} · 累计到达 ${formatPct(cumProb, 1)} (${b.isOnTime ? "准点" : "迟到"})`;
    parts.push(
      `<rect class="pmf-bar" data-class="${b.isOnTime ? "on-time" : "late"}" data-tip="${escapeXml(tip)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2.5" fill="${fill}" fill-opacity="0.84" />`
    );
  }

  // Hard meeting deadline marker (anti-clipping)
  const meetFlip = xMeet > padLeft + plotW - 92;
  parts.push(
    `<line x1="${xMeet.toFixed(1)}" y1="${padTop - 8}" x2="${xMeet.toFixed(1)}" y2="${padTop + plotH}" stroke="#fb7185" stroke-width="1.8" stroke-dasharray="4 3" />`
  );
  parts.push(
    `<text x="${(meetFlip ? xMeet - 5 : xMeet + 5).toFixed(1)}" y="${padTop - 11}" text-anchor="${meetFlip ? "end" : "start"}" fill="#fb7185" font-size="10.5" font-weight="700" class="mono">死线 ${escapeXml(formatLocalTime(trip.terms.hard_meeting_deadline, tz))}</text>`
  );

  // X-axis ticks
  for (let i = 0; i <= 4; i += 1) {
    const m = minM + (span * i) / 4;
    const x = xOf(m);
    const iso = new Date(Date.parse(originAt) + Math.round(m) * 60000).toISOString();
    parts.push(
      `<text x="${x.toFixed(1)}" y="${height - 14}" text-anchor="middle" fill="#8b9bb4" font-size="10" class="mono">${escapeXml(formatLocalTime(iso, tz))}</text>`
    );
  }

  // Right-hand Absorbing Categories: ALWAYS show STRANDED separately, plus ABORT when abort_prob > 0
  const gutterX = padLeft + plotW + 14;
  const gutterW = padRight - 18;
  parts.push(
    `<rect x="${gutterX}" y="${padTop}" width="${gutterW}" height="${plotH}" rx="6" fill="rgba(148,163,184,0.06)" stroke="rgba(148,163,184,0.18)" />`
  );

  if (showAbortBar) {
    const colW = (gutterW - 14) / 2;
    const strandX = gutterX + 5;
    const abortX = strandX + colW + 4;

    if (strandP > 0) {
      const sy = yOf(strandP);
      const sh = Math.max(3, padTop + plotH - sy);
      const sTip = `滞留吸收概率 ${formatPct(strandP, 3)}（其中视界溢出 ${formatPct(overflowP, 3)}）`;
      parts.push(
        `<rect class="pmf-bar" data-category="stranded" data-tip="${escapeXml(sTip)}" x="${strandX.toFixed(1)}" y="${sy.toFixed(1)}" width="${colW.toFixed(1)}" height="${sh.toFixed(1)}" rx="3.5" fill="#fb7185" fill-opacity="0.85" />`
      );
    }
    const ay = yOf(abortP);
    const ah = Math.max(3, padTop + plotH - ay);
    const aTip = `主动放弃概率 ${formatPct(abortP, 3)}（非准点到达，主动止损保残值）`;
    parts.push(
      `<rect class="pmf-bar" data-category="abort" data-tip="${escapeXml(aTip)}" x="${abortX.toFixed(1)}" y="${ay.toFixed(1)}" width="${colW.toFixed(1)}" height="${ah.toFixed(1)}" rx="3.5" fill="#a78bfa" fill-opacity="0.85" />`
    );

    parts.push(
      `<text x="${(strandX + colW / 2).toFixed(1)}" y="${padTop - 10}" text-anchor="middle" fill="#fb7185" font-size="9.5" font-weight="700" class="mono">滞留</text>`
    );
    parts.push(
      `<text x="${(strandX + colW / 2).toFixed(1)}" y="${height - 14}" text-anchor="middle" fill="#fb7185" font-size="9.5" font-weight="700" class="mono">${formatPct(strandP, 1)}</text>`
    );
    parts.push(
      `<text x="${(abortX + colW / 2).toFixed(1)}" y="${padTop - 10}" text-anchor="middle" fill="#a78bfa" font-size="9.5" font-weight="700" class="mono">放弃</text>`
    );
    parts.push(
      `<text x="${(abortX + colW / 2).toFixed(1)}" y="${height - 14}" text-anchor="middle" fill="#a78bfa" font-size="9.5" font-weight="700" class="mono">${formatPct(abortP, 1)}</text>`
    );
  } else {
    if (strandP > 0) {
      const sy = yOf(strandP);
      const sh = Math.max(3, padTop + plotH - sy);
      const sTip = `滞留吸收概率 ${formatPct(strandP, 2)}（其中视界溢出 ${formatPct(overflowP, 2)}）`;
      parts.push(
        `<rect class="pmf-bar" data-category="stranded" data-tip="${escapeXml(sTip)}" x="${gutterX + 10}" y="${sy.toFixed(1)}" width="${gutterW - 20}" height="${sh.toFixed(1)}" rx="4" fill="#fb7185" fill-opacity="0.82" />`
      );
    }
    parts.push(
      `<text x="${gutterX + gutterW / 2}" y="${padTop - 10}" text-anchor="middle" fill="#fb7185" font-size="10" font-weight="700" class="mono">STRANDED</text>`
    );
    parts.push(
      `<text x="${gutterX + gutterW / 2}" y="${height - 14}" text-anchor="middle" fill="#fb7185" font-size="10.5" font-weight="700" class="mono">${formatPct(strandP, 1)}</text>`
    );
  }

  parts.push(
    `<text x="${padLeft}" y="14" fill="#cbd5e1" font-size="10.5" font-weight="600">${escapeXml(strategyLabel ?? strategyResult.strategy)} · 准点 ${formatPct(metrics.on_time_prob, 1)} · 迟到 ${formatPct(metrics.late_prob, 1)}</text>`
  );

  parts.push("</svg>");
  parts.push(`<div class="chart-tooltip" id="pmfTooltip"></div>`);
  container.innerHTML = parts.join("");

  const tooltip = container.querySelector("#pmfTooltip");
  container.querySelectorAll(".pmf-bar").forEach((el) => {
    el.addEventListener("mouseenter", (evt) => {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") ?? "";
      tooltip.classList.add("visible");
      const rect = container.getBoundingClientRect();
      tooltip.style.left = `${Math.min(rect.width - 230, Math.max(8, evt.clientX - rect.left + 10))}px`;
      tooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 42)}px`;
    });
    el.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.classList.remove("visible");
    });
  });
}
