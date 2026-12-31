/**
 * TripGuard (行程防崩盾) — Multi-Leg Cascade Domino Timeline (Inline SVG)
 * Renders the EFFECTIVE itinerary for the selected strategy (rebook HSR / taxi feeder /
 * contingent optimal services / explicit ABORT_MIN_LOSS state without fabricating legs),
 * inclusive check_in_cutoff/boarding_close, hotel_free_cancel_deadline, and decision_cliff_at.
 */

import { formatCny, formatLocalTime, formatPct, minutesBetween, toNum } from "./state.js";

const MODE_META = {
  metro: { label: "地铁", color: "#38bdf8" },
  taxi: { label: "网约车", color: "#34d399" },
  walk: { label: "步行", color: "#94a3b8" },
  security: { label: "安检", color: "#a78bfa" },
  transfer: { label: "换乘", color: "#fbbf24" },
  hsr: { label: "高铁", color: "#22d3ee" },
  flight: { label: "航班", color: "#fb7185" },
};

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function weightedMeanMin(pmf, originAt) {
  if (!Array.isArray(pmf) || pmf.length === 0) return null;
  let totalProb = 0;
  let weighted = 0;
  let minM = Infinity;
  let maxM = -Infinity;
  for (const pt of pmf) {
    const p = toNum(pt.probability) ?? 0;
    if (p <= 0) continue;
    const m = minutesBetween(originAt, pt.at);
    totalProb += p;
    weighted += m * p;
    if (m < minM) minM = m;
    if (m > maxM) maxM = m;
  }
  if (totalProb <= 0) return null;
  return { mean: weighted / totalProb, min: minM, max: maxM, mass: totalProb };
}

/**
 * Resolves the effective itinerary legs for the currently selected strategy & policy.
 * Prevents showing stale flight/metro legs when REBOOK_BACKUP / SWITCH_FEEDER / ABORT_MIN_LOSS is selected.
 */
export function resolveEffectiveItinerary(trip, strategyResult, policy) {
  const strategy = strategyResult?.strategy ?? "OPTIMAL";
  const abortProb = toNum(strategyResult?.metrics?.abort_prob) ?? 0;
  const isFullAbort =
    strategy === "ABORT_MIN_LOSS" ||
    abortProb >= 1 - 1e-9 ||
    (strategy === "OPTIMAL" && policy?.action === "ABORT_MIN_LOSS" && (strategyResult?.legs ?? []).length === 0);

  if (isFullAbort) {
    return { aborted: true, legs: [], allServicesById: new Map() };
  }

  const useRebook =
    Boolean(trip.rebook?.line) &&
    (strategy === "REBOOK_BACKUP" ||
      (strategy === "OPTIMAL" && policy?.action === "REBOOK_BACKUP"));

  const useSwitch =
    Boolean(trip.switch?.run) &&
    (strategy === "SWITCH_FEEDER" ||
      (strategy === "OPTIMAL" && policy?.action === "SWITCH_FEEDER"));

  // Index all known services (original + rebook) so contingent OPTIMAL legs can display alternate services
  const allServicesById = new Map();
  for (const leg of trip.legs ?? []) {
    for (const svc of leg.services ?? []) {
      allServicesById.set(svc.id, { ...svc, _mode: leg.mode, _isRebook: false });
    }
  }
  for (const svc of trip.rebook?.line?.services ?? []) {
    allServicesById.set(svc.id, { ...svc, _mode: trip.rebook.line.mode, _isRebook: true });
  }

  const legs = (trip.legs ?? []).map((leg) => {
    if (useRebook && leg.id === trip.ticket_leg_id && trip.rebook?.line) {
      return { ...trip.rebook.line, _slotId: leg.id, _substituted: "备选改签" };
    }
    if (useSwitch && leg.id === trip.switch?.leg_id && trip.switch?.run) {
      return { ...trip.switch.run, _slotId: leg.id, _substituted: "切换接驳" };
    }
    return { ...leg, _slotId: leg.id, _substituted: null };
  });

  return { aborted: false, legs, allServicesById };
}

export function renderTimeline(container, { trip, strategyResult, policy }) {
  if (!container) return;
  if (!trip || !Array.isArray(trip.legs) || trip.legs.length === 0) {
    container.innerHTML = `<div class="panel-sub">加载行程数据中...</div>`;
    return;
  }

  const tz = trip.timezone ?? "Asia/Shanghai";
  const originAt = trip.origin_at;
  const nowMin = minutesBetween(originAt, trip.now);
  const meetMin = minutesBetween(originAt, trip.terms.hard_meeting_deadline);
  const hotelMin = minutesBetween(originAt, trip.terms.hotel_free_cancel_deadline);
  const cliffMin = policy?.decision_cliff_at
    ? minutesBetween(originAt, policy.decision_cliff_at)
    : null;
  const horizonMin = minutesBetween(originAt, trip.horizon_at);

  const effective = resolveEffectiveItinerary(trip, strategyResult, policy);

  // Explicit abandonment rendering (never fabricate 15-minute phantom legs!)
  if (effective.aborted) {
    const bd = strategyResult?.breakdown ?? {};
    const abortProb = toNum(strategyResult?.metrics?.abort_prob) ?? 1;
    const width = 820;
    const height = 138;
    const parts = [
      `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="主动止损放弃行程视图">`,
      `<rect x="12" y="14" width="${width - 24}" height="${height - 28}" rx="12" fill="rgba(251,113,133,0.10)" stroke="#fb7185" stroke-width="1.5" stroke-dasharray="6 4" />`,
      `<text x="32" y="46" fill="#fecdd3" font-size="14" font-weight="800">主动止损放弃行程 (ABORT_MIN_LOSS) · 放弃概率 ${formatPct(abortProb, 1)}（非准点到达）</text>`,
      `<text x="32" y="72" fill="#cbd5e1" font-size="12">不执行原接驳与乘车/登机段，在关键费率悬崖前主动退票并取消下游酒店以保住残值。</text>`,
      `<text x="32" y="98" fill="#fbbf24" font-size="11.5" class="mono">当前 ${escapeXml(formatLocalTime(trip.now, tz))} · 酒店免费线 ${escapeXml(formatLocalTime(trip.terms.hotel_free_cancel_deadline, tz))} · 决策悬崖 ${cliffMin !== null ? escapeXml(formatLocalTime(policy.decision_cliff_at, tz)) : "—"} · 退票费 ${formatCny(bd.fee_cny)} · 酒店罚金 ${formatCny(bd.hotel_cny)}</text>`,
      `</svg>`,
    ];
    container.innerHTML = parts.join("");
    return;
  }

  const effectiveLegs = effective.legs;
  const rawLegOutcomes = strategyResult?.legs ?? [];
  const outcomeByLegId = new Map();
  for (const legOut of rawLegOutcomes) {
    outcomeByLegId.set(legOut.leg_id, legOut);
  }

  const findOutcomeForLeg = (leg, idx) =>
    outcomeByLegId.get(leg.id) ??
    outcomeByLegId.get(leg._slotId) ??
    rawLegOutcomes[idx] ??
    null;

  // Determine smart time axis window [minVisible, maxVisible]
  let maxVisible = Math.max(meetMin + 40, nowMin + 120);
  effectiveLegs.forEach((leg, idx) => {
    const legOut = findOutcomeForLeg(leg, idx);
    if (Array.isArray(leg.services)) {
      for (const svc of leg.services) {
        maxVisible = Math.max(maxVisible, minutesBetween(originAt, svc.scheduled_arrival) + 25);
      }
      for (const svcOut of legOut?.services ?? []) {
        const meta = effective.allServicesById.get(svcOut.service_id);
        if (meta) {
          maxVisible = Math.max(maxVisible, minutesBetween(originAt, meta.scheduled_arrival) + 25);
        }
      }
    }
    const stats = weightedMeanMin(legOut?.arrival_pmf, originAt);
    if (stats) {
      maxVisible = Math.max(maxVisible, stats.max + 20);
    }
  });
  maxVisible = Math.min(Math.max(maxVisible, 180), horizonMin);
  const minVisible = Math.min(0, nowMin);
  const span = Math.max(1, maxVisible - minVisible);

  const width = 820;
  const padLeft = 126;
  const padRight = 56;
  const padTop = 38;
  const rowH = 56;
  const padBottom = 34;
  const height = padTop + effectiveLegs.length * rowH + padBottom;
  const plotW = width - padLeft - padRight;

  const xOf = (m) => {
    const clamped = Math.max(minVisible, Math.min(maxVisible, m));
    return padLeft + ((clamped - minVisible) / span) * plotW;
  };

  const parts = [];
  parts.push(
    `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="多段联程级联延误时间线">`
  );

  // Subtle vertical grid & X ticks
  const tickCount = 6;
  for (let i = 0; i <= tickCount; i += 1) {
    const m = minVisible + (span * i) / tickCount;
    const x = xOf(m);
    const tickIso = new Date(Date.parse(originAt) + Math.round(m) * 60000).toISOString();
    parts.push(
      `<line x1="${x.toFixed(1)}" y1="${padTop - 8}" x2="${x.toFixed(1)}" y2="${height - padBottom}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3 4" />`
    );
    parts.push(
      `<text x="${x.toFixed(1)}" y="${height - 12}" text-anchor="middle" fill="#8b9bb4" font-size="10.5" class="mono">${escapeXml(formatLocalTime(tickIso, tz))}</text>`
    );
  }

  // Draw effective legs as domino rows
  let prevAnchorMin = nowMin;
  effectiveLegs.forEach((leg, idx) => {
    const yTop = padTop + idx * rowH;
    const yMid = yTop + rowH / 2;
    const modeInfo = MODE_META[leg.mode] ?? { label: leg.mode, color: "#38bdf8" };
    const legOut = findOutcomeForLeg(leg, idx);
    const stats = weightedMeanMin(legOut?.arrival_pmf, originAt);
    const strandP = toNum(legOut?.strand_prob) ?? 0;
    const isScheduled = Array.isArray(leg.services);

    if (idx % 2 === 1) {
      parts.push(
        `<rect x="${padLeft}" y="${yTop + 2}" width="${plotW}" height="${rowH - 4}" rx="6" fill="rgba(148,163,184,0.04)" />`
      );
    }

    const rowTag = leg._substituted ? `${modeInfo.label}(${leg._substituted})` : `${modeInfo.label} · ${leg.id}`;
    parts.push(
      `<text x="${padLeft - 10}" y="${yMid - 4}" text-anchor="end" fill="#f1f5f9" font-size="11.2" font-weight="700">${escapeXml(rowTag)}</text>`
    );
    const subText = isScheduled
      ? `滞留 ${formatPct(strandP, 1)}`
      : stats
        ? `均值 ${formatLocalTime(new Date(Date.parse(originAt) + Math.round(stats.mean) * 60000).toISOString(), tz)}`
        : "无可达质量";
    parts.push(
      `<text x="${padLeft - 10}" y="${yMid + 12}" text-anchor="end" fill="${strandP > 0.05 ? "#fb7185" : "#8b9bb4"}" font-size="10" class="mono">${escapeXml(subText)}</text>`
    );

    if (isScheduled) {
      const svcMap = new Map((legOut?.services ?? []).map((s) => [s.service_id, s]));

      // Build ordered list of services to render: leg.services + any additional contingent services present in legOut.services
      const servicesToRender = [...leg.services];
      const knownIds = new Set(servicesToRender.map((s) => s.id));
      for (const svcOut of legOut?.services ?? []) {
        if (!knownIds.has(svcOut.service_id) && (toNum(svcOut.boarded_prob) ?? 0) > 1e-6) {
          const extra = effective.allServicesById.get(svcOut.service_id);
          if (extra) {
            servicesToRender.push(extra);
            knownIds.add(svcOut.service_id);
          }
        }
      }

      const maxBars = Math.min(servicesToRender.length, 3);
      const slotH = maxBars === 1 ? 16 : maxBars === 2 ? 13 : 10;

      servicesToRender.slice(0, maxBars).forEach((svc, sIdx) => {
        const depM = minutesBetween(originAt, svc.scheduled_departure);
        const arrM = minutesBetween(originAt, svc.scheduled_arrival);
        const cutoffM = Math.min(
          minutesBetween(originAt, svc.check_in_cutoff),
          minutesBetween(originAt, svc.boarding_close)
        );
        const svcOut = svcMap.get(svc.id);
        const boardedP = toNum(svcOut?.boarded_prob) ?? 0;

        const xCut = xOf(cutoffM);
        const xDep = xOf(depM);
        const xArr = xOf(arrM);
        const barY = yTop + 8 + sIdx * (slotH + 3);
        const svcColor = svc._isRebook ? "#34d399" : sIdx === 0 ? modeInfo.color : "#94a3b8";
        const barOpacity = boardedP > 1e-6 ? (sIdx === 0 || svc._isRebook ? 0.88 : 0.65) : 0.28;

        parts.push(
          `<line x1="${xCut.toFixed(1)}" y1="${barY - 1.5}" x2="${xCut.toFixed(1)}" y2="${barY + slotH + 1.5}" stroke="#fbbf24" stroke-width="2" />`
        );
        parts.push(
          `<line x1="${xCut.toFixed(1)}" y1="${barY + slotH / 2}" x2="${xDep.toFixed(1)}" y2="${barY + slotH / 2}" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="2 2" />`
        );
        const w = Math.max(8, xArr - xDep);
        const roleTag = svc._isRebook ? "备选改签" : sIdx === 0 ? "正班" : "候补";
        const tip = `${svc.id} (${roleTag}) · 截点 ${formatLocalTime(svc.check_in_cutoff, tz)} · 赶上概率 ${formatPct(boardedP, 1)} · 票价 ${formatCny(svc.fare_cny)}`;
        parts.push(
          `<rect class="tl-interactive" data-tip="${escapeXml(tip)}" x="${xDep.toFixed(1)}" y="${barY}" width="${w.toFixed(1)}" height="${slotH}" rx="3.5" fill="${svcColor}" fill-opacity="${barOpacity}" stroke="${svcColor}" stroke-width="1" />`
        );

        const label = `${roleTag} ${formatPct(boardedP, 0)}`;
        const rightSpace = width - padRight - (xDep + w);
        const textX = rightSpace > 72 ? xDep + w + 6 : xDep - 6;
        const anchor = rightSpace > 72 ? "start" : "end";
        parts.push(
          `<text x="${textX.toFixed(1)}" y="${barY + slotH - 1.5}" text-anchor="${anchor}" fill="#cbd5e1" font-size="9.8" class="mono">${escapeXml(label)}</text>`
        );
      });

      if (stats) {
        prevAnchorMin = stats.mean;
      }
    } else if (!stats) {
      // Do NOT fabricate a 15-minute bar when arrival_pmf is empty
      parts.push(
        `<text x="${padLeft + 10}" y="${yMid + 4}" fill="#8b9bb4" font-size="11" class="mono">无可达到达质量（上游已滞留或主动放弃）</text>`
      );
    } else {
      const startM = leg.start_after
        ? Math.max(prevAnchorMin, minutesBetween(originAt, leg.start_after))
        : prevAnchorMin;
      const endMean = stats.mean;
      const endMin = stats.min;
      const endMax = stats.max;

      const xStart = xOf(Math.min(startM, endMean));
      const xEndMean = xOf(endMean);
      const xMin = xOf(endMin);
      const xMax = xOf(endMax);

      parts.push(
        `<line x1="${xMin.toFixed(1)}" y1="${yMid}" x2="${xMax.toFixed(1)}" y2="${yMid}" stroke="${modeInfo.color}" stroke-opacity="0.45" stroke-width="4" stroke-linecap="round" />`
      );
      const barW = Math.max(6, xEndMean - xStart);
      const tip = `${modeInfo.label} (${leg.id}) · 预计耗时 ${Math.max(0, Math.round(endMean - startM))}m · 分布区间 ${formatLocalTime(new Date(Date.parse(originAt) + Math.round(endMin) * 60000).toISOString(), tz)}–${formatLocalTime(new Date(Date.parse(originAt) + Math.round(endMax) * 60000).toISOString(), tz)}`;
      parts.push(
        `<rect class="tl-interactive" data-tip="${escapeXml(tip)}" x="${xStart.toFixed(1)}" y="${yMid - 7}" width="${barW.toFixed(1)}" height="14" rx="4" fill="${modeInfo.color}" fill-opacity="0.82" />`
      );
      parts.push(
        `<circle cx="${xEndMean.toFixed(1)}" cy="${yMid}" r="3.5" fill="#f1f5f9" stroke="${modeInfo.color}" stroke-width="1.5" />`
      );
      prevAnchorMin = endMean;
    }
  });

  // Vertical key governance markers (anti-clipping right edge)
  const markers = [
    { min: nowMin, color: "#94a3b8", label: `当前 ${formatLocalTime(trip.now, tz)}`, row: 0 },
    { min: hotelMin, color: "#a78bfa", label: `酒店免费线 ${formatLocalTime(trip.terms.hotel_free_cancel_deadline, tz)}`, row: 1 },
    { min: meetMin, color: "#fb7185", label: `会议死线 ${formatLocalTime(trip.terms.hard_meeting_deadline, tz)}`, row: 0 },
  ];
  if (cliffMin !== null) {
    markers.push({
      min: cliffMin,
      color: "#fbbf24",
      label: `决策悬崖 t* ${formatLocalTime(policy.decision_cliff_at, tz)}`,
      row: 1,
    });
  }

  for (const mk of markers) {
    if (mk.min < minVisible || mk.min > maxVisible) continue;
    const x = xOf(mk.min);
    const flipLeft = x > width - padRight - 108;
    const textX = flipLeft ? x - 5 : x + 5;
    const anchor = flipLeft ? "end" : "start";
    const labelY = mk.row === 0 ? 14 : 27;

    parts.push(
      `<line x1="${x.toFixed(1)}" y1="${padTop - 8}" x2="${x.toFixed(1)}" y2="${height - padBottom}" stroke="${mk.color}" stroke-width="1.6" stroke-dasharray="4 3" />`
    );
    parts.push(
      `<text x="${textX.toFixed(1)}" y="${labelY}" text-anchor="${anchor}" fill="${mk.color}" font-size="10.5" font-weight="700" class="mono">${escapeXml(mk.label)}</text>`
    );
  }

  parts.push("</svg>");
  parts.push(`<div class="chart-tooltip" id="timelineTooltip"></div>`);
  container.innerHTML = parts.join("");

  const tooltip = container.querySelector("#timelineTooltip");
  container.querySelectorAll(".tl-interactive").forEach((el) => {
    el.addEventListener("mouseenter", (evt) => {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") ?? "";
      tooltip.classList.add("visible");
      const rect = container.getBoundingClientRect();
      tooltip.style.left = `${Math.min(rect.width - 230, Math.max(8, evt.clientX - rect.left + 12))}px`;
      tooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 36)}px`;
    });
    el.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.classList.remove("visible");
    });
  });
}
