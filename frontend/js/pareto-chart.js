/**
 * TripGuard (行程防崩盾) — Interactive Pareto Frontier Scatter (Inline SVG)
 * Plots Expected Loss (¥, signed domain supporting negative net losses inside viewport)
 * vs On-Time Probability (%, higher is better) across candidate strategies and FrontierPoints.
 */

import { STRATEGY_LABELS, formatCny, formatPct, toNum } from "./state.js";

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const SHORT_STRATEGY = {
  OPTIMAL: "最优 DP",
  HOLD_FOREVER: "硬扛原票",
  REBOOK_BACKUP: "立即改签",
  SWITCH_FEEDER: "切换接驳",
  CANCEL_DOWNSTREAM: "先退酒店",
  ABORT_MIN_LOSS: "止损放弃",
};

export function renderParetoChart(
  container,
  { comparison, selectedStrategy, onSelectStrategy }
) {
  if (!container) return;
  const strategies = comparison?.strategies ?? [];
  const frontier = comparison?.frontier ?? [];
  if (strategies.length === 0 && frontier.length === 0) {
    container.innerHTML = `<div class="panel-sub">等待帕累托前沿计算...</div>`;
    return;
  }

  const allPoints = strategies.map((s) => ({
    id: s.strategy,
    strategy: s.strategy,
    label: SHORT_STRATEGY[s.strategy] ?? s.strategy,
    fullLabel: STRATEGY_LABELS[s.strategy] ?? s.strategy,
    loss: toNum(s.metrics.expected_loss_cny) ?? 0,
    cash: toNum(s.metrics.expected_cash_loss_cny) ?? 0,
    onTime: toNum(s.metrics.on_time_prob) ?? 0,
    strand: toNum(s.metrics.strand_prob) ?? 0,
    abort: toNum(s.metrics.abort_prob) ?? 0,
    isFrontier: false,
  }));

  const frontierPts = frontier
    .map((f) => ({
      id: f.policy_id,
      strategy: f.strategy,
      label: SHORT_STRATEGY[f.strategy] ?? f.label,
      fullLabel: f.label,
      loss: toNum(f.metrics.expected_loss_cny) ?? 0,
      cash: toNum(f.metrics.expected_cash_loss_cny) ?? 0,
      onTime: toNum(f.metrics.on_time_prob) ?? 0,
      strand: toNum(f.metrics.strand_prob) ?? 0,
      abort: toNum(f.metrics.abort_prob) ?? 0,
      isFrontier: true,
    }))
    .sort((a, b) => a.loss - b.loss);

  // Domain computed from BOTH actual minima and maxima so negative losses stay inside viewport
  const combinedLosses = [...allPoints, ...frontierPts].map((p) => p.loss);
  const rawMin = Math.min(...combinedLosses);
  const rawMax = Math.max(...combinedLosses);
  const spread = Math.max(100, rawMax - rawMin);
  const pad = Math.max(40, spread * 0.12);
  const minLoss = Math.floor((rawMin - pad) / 50) * 50;
  const maxLoss = Math.ceil((rawMax + pad) / 50) * 50;
  const spanLoss = Math.max(1, maxLoss - minLoss);

  const width = 520;
  const height = 250;
  const padLeft = 56;
  const padRight = 24;
  const padTop = 26;
  const padBottom = 40;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xOf = (loss) => {
    const clamped = Math.max(minLoss, Math.min(maxLoss, loss));
    return padLeft + ((clamped - minLoss) / spanLoss) * plotW;
  };
  const yOf = (prob) => padTop + plotH - Math.max(0, Math.min(1, prob)) * plotH;

  const parts = [];
  parts.push(
    `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="期望损失与准点率帕累托前沿">`
  );

  // Subtle ideal corner glow (top-left = low loss, high on-time)
  parts.push(
    `<rect x="${padLeft}" y="${padTop}" width="${(plotW * 0.32).toFixed(1)}" height="${(plotH * 0.34).toFixed(1)}" rx="6" fill="rgba(52,211,153,0.06)" />`
  );
  parts.push(
    `<text x="${padLeft + 6}" y="${padTop + 13}" fill="#34d399" font-size="9.5" opacity="0.85">↖ 最优方向（低损·高准点）</text>`
  );

  // Gridlines
  for (let i = 0; i <= 4; i += 1) {
    const p = i * 0.25;
    const y = yOf(p);
    parts.push(
      `<line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${padLeft + plotW}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" />`
    );
    parts.push(
      `<text x="${padLeft - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="10" class="mono">${Math.round(p * 100)}%</text>`
    );

    const lossVal = minLoss + (spanLoss * i) / 4;
    const x = xOf(lossVal);
    parts.push(
      `<line x1="${x.toFixed(1)}" y1="${padTop}" x2="${x.toFixed(1)}" y2="${padTop + plotH}" stroke="rgba(148,163,184,0.08)" />`
    );
    const anchor = i === 0 ? "start" : i === 4 ? "end" : "middle";
    const tickLabel = lossVal < 0 ? `-¥${Math.round(Math.abs(lossVal))}` : `¥${Math.round(lossVal)}`;
    parts.push(
      `<text x="${x.toFixed(1)}" y="${height - 16}" text-anchor="${anchor}" fill="#8b9bb4" font-size="10" class="mono">${tickLabel}</text>`
    );
  }

  // Zero-loss vertical guide when negative losses are present
  if (minLoss < 0 && maxLoss > 0) {
    const xZero = xOf(0);
    parts.push(
      `<line x1="${xZero.toFixed(1)}" y1="${padTop}" x2="${xZero.toFixed(1)}" y2="${padTop + plotH}" stroke="rgba(226,232,240,0.3)" stroke-dasharray="3 3" />`
    );
  }

  // Pareto frontier curve connecting non-dominated policies
  if (frontierPts.length >= 2) {
    const poly = frontierPts
      .map((p) => `${xOf(p.loss).toFixed(1)},${yOf(p.onTime).toFixed(1)}`)
      .join(" ");
    parts.push(
      `<polyline points="${poly}" fill="none" stroke="#22d3ee" stroke-width="2.2" stroke-dasharray="5 3" stroke-opacity="0.85" />`
    );
  }

  // Plot all strategy dots
  for (const pt of allPoints) {
    const x = xOf(pt.loss);
    const y = yOf(pt.onTime);
    const isSel = pt.strategy === selectedStrategy;
    const isOpt = pt.strategy === "OPTIMAL";
    const fill =
      pt.abort > 0
        ? "#a78bfa"
        : isOpt
          ? "#22d3ee"
          : pt.strand > 0.15
            ? "#fb7185"
            : "#fbbf24";
    const tip = `${pt.fullLabel} · 期望总损 ${formatCny(pt.loss)} (现金 ${formatCny(pt.cash)}) · 准点 ${formatPct(pt.onTime, 1)} · 滞留 ${formatPct(pt.strand, 1)}${pt.abort > 0 ? ` · 主动放弃 ${formatPct(pt.abort, 1)}` : ""}`;

    if (isSel) {
      parts.push(
        `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="10.5" fill="rgba(34,211,238,0.18)" stroke="#22d3ee" stroke-width="1.5" />`
      );
    }
    parts.push(
      `<circle class="pareto-dot" data-strategy="${escapeXml(pt.strategy)}" data-tip="${escapeXml(tip)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isOpt ? 6.5 : 5.2}" fill="${fill}" stroke="#070c14" stroke-width="1.5" style="cursor:pointer;" />`
    );

    const flipLeft = x > padLeft + plotW - 76;
    const flipDown = y < padTop + 26;
    const lx = flipLeft ? x - 9 : x + 9;
    const ly = flipDown ? y + 14 : y - 8;
    const anchor = flipLeft ? "end" : "start";
    parts.push(
      `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" fill="${isSel || isOpt ? "#f1f5f9" : "#94a3b8"}" font-size="10" font-weight="${isSel || isOpt ? "700" : "500"}">${escapeXml(pt.label)}</text>`
    );
  }

  // Highlight non-dominated Frontier diamonds
  for (const fp of frontierPts) {
    const x = xOf(fp.loss);
    const y = yOf(fp.onTime);
    const tip = `帕累托前沿: ${fp.fullLabel} · 期望损 ${formatCny(fp.loss)} · 准点 ${formatPct(fp.onTime, 1)} · 滞留 ${formatPct(fp.strand, 1)}`;
    parts.push(
      `<polygon class="pareto-dot" data-strategy="${escapeXml(fp.strategy)}" data-tip="${escapeXml(tip)}" points="${x.toFixed(1)},${(y - 6).toFixed(1)} ${(x + 6).toFixed(1)},${y.toFixed(1)} ${x.toFixed(1)},${(y + 6).toFixed(1)} ${(x - 6).toFixed(1)},${y.toFixed(1)}" fill="none" stroke="#34d399" stroke-width="1.8" style="cursor:pointer;" />`
    );
  }

  parts.push(
    `<text x="${padLeft + plotW / 2}" y="${height - 2}" text-anchor="middle" fill="#8b9bb4" font-size="9.5">期望总损失 (¥ CNY, 越左越优) · 绿菱形 = 帕累托非支配前沿（点击切换分析策略）</text>`
  );

  parts.push("</svg>");
  parts.push(`<div class="chart-tooltip" id="paretoTooltip"></div>`);
  container.innerHTML = parts.join("");

  const tooltip = container.querySelector("#paretoTooltip");
  container.querySelectorAll(".pareto-dot").forEach((el) => {
    el.addEventListener("mouseenter", (evt) => {
      if (!tooltip) return;
      tooltip.textContent = el.getAttribute("data-tip") ?? "";
      tooltip.classList.add("visible");
      const rect = container.getBoundingClientRect();
      tooltip.style.left = `${Math.min(rect.width - 240, Math.max(8, evt.clientX - rect.left + 10))}px`;
      tooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 48)}px`;
    });
    el.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.classList.remove("visible");
    });
    el.addEventListener("click", () => {
      const strat = el.getAttribute("data-strategy");
      if (strat && onSelectStrategy) onSelectStrategy(strat);
    });
  });
}
