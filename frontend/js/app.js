/**
 * TripGuard (行程防崩盾) — Main Control-Room SPA Controller
 * Zero-build modular Vanilla ES6 application, 100% offline.
 * Enforces selection-generation guards across all async operations, preserves active
 * preview drafts and kappa overrides cleanly, and keeps persisted CAS counters separate.
 */

import {
  ApiError,
  compareStrategies,
  evaluateItinerary,
  getBenchmarkSummary,
  getFeeCliff,
  getHealth,
  getScenario,
  listScenarios,
  replanItinerary,
  reportDisruption,
} from "./api.js";
import { renderCliffChart } from "./cliff-chart.js";
import { createCopilotController } from "./copilot.js";
import { renderParetoChart } from "./pareto-chart.js";
import { renderPmfChart } from "./pmf-chart.js";
import {
  BREAKDOWN_FIELDS,
  RECOMMENDATION_META,
  REGIME_COLORS,
  REGIME_LABELS,
  SCENARIO_PRESET_TAGS,
  STRATEGY_LABELS,
  addMinutesUtc,
  buildMutationPayload,
  buildReadSource,
  createStore,
  formatCny,
  formatLocalTime,
  formatPct,
  generateId,
  hasActivePersistedPlan,
  minutesBetween,
  toNum,
} from "./state.js";
import { renderTimeline } from "./timeline.js";

const store = createStore();
let kappaDebounceTimer = null;
let activeFetchAbort = null;

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setBanner(banner) {
  store.setState({ banner });
}

function nextFetchSignal() {
  if (activeFetchAbort) {
    activeFetchAbort.abort();
  }
  activeFetchAbort = new AbortController();
  return activeFetchAbort.signal;
}

function findStrategyResult(comparison, strategyName) {
  const list = comparison?.strategies ?? [];
  return (
    list.find((s) => s.strategy === strategyName) ??
    list.find((s) => s.strategy === "OPTIMAL") ??
    list[0] ??
    null
  );
}

/**
 * Computes itinerary-aware, schema-valid live disruption events from the active Trip DTO.
 */
function buildSmartDisruption(kind, trip) {
  if (!trip) return null;
  const now = trip.now;
  const horizonAt = trip.horizon_at;

  if (kind === "delay") {
    const ticketLeg = (trip.legs ?? []).find((l) => l.id === trip.ticket_leg_id);
    const primarySvc = ticketLeg?.services?.[0];
    if (!primarySvc) return null;
    return {
      label: `正班 ${primarySvc.id} 延误 +25m`,
      events: [
        {
          id: generateId("ev_delay"),
          at: now,
          kind: "delay",
          service_id: primarySvc.id,
          delay_min: 25,
        },
      ],
    };
  }

  if (kind === "signal") {
    const observedSignalIds = new Set(
      (trip.observations ?? [])
        .filter((o) => o.kind === "signal")
        .map((o) => o.signal_id)
    );
    const nextSig = (trip.signals ?? []).find((s) => !observedSignalIds.has(s.id));
    if (!nextSig || !Array.isArray(nextSig.law) || nextSig.law.length === 0) {
      return null;
    }
    const sortedPoints = [...nextSig.law]
      .filter((mp) => (mp.p ?? []).some((prob) => (toNum(prob) ?? 0) > 0))
      .sort((a, b) => a.value - b.value);
    const chosen = sortedPoints[sortedPoints.length - 1];
    if (!chosen) return null;

    const events = [];
    const targetAt = Date.parse(nextSig.at) > Date.parse(now) ? nextSig.at : now;
    if (Date.parse(targetAt) > Date.parse(now)) {
      events.push({
        id: generateId("ev_clk"),
        at: targetAt,
        kind: "clock",
      });
    }
    events.push({
      id: generateId("ev_sig"),
      at: targetAt,
      kind: "signal",
      signal_id: nextSig.id,
      value: chosen.value,
    });
    return {
      label: `枢纽信号 ${nextSig.id}=${chosen.value}`,
      events,
    };
  }

  if (kind === "position") {
    const finishedLegIds = new Set(
      (trip.observations ?? [])
        .filter((o) => o.kind === "position" && o.status === "finished")
        .map((o) => o.leg_id)
    );
    const feeder = (trip.legs ?? []).find(
      (l) => !Array.isArray(l.services) && !finishedLegIds.has(l.id)
    );
    if (!feeder || !Array.isArray(feeder.duration) || feeder.duration.length === 0) {
      return null;
    }
    const maxDur = Math.max(...feeder.duration.map((mp) => mp.value));
    const startedAt = feeder.start_after ?? trip.origin_at;
    const currentElapsed = minutesBetween(startedAt, now);
    const desiredElapsed =
      currentElapsed > 0 ? currentElapsed + 5 : Math.max(1, Math.floor(maxDur * 0.45));
    const safeElapsed = Math.min(maxDur - 1, Math.max(1, desiredElapsed));
    if (safeElapsed <= 0 || safeElapsed >= maxDur) return null;

    let targetAt = addMinutesUtc(startedAt, safeElapsed);
    if (Date.parse(targetAt) < Date.parse(now)) {
      return null;
    }
    if (Date.parse(targetAt) > Date.parse(horizonAt)) {
      targetAt = horizonAt;
    }

    const events = [];
    if (Date.parse(targetAt) > Date.parse(now)) {
      events.push({
        id: generateId("ev_clk"),
        at: targetAt,
        kind: "clock",
      });
    }
    events.push({
      id: generateId("ev_pos"),
      at: targetAt,
      kind: "position",
      leg_id: feeder.id,
      status: "moving",
      started_at: startedAt,
    });
    return {
      label: `接驳 ${feeder.id} 在途 ${safeElapsed}m`,
      events,
    };
  }

  if (kind === "clock") {
    const remaining = minutesBetween(now, horizonAt);
    if (remaining <= 0) return null;
    const step = Math.min(15, remaining);
    const targetAt = addMinutesUtc(now, step);
    return {
      label: `推进时钟 +${step}m`,
      events: [
        {
          id: generateId("ev_clock"),
          at: targetAt,
          kind: "clock",
        },
      ],
    };
  }

  return null;
}

// ==================== Async Engine Loaders (Generation & Sequence Guarded) ====================

async function refreshAnalytics({ kappaOverride = undefined } = {}) {
  const opGen = store.getSelectionGen();
  const seq = store.nextAnalysisSeq();
  const signal = nextFetchSignal();
  const state = store.getState();
  const kappa = kappaOverride ?? state.kappa;
  const source = buildReadSource({ ...state, kappa });

  store.setState({ loading: true });

  try {
    const [comparison, feeCliff, baselineEval] = await Promise.all([
      compareStrategies({ ...source, kappa }, signal),
      getFeeCliff({ ...source, kappa }, signal),
      evaluateItinerary({ ...source, kappa: 0.0, strategy: "HOLD_FOREVER" }, signal),
    ]);

    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(seq)) return;

    store.registerSnapshotDoc("compare_strategies", comparison);
    store.registerSnapshotDoc("fee_cliff", feeCliff);
    store.registerSnapshotDoc("evaluate_itinerary", baselineEval);

    store.setState((prev) => ({
      ...prev,
      loading: false,
      kappa,
      comparison,
      feeCliff,
      baselineEvaluation: baselineEval,
      version: comparison.version ?? prev.version,
      persistedVersion: prev.draftPreviewActive
        ? prev.persistedVersion
        : (comparison.version ?? prev.persistedVersion),
      planId: prev.draftPreviewActive
        ? prev.planId
        : (comparison.version?.plan_id ?? prev.planId),
    }));
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(seq)) return;
    store.setState({ loading: false });
    handleApiError(err, "策略评估失败");
  }
}

async function selectScenario(scenarioId) {
  window.clearTimeout(kappaDebounceTimer);
  copilot.cancelActiveRequest();
  const opGen = store.bumpSelectionGen();
  const seq = store.nextAnalysisSeq();
  const signal = nextFetchSignal();

  const emptyVer = {
    plan_id: null,
    revision: 0,
    state_seq: 0,
    based_on_state_seq: null,
    stale: false,
    snapshot_id: "—",
  };

  store.setState({
    loading: true,
    scenarioId,
    planId: null,
    draftPreviewActive: false,
    lastDisruption: null,
    lastSubmittedEventBatch: null,
    banner: null,
    activeEvidence: null,
    selectedStrategy: "OPTIMAL",
    version: emptyVer,
    persistedVersion: emptyVer,
  });

  try {
    const detail = await getScenario(scenarioId, signal);
    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(seq)) return;

    const defaultKappa = toNum(detail.trip?.kappa) ?? 0.8;
    const [comparison, feeCliff, baselineEval] = await Promise.all([
      compareStrategies({ scenario_id: scenarioId, kappa: defaultKappa }, signal),
      getFeeCliff({ scenario_id: scenarioId, kappa: defaultKappa }, signal),
      evaluateItinerary({ scenario_id: scenarioId, kappa: 0.0, strategy: "HOLD_FOREVER" }, signal),
    ]);

    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(seq)) return;

    store.registerSnapshotDoc("compare_strategies", comparison);
    store.registerSnapshotDoc("fee_cliff", feeCliff);
    store.registerSnapshotDoc("evaluate_itinerary", baselineEval);

    store.setState({
      loading: false,
      scenarioId,
      scenarioMeta: { title: detail.title, description: detail.description },
      scenarioTrip: detail.trip,
      trip: detail.trip,
      draftPreviewActive: false,
      kappa: defaultKappa,
      comparison,
      feeCliff,
      baselineEvaluation: baselineEval,
      version: comparison.version,
      persistedVersion: comparison.version,
      planId: comparison.version?.plan_id ?? null,
    });
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(seq)) return;
    store.setState({ loading: false });
    handleApiError(err, "加载场景失败");
  }
}

async function injectDisruption(events, label) {
  const opGen = store.getSelectionGen();
  const opSeq = store.nextAnalysisSeq();
  const signal = nextFetchSignal();
  const state = store.getState();
  const payload = buildMutationPayload(state, events, state.persistMode);
  store.setState({ loading: true, banner: null });

  try {
    const res = await reportDisruption(payload, signal);
    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(opSeq)) return;

    store.registerSnapshotDoc("report_disruption", res);
    if (res.evaluation) {
      store.registerSnapshotDoc("evaluate_itinerary", res.evaluation);
    }

    const persisted = Boolean(res.persisted);
    const replayedCount = (res.replayed_event_ids ?? []).length;
    const acceptedCount = (res.accepted_event_ids ?? []).length;
    const nextTrip = res.trip ?? state.trip;

    store.setState((prev) => ({
      ...prev,
      loading: false,
      lastDisruption: res,
      lastSubmittedEventBatch: { events, label },
      trip: nextTrip,
      draftPreviewActive: persisted ? false : true,
      version: res.version ?? prev.version,
      persistedVersion: persisted ? (res.version ?? prev.persistedVersion) : prev.persistedVersion,
      planId: persisted ? (res.version?.plan_id ?? prev.planId) : prev.planId,
      banner: {
        kind: "info",
        message: persisted
          ? `已持久化事件「${label}」· 新接纳 ${acceptedCount} 条 · 幂等重放 ${replayedCount} 条 · state_seq=${res.version.state_seq}`
          : `沙箱预览「${label}」（persist=false 未修改存储）· 预览准点率 ${formatPct(res.evaluation?.result?.metrics?.on_time_prob, 1)}`,
      },
    }));

    if (persisted) {
      await refreshAnalytics();
    } else if (nextTrip) {
      const kappa = store.getState().kappa;
      const previewTrip = { ...nextTrip, kappa };
      const [comparison, feeCliff, baselineEval] = await Promise.all([
        compareStrategies({ trip: previewTrip, kappa }, signal),
        getFeeCliff({ trip: previewTrip, kappa }, signal),
        evaluateItinerary({ trip: previewTrip, kappa: 0.0, strategy: "HOLD_FOREVER" }, signal),
      ]);
      if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(opSeq)) return;

      store.registerSnapshotDoc("compare_strategies", comparison);
      store.registerSnapshotDoc("fee_cliff", feeCliff);
      store.registerSnapshotDoc("evaluate_itinerary", baselineEval);

      store.setState((prev) => ({
        ...prev,
        trip: previewTrip,
        draftPreviewActive: true,
        comparison,
        feeCliff,
        baselineEvaluation: baselineEval,
        version: comparison.version ?? prev.version,
      }));
    }
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (store.getSelectionGen() !== opGen) return;
    store.setState({ loading: false });
    handleApiError(err, `注入事件「${label}」失败`);
  }
}

async function triggerReplan(events = []) {
  const opGen = store.getSelectionGen();
  const opSeq = store.nextAnalysisSeq();
  const signal = nextFetchSignal();
  const state = store.getState();
  const payload = buildMutationPayload(state, events, state.persistMode);
  store.setState({ loading: true, banner: null });

  try {
    const res = await replanItinerary(payload, signal);
    if (store.getSelectionGen() !== opGen || !store.isCurrentAnalysisSeq(opSeq)) return;

    store.registerSnapshotDoc("replan", res);
    if (res.comparison) store.registerSnapshotDoc("compare_strategies", res.comparison);
    if (res.fee_cliff) store.registerSnapshotDoc("fee_cliff", res.fee_cliff);

    const persisted = Boolean(res.persisted);
    const effectiveKappa = toNum(res.trip?.kappa) ?? state.kappa;

    store.setState((prev) => ({
      ...prev,
      loading: false,
      trip: res.trip ?? prev.trip,
      kappa: effectiveKappa,
      draftPreviewActive: persisted ? false : prev.draftPreviewActive || Boolean(payload.trip),
      comparison: res.comparison ?? prev.comparison,
      feeCliff: res.fee_cliff ?? prev.feeCliff,
      version: persisted
        ? (res.version ?? prev.version)
        : (res.comparison?.version ?? res.version ?? prev.version),
      persistedVersion: persisted ? (res.version ?? prev.persistedVersion) : prev.persistedVersion,
      planId: persisted ? (res.version?.plan_id ?? prev.planId) : prev.planId,
      banner: {
        kind: "info",
        message: persisted
          ? `重规划已原子提交 (CAS) · rev=${res.version.revision}, seq=${res.version.state_seq} · 建议 ${res.comparison?.policy?.recommendation}`
          : `重规划预览完成 (persist=false, κ=${effectiveKappa.toFixed(2)}) · 建议 ${res.comparison?.policy?.recommendation}`,
      },
    }));
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (store.getSelectionGen() !== opGen) return;
    store.setState({ loading: false });
    handleApiError(err, "重规划失败");
  }
}

async function loadBenchmarks() {
  const state = store.getState();
  if (state.benchmark) return;
  store.setState({ loading: true });
  try {
    const benchmark = await getBenchmarkSummary();
    store.setState({ loading: false, benchmark });
  } catch (err) {
    store.setState({ loading: false });
    handleApiError(err, "加载基准实验室数据失败");
  }
}

function handleApiError(err, prefix) {
  if (err instanceof ApiError && err.code === "PLAN_CONFLICT") {
    const d = err.details ?? {};
    setBanner({
      kind: "warn",
      code: err.code,
      details: d,
      message: `${prefix}: 发生 CAS 版本冲突 (409 PLAN_CONFLICT) · 服务端最新 rev=${d.actual_revision ?? "?"}, seq=${d.actual_state_seq ?? "?"}。请点击同步最新快照后重试。`,
    });
    return;
  }
  const code = err instanceof ApiError ? ` [${err.code}]` : "";
  setBanner({
    kind: "error",
    code: err instanceof ApiError ? err.code : "ERROR",
    message: `${prefix}${code}: ${err?.message ?? String(err)}`,
  });
}

// ==================== DOM Renderers ====================

function renderHeader(state) {
  const tz = state.trip?.timezone ?? "Asia/Shanghai";
  const scenarioEl = $("hdrScenario");
  const clockEl = $("hdrClock");
  const snapEl = $("hdrSnapshot");
  const casEl = $("hdrCas");
  const staleEl = $("hdrStale");
  const offlineEl = $("hdrOffline");

  if (scenarioEl) {
    const preset = SCENARIO_PRESET_TAGS[state.scenarioId];
    const baseText = preset ? `${preset.code} · ${preset.tag}` : state.scenarioId;
    scenarioEl.textContent = state.draftPreviewActive ? `${baseText} [预览草稿]` : baseText;
  }
  if (clockEl) {
    clockEl.textContent = state.trip?.now
      ? `${formatLocalTime(state.trip.now, tz, true)} (${tz})`
      : "—";
  }
  if (snapEl) {
    snapEl.textContent = state.version?.snapshot_id ?? "—";
  }
  if (casEl) {
    const cas = state.persistedVersion ?? state.version;
    const rev = cas?.revision ?? 0;
    const seq = cas?.state_seq ?? 0;
    const active = hasActivePersistedPlan(state);
    casEl.textContent = active
      ? `${state.planId} (rev ${rev}, seq ${seq})`
      : `场景态 (rev ${rev}, seq ${seq})`;
    casEl.parentElement?.classList.toggle("plan-active", active);
  }
  if (staleEl) {
    const isStale = Boolean(state.persistedVersion?.stale ?? state.version?.stale);
    staleEl.style.display = isStale ? "inline-flex" : "none";
  }
  if (offlineEl) {
    const ok = state.health?.status === "ok";
    offlineEl.innerHTML = `<span class="status-dot"></span> ${ok ? "offline-ready · v" + escapeHtml(state.health.version) : "offline-ready"}`;
  }
}

function renderBanner(state) {
  const el = $("globalBanner");
  if (!el) return;
  if (!state.banner) {
    el.className = "alert-banner hidden";
    el.innerHTML = "";
    return;
  }
  el.className = `alert-banner ${state.banner.kind}`;
  const conflictBtn =
    state.banner.code === "PLAN_CONFLICT"
      ? `<button type="button" class="btn btn-sm btn-amber" id="syncConflictBtn">同步最新快照</button>`
      : "";
  el.innerHTML = `
    <span>${escapeHtml(state.banner.message)}</span>
    <div style="display:flex;gap:8px;align-items:center;">
      ${conflictBtn}
      <button type="button" class="btn btn-sm" id="dismissBannerBtn">忽略</button>
    </div>
  `;
  const dismiss = $("dismissBannerBtn");
  if (dismiss) dismiss.addEventListener("click", () => setBanner(null));
  const syncBtn = $("syncConflictBtn");
  if (syncBtn) {
    syncBtn.addEventListener("click", () => {
      setBanner(null);
      store.setState({ draftPreviewActive: false });
      refreshAnalytics();
    });
  }
}

function renderScenarioBar(state) {
  const bar = $("scenarioBar");
  if (!bar) return;
  const items = state.scenarios ?? [];
  if (items.length === 0) return;

  bar.innerHTML = items
    .map((sc) => {
      const preset = SCENARIO_PRESET_TAGS[sc.scenario_id] ?? {
        code: sc.scenario_id,
        rec: "HOLD",
        tag: "",
      };
      const isActive = sc.scenario_id === state.scenarioId;
      return `
        <button type="button" class="scenario-card ${isActive ? "active" : ""}" data-scenario-id="${escapeHtml(sc.scenario_id)}">
          <div class="scenario-card-head">
            <span class="scenario-code mono">${escapeHtml(preset.code)}</span>
            <span class="scenario-badge rec-${escapeHtml(preset.rec.toLowerCase())} mono">${escapeHtml(preset.rec)}</span>
          </div>
          <div class="scenario-title">${escapeHtml(sc.title)}</div>
          <div class="scenario-sub">${escapeHtml(sc.subtitle)}</div>
        </button>
      `;
    })
    .join("");

  bar.querySelectorAll(".scenario-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = btn.getAttribute("data-scenario-id");
      if (sid) selectScenario(sid);
    });
  });
}

function renderHero(state) {
  const comparison = state.comparison;
  const policy = comparison?.policy;
  const trip = state.trip;
  if (!policy || !trip) return;

  const tz = trip.timezone ?? "Asia/Shanghai";
  const rec = policy.recommendation ?? "HOLD";
  const recMeta = RECOMMENDATION_META[rec] ?? { zh: rec, en: rec, summary: "" };
  const metrics = policy.metrics;

  const recChip = $("heroRecChip");
  if (recChip) {
    recChip.className = `rec-chip ${rec}`;
    recChip.textContent = `${recMeta.zh} (${rec})`;
  }
  if ($("heroHeadline")) {
    $("heroHeadline").textContent = state.scenarioMeta?.title ?? recMeta.zh;
  }
  if ($("heroDesc")) {
    $("heroDesc").textContent = recMeta.summary;
  }

  const cliffAt = policy.decision_cliff_at;
  if ($("heroCliffTime")) {
    $("heroCliffTime").textContent = cliffAt ? formatLocalTime(cliffAt, tz) : "无悬崖";
  }
  if ($("heroCliffSub")) {
    if (cliffAt) {
      const diff = minutesBetween(trip.now, cliffAt);
      $("heroCliffSub").textContent =
        diff > 0
          ? `距当前 ${diff} 分钟后触及费率跃升`
          : diff === 0
            ? "已到决策窗口，需立即处置"
            : "已越过关键窗口";
    } else {
      $("heroCliffSub").textContent = "后续区间无有效费率跃升";
    }
  }

  if ($("kpiExpectedLoss")) $("kpiExpectedLoss").textContent = formatCny(metrics.expected_loss_cny);
  if ($("kpiCashLoss")) $("kpiCashLoss").textContent = formatCny(metrics.expected_cash_loss_cny);
  if ($("kpiOnTime")) {
    const onTime = toNum(metrics.on_time_prob) ?? 0;
    $("kpiOnTime").textContent = formatPct(onTime, 1);
    $("kpiOnTime").className = `kpi-value mono ${onTime >= 0.75 ? "good" : onTime >= 0.4 ? "warn" : "danger"}`;
  }
  if ($("kpiStrand")) {
    const strand = toNum(metrics.strand_prob) ?? 0;
    const abort = toNum(metrics.abort_prob) ?? 0;
    $("kpiStrand").textContent =
      abort > 0 && strand > 0
        ? `滞留 ${formatPct(strand, 1)} · 放弃 ${formatPct(abort, 1)}`
        : abort > 0
          ? `放弃 ${formatPct(abort, 1)}`
          : formatPct(strand, 1);
    $("kpiStrand").className = `kpi-value mono ${abort > 0 ? "warn" : strand > 0.1 ? "danger" : "good"}`;
  }
  if ($("kpiSavings")) {
    const vsHold = toNum(policy.savings_vs_hold_cny) ?? 0;
    $("kpiSavings").textContent = formatCny(vsHold, { signed: true });
    $("kpiSavings").className = `kpi-value mono ${vsHold > 0 ? "cyan" : ""}`;
  }
  if ($("kpiSavingsSub")) {
    const vsPanic = toNum(policy.savings_vs_panic_cny);
    $("kpiSavingsSub").textContent =
      vsPanic !== null ? `较恐慌改签省 ${formatCny(vsPanic, { signed: true })}` : "相对一直硬扛原票";
  }

  const abortNotice = $("abortNotice");
  if (abortNotice) {
    const abortP = toNum(metrics.abort_prob) ?? 0;
    if (abortP > 0) {
      abortNotice.classList.remove("hidden");
      abortNotice.textContent = `止损说明：当前策略含主动放弃概率 ${formatPct(abortP, 1)}（非准点到达）。该建议用于提前保住退票与酒店免费退订残值，系统不会代操作任何真实商业票务。`;
    } else {
      abortNotice.classList.add("hidden");
    }
  }

  const strat = findStrategyResult(comparison, state.selectedStrategy);
  renderBreakdown(strat);
}

function renderBreakdown(strat) {
  const bar = $("breakdownBar");
  const legend = $("breakdownLegend");
  const title = $("breakdownTitle");
  const totalEl = $("breakdownTotal");
  if (!bar || !legend || !strat?.breakdown) return;

  const bd = strat.breakdown;
  const items = BREAKDOWN_FIELDS.map((f) => ({
    ...f,
    value: toNum(bd[f.key]) ?? 0,
  }));

  const positiveSum = items.reduce((acc, it) => acc + Math.max(0, it.value), 0);
  const netSum = items.reduce((acc, it) => acc + it.value, 0);

  if (title) {
    title.textContent = `损失审计拆解 · ${STRATEGY_LABELS[strat.strategy] ?? strat.strategy}`;
  }
  if (totalEl) {
    totalEl.textContent = `分项合计 ${formatCny(netSum)} · 效用总损 ${formatCny(strat.metrics.expected_loss_cny)} · 现金净损 ${formatCny(strat.metrics.expected_cash_loss_cny)}`;
  }

  bar.innerHTML =
    positiveSum > 0
      ? items
          .filter((it) => it.value > 0.001)
          .map((it) => {
            const pct = (it.value / positiveSum) * 100;
            return `<div class="breakdown-seg" style="width:${pct.toFixed(2)}%;background:${it.color};" title="${escapeHtml(it.label)}: ${formatCny(it.value)}"></div>`;
          })
          .join("")
      : `<div class="breakdown-seg" style="width:100%;background:rgba(148,163,184,0.2);"></div>`;

  legend.innerHTML = items
    .filter((it) => Math.abs(it.value) > 0.001)
    .map(
      (it) => `
      <span class="legend-item">
        <span class="legend-swatch" style="background:${it.color};"></span>
        <span>${escapeHtml(it.label)}</span>
        <strong class="mono">${formatCny(it.value, { signed: it.value < 0 })}</strong>
      </span>
    `
    )
    .join("");
}

function renderPosteriorAndControls(state) {
  const slider = $("kappaSlider");
  const readout = $("kappaReadout");
  if (slider && Math.abs(Number(slider.value) - state.kappa) > 1e-4) {
    slider.value = state.kappa.toFixed(2);
  }
  if (readout) {
    readout.textContent = `κ = ${state.kappa.toFixed(2)}`;
  }

  const post = state.comparison?.posterior;
  const host = $("posteriorBars");
  const sevBadge = $("severeRiskReadout");
  if (post && host) {
    const regimes = post.regimes ?? ["calm", "mild", "moderate", "severe", "extreme"];
    const prior = post.prior ?? [];
    const posterior = post.posterior ?? [];
    const severeExtremePrior = (toNum(prior[3]) ?? 0) + (toNum(prior[4]) ?? 0);
    const severeExtremePost = (toNum(posterior[3]) ?? 0) + (toNum(posterior[4]) ?? 0);
    if (sevBadge) {
      sevBadge.textContent = `严重+极端: ${formatPct(severeExtremePrior, 1)} → ${formatPct(severeExtremePost, 1)}`;
    }
    host.innerHTML = regimes
      .map((reg, idx) => {
        const pVal = toNum(posterior[idx]) ?? 0;
        const prVal = toNum(prior[idx]) ?? 0;
        const col = REGIME_COLORS[reg] ?? "#22d3ee";
        return `
          <div class="regime-col">
            <div class="regime-name">
              <span>${escapeHtml(REGIME_LABELS[reg] ?? reg)}</span>
              <span class="mono" style="opacity:0.65;">${formatPct(prVal, 0)}</span>
            </div>
            <div class="regime-track">
              <div class="regime-fill" style="width:${(pVal * 100).toFixed(1)}%;background:${col};"></div>
            </div>
            <div class="regime-val mono">${formatPct(pVal, 1)}</div>
          </div>
        `;
      })
      .join("");
  }

  const trip = state.trip;
  const sigPreview = buildSmartDisruption("signal", trip);
  const posPreview = buildSmartDisruption("position", trip);
  const delayPreview = buildSmartDisruption("delay", trip);
  const clkPreview = buildSmartDisruption("clock", trip);

  const btnSignal = $("btnInjectSignal");
  if (btnSignal) {
    btnSignal.disabled = state.loading || !sigPreview;
    btnSignal.textContent = sigPreview ? `⚡ ${sigPreview.label}` : "⚡ 预设信号均已观测";
  }
  const btnPos = $("btnInjectPosition");
  if (btnPos) {
    btnPos.disabled = state.loading || !posPreview;
    btnPos.textContent = posPreview ? `🚇 ${posPreview.label}` : "🚇 接驳段已完成";
  }
  const btnDelay = $("btnInjectDelay");
  if (btnDelay) {
    btnDelay.disabled = state.loading || !delayPreview;
  }
  const btnClock = $("btnInjectClock");
  if (btnClock) {
    btnClock.disabled = state.loading || !clkPreview;
  }
  const btnReplay = $("btnReplayLastEvent");
  if (btnReplay) {
    btnReplay.disabled = state.loading || !state.lastSubmittedEventBatch || !state.persistMode;
  }
  const persistToggle = $("persistToggle");
  if (persistToggle) {
    persistToggle.checked = state.persistMode;
  }
  const eventLine = $("eventStatusLine");
  if (eventLine) {
    const obsCount = (trip?.observations ?? []).length;
    const cas = state.persistedVersion ?? state.version;
    const casMode = state.persistMode
      ? hasActivePersistedPlan(state)
        ? `CAS 更新计划 ${state.planId} (rev=${cas.revision}, seq=${cas.state_seq})`
        : "CAS 首次写入将自动创建计划 (rev=0, seq=0)"
      : state.draftPreviewActive
        ? "只读沙箱预览草稿已激活 (persist=false)"
        : "只读沙箱预览 (persist=false)";
    eventLine.innerHTML = `<span>已记录观测: <strong class="mono">${obsCount}</strong> 条</span><span class="mono">${escapeHtml(casMode)}</span>`;
  }
}

function renderStrategyTable(state) {
  const tbody = $("strategyTableBody");
  if (!tbody) return;
  const strategies = state.comparison?.strategies ?? [];
  if (strategies.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="panel-sub">加载策略矩阵中...</td></tr>`;
    return;
  }

  tbody.innerHTML = strategies
    .map((s) => {
      const m = s.metrics;
      const isSelected = s.strategy === state.selectedStrategy;
      const isOpt = s.strategy === "OPTIMAL";
      return `
        <tr class="${isSelected ? "row-selected" : ""} ${isOpt ? "row-optimal" : ""}" data-strategy="${escapeHtml(s.strategy)}" style="cursor:pointer;">
          <td>${escapeHtml(STRATEGY_LABELS[s.strategy] ?? s.strategy)}</td>
          <td class="mono">${formatCny(m.expected_loss_cny)}</td>
          <td class="mono">${formatCny(m.expected_cash_loss_cny)}</td>
          <td class="mono" style="color:var(--accent-emerald);">${formatPct(m.on_time_prob, 1)}</td>
          <td class="mono" style="color:var(--accent-amber);">${formatPct(m.late_prob, 1)}</td>
          <td class="mono" style="color:var(--accent-rose);">${formatPct(m.strand_prob, 1)}</td>
          <td class="mono">${formatPct(m.abort_prob, 1)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-strategy]").forEach((row) => {
    row.addEventListener("click", () => {
      const strat = row.getAttribute("data-strategy");
      if (strat) store.setState({ selectedStrategy: strat });
    });
  });
}

function renderCharts(state) {
  const activeStrat = findStrategyResult(state.comparison, state.selectedStrategy);
  const holdBaseline =
    state.baselineEvaluation?.result ??
    findStrategyResult(state.comparison, "HOLD_FOREVER");

  renderTimeline($("timelineChart"), {
    trip: state.trip,
    strategyResult: activeStrat,
    policy: state.comparison?.policy,
  });

  renderPmfChart($("pmfChart"), {
    trip: state.trip,
    strategyResult: activeStrat,
    baselineResult: holdBaseline,
    strategyLabel: STRATEGY_LABELS[activeStrat?.strategy] ?? activeStrat?.strategy,
  });

  renderCliffChart($("cliffChart"), {
    trip: state.trip,
    feeCliff: state.feeCliff,
  });

  renderParetoChart($("paretoChart"), {
    comparison: state.comparison,
    selectedStrategy: state.selectedStrategy,
    onSelectStrategy: (strat) => store.setState({ selectedStrategy: strat }),
  });
}

function renderBenchmarkView(state) {
  const controlSec = $("controlView");
  const benchSec = $("benchmarkView");
  if (controlSec) controlSec.classList.toggle("hidden", state.activeView !== "control");
  if (benchSec) benchSec.classList.toggle("hidden", state.activeView !== "benchmark");

  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.getAttribute("data-view") === state.activeView);
  });

  if (state.activeView !== "benchmark") return;

  const bench = state.benchmark;
  const tbody = $("benchTableBody");
  if (!bench) {
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="8" class="panel-sub">正在运行/加载可复现基准数据 (seed=20261231)...</td></tr>`;
    }
    return;
  }

  const stressDp = (bench.rows ?? []).find(
    (r) => r.cohort === "stress" && r.model === "fee_cliff_optimal_stopping"
  );
  const stressHold = (bench.rows ?? []).find(
    (r) => r.cohort === "stress" && r.model === "hold_forever"
  );
  const stressIndep = (bench.rows ?? []).find(
    (r) => r.cohort === "stress" && r.model === "independent_kappa_0"
  );

  if ($("benchSyntheticBadge")) {
    $("benchSyntheticBadge").textContent = bench.synthetic
      ? `synthetic_ground_truth · seed=${bench.seed} · MC N=${bench.monte_carlo_n.toLocaleString("en-US")}`
      : `seed=${bench.seed}`;
  }
  if ($("benchKpiSaving")) {
    $("benchKpiSaving").textContent = formatCny(stressDp?.mean_saving_cny, { signed: true });
  }
  if ($("benchKpiLoss")) {
    $("benchKpiLoss").textContent = `${formatCny(stressDp?.mean_loss_cny)} vs ${formatCny(stressHold?.mean_loss_cny)}`;
  }
  if ($("benchKpiCalib")) {
    const dpEce = toNum(stressDp?.ece);
    const holdEce = toNum(stressHold?.ece);
    const indepEce = toNum(stressIndep?.ece);
    const primaryEce = dpEce !== null ? dpEce : holdEce;
    $("benchKpiCalib").textContent =
      primaryEce !== null && indepEce !== null
        ? `ECE ${primaryEce.toFixed(4)} vs ${indepEce.toFixed(4)}`
        : "—";
  }
  if ($("benchKpiMass")) {
    $("benchKpiMass").textContent = `${(toNum(bench.max_mass_error) ?? 0).toExponential(2)} / MC ${(toNum(bench.max_mc_on_time_error) ?? 0).toFixed(4)}`;
  }

  if (tbody) {
    tbody.innerHTML = (bench.rows ?? [])
      .map(
        (r) => `
        <tr class="${r.model === "fee_cliff_optimal_stopping" ? "row-optimal" : ""}">
          <td class="mono">${escapeHtml(r.cohort)} (${r.sample_count})</td>
          <td class="mono">${escapeHtml(r.model)}</td>
          <td class="mono">${formatCny(r.mean_loss_cny)}</td>
          <td class="mono">${formatPct(r.mean_on_time_prob, 2)}</td>
          <td class="mono">${formatPct(r.mean_strand_prob, 2)}</td>
          <td class="mono">${toNum(r.brier) !== null ? Number(r.brier).toFixed(6) : "—"}</td>
          <td class="mono">${toNum(r.ece) !== null ? Number(r.ece).toFixed(6) : "—"}</td>
          <td class="mono" style="color:var(--accent-cyan);">${formatCny(r.mean_saving_cny, { signed: true })}</td>
        </tr>
      `
      )
      .join("");
  }

  const goldenGrid = $("benchGoldenGrid");
  if (goldenGrid && (state.scenarios ?? []).length > 0) {
    goldenGrid.innerHTML = state.scenarios
      .map((sc) => {
        const preset = SCENARIO_PRESET_TAGS[sc.scenario_id] ?? { code: sc.scenario_id, rec: "", tag: "" };
        return `
          <div class="bench-golden-card">
            <div class="scenario-card-head">
              <span class="scenario-code mono">${escapeHtml(preset.code)} · ${escapeHtml(sc.scenario_id)}</span>
              <span class="scenario-badge rec-${escapeHtml(preset.rec.toLowerCase())} mono">${escapeHtml(preset.rec)}</span>
            </div>
            <div class="scenario-title">${escapeHtml(sc.title)}</div>
            <div class="panel-sub">${escapeHtml(sc.subtitle)}</div>
            <div style="margin-top:4px;">
              <button type="button" class="btn btn-sm btn-primary bench-open-case" data-scenario-id="${escapeHtml(sc.scenario_id)}">在调度台打开此案例</button>
            </div>
          </div>
        `;
      })
      .join("");

    goldenGrid.querySelectorAll(".bench-open-case").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.getAttribute("data-scenario-id");
        store.setState({ activeView: "control" });
        if (sid) selectScenario(sid);
      });
    });
  }
}

// ==================== Bootstrap & Event Wiring ====================

const copilot = createCopilotController({
  store,
  elements: {
    promptsContainer: $("copilotPrompts"),
    messagesContainer: $("copilotMessages"),
    evidenceInspector: $("evidenceInspector"),
    form: $("copilotForm"),
    input: $("copilotInput"),
    streamToggle: $("copilotStreamToggle"),
    replanBtn: $("copilotReplanBtn"),
  },
  onSyncComparison: (comparison, capturedContext) => {
    const curr = store.getState();
    if (
      !capturedContext ||
      store.getSelectionGen() !== capturedContext.selectionGen ||
      curr.scenarioId !== capturedContext.scenarioId ||
      curr.planId !== capturedContext.planId ||
      curr.draftPreviewActive !== capturedContext.draftPreviewActive ||
      Math.abs((curr.kappa ?? 0) - (capturedContext.kappa ?? 0)) > 1e-6
    ) {
      return;
    }
    store.setState((prev) => ({
      ...prev,
      comparison,
      version: comparison.version ?? prev.version,
    }));
  },
  onTriggerReplan: () => triggerReplan([]),
});

function renderAll(state) {
  renderHeader(state);
  renderBanner(state);
  renderScenarioBar(state);
  renderHero(state);
  renderPosteriorAndControls(state);
  renderStrategyTable(state);
  renderCharts(state);
  renderBenchmarkView(state);
  copilot.renderMessages(state);
}

function bindGlobalControls() {
  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const view = tab.getAttribute("data-view");
      if (!view) return;
      store.setState({ activeView: view });
      if (view === "benchmark") {
        loadBenchmarks();
      }
    });
  });

  const slider = $("kappaSlider");
  if (slider) {
    slider.addEventListener("input", () => {
      const val = Math.max(0, Math.min(1, Number(slider.value)));
      store.setState({ kappa: val });
      window.clearTimeout(kappaDebounceTimer);
      kappaDebounceTimer = window.setTimeout(() => {
        refreshAnalytics({ kappaOverride: val });
      }, 110);
    });
  }

  document.querySelectorAll("[data-kappa-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const raw = btn.getAttribute("data-kappa-preset");
      const val =
        raw === "default"
          ? toNum(store.getState().scenarioTrip?.kappa) ?? 0.8
          : Number(raw);
      if (!Number.isFinite(val)) return;
      store.setState({ kappa: val });
      refreshAnalytics({ kappaOverride: val });
    });
  });

  const persistToggle = $("persistToggle");
  if (persistToggle) {
    persistToggle.addEventListener("change", () => {
      store.setState({ persistMode: Boolean(persistToggle.checked) });
    });
  }

  const wireTrigger = (btnId, kind) => {
    const btn = $(btnId);
    if (!btn) return;
    btn.addEventListener("click", () => {
      const built = buildSmartDisruption(kind, store.getState().trip);
      if (!built) return;
      injectDisruption(built.events, built.label);
    });
  };
  wireTrigger("btnInjectDelay", "delay");
  wireTrigger("btnInjectSignal", "signal");
  wireTrigger("btnInjectPosition", "position");
  wireTrigger("btnInjectClock", "clock");

  const replayBtn = $("btnReplayLastEvent");
  if (replayBtn) {
    replayBtn.addEventListener("click", () => {
      const last = store.getState().lastSubmittedEventBatch;
      if (!last) return;
      injectDisruption(last.events, `${last.label} [幂等重试]`);
    });
  }

  const replanBtn = $("btnReplanNow");
  if (replanBtn) {
    replanBtn.addEventListener("click", () => triggerReplan([]));
  }

  const resetBtn = $("btnResetScenario");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => selectScenario(store.getState().scenarioId));
  }
}

async function bootstrap() {
  store.subscribe(renderAll);
  bindGlobalControls();
  copilot.bindEvents();

  try {
    const [health, scenarioList] = await Promise.all([getHealth(), listScenarios()]);
    const scenarios = scenarioList.scenarios ?? [];
    const initialId = scenarios[0]?.scenario_id ?? "case_a_fee_cliff_window";
    store.setState({ health, scenarios, scenarioId: initialId });
    await selectScenario(initialId);
  } catch (err) {
    handleApiError(err, "初始化控制室失败");
  }
}

bootstrap();
