/**
 * TripGuard (行程防崩盾) — Immutable Client Store, CAS Payload Builders & Formatters
 * Strictly preserves 0 values via nullish coalescing (??), enforces locked DTO schemas,
 * tracks explicit active draft previews separately from persisted CAS counters,
 * validates RFC 6901 array indices strictly, and indexes documents by (tool, snapshot_id).
 */

export const REGIME_LABELS = {
  calm: "平稳",
  mild: "轻度",
  moderate: "中度",
  severe: "严重",
  extreme: "极端",
};

export const REGIME_COLORS = {
  calm: "#34d399",
  mild: "#22d3ee",
  moderate: "#fbbf24",
  severe: "#f97316",
  extreme: "#fb7185",
};

export const RECOMMENDATION_META = {
  HOLD_UNTIL_CLIFF: {
    zh: "持票观望至费率悬崖",
    en: "HOLD_UNTIL_CLIFF",
    summary: "保留当前票并等待关键信号，在下一费率跃升前再决策",
  },
  HOLD: {
    zh: "保持原行程",
    en: "HOLD",
    summary: "当前原行程期望损失最低，无需提前改签或退票",
  },
  REBOOK_NOW: {
    zh: "立即改签备选班次",
    en: "REBOOK_NOW",
    summary: "后验枢纽风险高企，立即锁定备选车次/跨模态通道可显著止损",
  },
  SWITCH_FEEDER: {
    zh: "立即切换接驳方式",
    en: "SWITCH_FEEDER",
    summary: "切换高可靠接驳（如地铁转网约车）以守住正班检票截点",
  },
  CANCEL_DOWNSTREAM: {
    zh: "提前取消下游酒店",
    en: "CANCEL_DOWNSTREAM",
    summary: "在免费退订截止前先止损酒店罚金，继续观测主干行程",
  },
  ABORT_MIN_LOSS: {
    zh: "止损退票并取消下游",
    en: "ABORT_MIN_LOSS",
    summary: "行程大概率滞留且无可挽回，主动放弃以保住退票与酒店残值",
  },
};

export const STRATEGY_LABELS = {
  OPTIMAL: "费率悬崖最优停止 DP",
  HOLD_FOREVER: "一直硬扛原行程 (Hold)",
  REBOOK_BACKUP: "立即恐慌改签 (Rebook)",
  SWITCH_FEEDER: "切换接驳救援 (Feeder)",
  CANCEL_DOWNSTREAM: "先退下游酒店 (Cancel Hotel)",
  ABORT_MIN_LOSS: "主动放弃止损 (Abort)",
};

export const SCENARIO_PRESET_TAGS = {
  case_a_fee_cliff_window: { code: "CASE A", rec: "HOLD_UNTIL_CLIFF", tag: "费率悬崖最优止损" },
  case_b_correlated_hub_flip: { code: "CASE B", rec: "REBOOK_NOW", tag: "枢纽风暴关联翻转" },
  case_c_feeder_rescue: { code: "CASE C", rec: "SWITCH_FEEDER", tag: "地铁切网约车救援" },
  case_d_stranding_min_loss: { code: "CASE D", rec: "ABORT_MIN_LOSS", tag: "不可挽回滞留止损" },
};

export const BREAKDOWN_FIELDS = [
  { key: "fee_cny", label: "退改手续费", color: "#fbbf24" },
  { key: "fare_delta_cny", label: "票价差额", color: "#f97316" },
  { key: "feeder_cny", label: "接驳切换费", color: "#34d399" },
  { key: "fallback_cny", label: "自动候补补价", color: "#38bdf8" },
  { key: "meeting_cny", label: "会议失约效用", color: "#fb7185" },
  { key: "overnight_cny", label: "滞留过夜成本", color: "#e879f9" },
  { key: "hotel_cny", label: "酒店罚金", color: "#a78bfa" },
  { key: "wasted_ticket_cny", label: "作废票损", color: "#f43f5e" },
  { key: "replacement_cny", label: "酒店重订溢价", color: "#94a3b8" },
];

const RFC6901_ARRAY_INDEX_RE = /^(0|[1-9]\d*)$/;

/**
 * Safely convert Decimal string or numeric value to number, preserving 0.
 */
export function toNum(value) {
  if (value === null || value === undefined || value === "") return null;
  if (typeof value === "boolean") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function formatCny(value, { signed = false, digits = 2 } = {}) {
  const n = toNum(value);
  if (n === null) return "—";
  const sign = signed && n > 0 ? "+" : n < 0 ? "-" : "";
  const abs = Math.abs(n).toLocaleString("zh-CN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return `${sign}¥${abs}`;
}

export function formatPct(value, digits = 1) {
  const n = toNum(value);
  if (n === null) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

export function formatLocalTime(isoUtc, timeZone = "Asia/Shanghai", includeDate = false) {
  if (!isoUtc) return "—";
  const date = new Date(isoUtc);
  if (Number.isNaN(date.getTime())) return String(isoUtc);
  try {
    const opts = includeDate
      ? {
          timeZone,
          month: "2-digit",
          day: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
          hour12: false,
        }
      : {
          timeZone,
          hour: "2-digit",
          minute: "2-digit",
          hour12: false,
        };
    return new Intl.DateTimeFormat("zh-CN", opts).format(date);
  } catch {
    return isoUtc.slice(11, 16);
  }
}

export function minutesBetween(aIso, bIso) {
  const a = Date.parse(aIso);
  const b = Date.parse(bIso);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return 0;
  return Math.round((b - a) / 60000);
}

export function addMinutesUtc(isoUtc, deltaMin) {
  const base = Date.parse(isoUtc);
  if (!Number.isFinite(base)) return isoUtc;
  const dt = new Date(base + Math.trunc(deltaMin) * 60000);
  dt.setUTCSeconds(0, 0);
  return dt.toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function generateId(prefix = "id") {
  const rand = Math.random().toString(36).slice(2, 8);
  const ts = Date.now().toString(36).slice(-5);
  return `${prefix}_${ts}_${rand}`.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 64);
}

/**
 * Strict RFC 6901 JSON Pointer resolver.
 * Array indices must match ^(0|[1-9]\d*)$ (rejects leading zeros such as /01).
 */
export function resolveJsonPointer(doc, pointer) {
  if (doc === null || doc === undefined || typeof pointer !== "string") {
    return { found: false, value: undefined };
  }
  if (pointer === "") {
    return { found: true, value: doc };
  }
  if (!pointer.startsWith("/")) {
    return { found: false, value: undefined };
  }
  const tokens = pointer
    .slice(1)
    .split("/")
    .map((t) => t.replace(/~1/g, "/").replace(/~0/g, "~"));

  let current = doc;
  for (const token of tokens) {
    if (current === null || current === undefined) {
      return { found: false, value: undefined };
    }
    if (Array.isArray(current)) {
      if (!RFC6901_ARRAY_INDEX_RE.test(token)) {
        return { found: false, value: undefined };
      }
      const idx = Number(token);
      if (idx < 0 || idx >= current.length) {
        return { found: false, value: undefined };
      }
      current = current[idx];
    } else if (typeof current === "object" && Object.prototype.hasOwnProperty.call(current, token)) {
      current = current[token];
    } else {
      return { found: false, value: undefined };
    }
  }
  return { found: true, value: current };
}

/**
 * Verifies whether a resolved RFC 6901 value matches the cited Evidence.value.
 */
export function evidenceValuesMatch(resolvedValue, citedValue, unit) {
  if (resolvedValue === citedValue) return true;
  if (unit === "UTC") {
    const a = Date.parse(String(resolvedValue));
    const b = Date.parse(String(citedValue));
    return Number.isFinite(a) && Number.isFinite(b) && a === b;
  }
  if (unit === "CNY" || unit === "probability") {
    const a = toNum(resolvedValue);
    const b = toNum(citedValue);
    if (a !== null && b !== null) {
      return Math.abs(a - b) <= 1e-6;
    }
  }
  return String(resolvedValue) === String(citedValue);
}

/**
 * Checks whether the client holds an active persisted plan (revision > 0 or state_seq > 0).
 */
export function hasActivePersistedPlan(state) {
  const cas = state.persistedVersion ?? state.version;
  const rev = cas?.revision ?? 0;
  const seq = cas?.state_seq ?? 0;
  return Boolean(state.planId) && (rev > 0 || seq > 0);
}

function isKappaModifiedFromTrip(state) {
  const tripKappa = toNum(state.trip?.kappa);
  const currentKappa = toNum(state.kappa);
  if (tripKappa === null || currentKappa === null) return false;
  return Math.abs(currentKappa - tripKappa) > 1e-6;
}

/**
 * Builds the source selector for read requests (EXACTLY ONE of trip, plan_id, or scenario_id).
 * Preserves active preview drafts (persist=false) across subsequent slider/chat/replan requests.
 */
export function buildReadSource(state) {
  if (state.draftPreviewActive && state.trip) {
    return { trip: { ...state.trip, kappa: state.kappa } };
  }
  if (hasActivePersistedPlan(state)) {
    return { plan_id: state.planId };
  }
  return { scenario_id: state.scenarioId };
}

/**
 * Builds a strictly contract-compliant payload for /api/disruptions and /api/agent/replan.
 * - Preview (persist=false): EXACTLY ONE source, NO expected_* fields; preserves draft trip & kappa override.
 * - Create (persist=true, rev=0 & seq=0): plan_id + scenario_id/trip + expected_revision=0 + expected_state_seq=0.
 * - Update (persist=true, rev>0 || seq>0): plan_id ONLY + persisted CAS counters (NEVER scenario_id/trip).
 */
export function buildMutationPayload(state, events, persist) {
  if (!persist) {
    if (state.trip && (state.draftPreviewActive || isKappaModifiedFromTrip(state))) {
      return {
        trip: { ...state.trip, kappa: state.kappa },
        events,
        persist: false,
      };
    }
    return {
      ...buildReadSource(state),
      events,
      persist: false,
    };
  }

  if (hasActivePersistedPlan(state)) {
    const cas = state.persistedVersion ?? state.version;
    return {
      plan_id: state.planId,
      events,
      persist: true,
      expected_revision: cas.revision ?? 0,
      expected_state_seq: cas.state_seq ?? 0,
    };
  }

  const shortTag = (state.scenarioId ?? "plan").split("_").slice(0, 2).join("_");
  const planId = state.planId ?? generateId(`plan_${shortTag}`);
  const useTrip = Boolean(state.trip) && (state.draftPreviewActive || isKappaModifiedFromTrip(state));
  const sourceField = useTrip
    ? { trip: { ...state.trip, kappa: state.kappa } }
    : { scenario_id: state.scenarioId };

  return {
    plan_id: planId,
    ...sourceField,
    events,
    persist: true,
    expected_revision: 0,
    expected_state_seq: 0,
  };
}

const EMPTY_VERSION = Object.freeze({
  plan_id: null,
  revision: 0,
  state_seq: 0,
  based_on_state_seq: null,
  stale: false,
  snapshot_id: "—",
});

/**
 * Immutable client state store with monotonic selection-generation & analysis-sequence guards,
 * separate persisted CAS metadata vs draft preview state, and (tool, snapshot_id) document cache.
 */
export function createStore() {
  let state = Object.freeze({
    activeView: "control", // "control" | "benchmark"
    health: null,
    scenarios: [],
    scenarioId: "case_a_fee_cliff_window",
    scenarioMeta: null,
    scenarioTrip: null,
    trip: null,
    draftPreviewActive: false,
    planId: null,
    version: EMPTY_VERSION,
    persistedVersion: EMPTY_VERSION,
    kappa: 0.94,
    persistMode: true,
    selectedStrategy: "OPTIMAL",
    comparison: null,
    baselineEvaluation: null,
    feeCliff: null,
    lastDisruption: null,
    lastSubmittedEventBatch: null,
    benchmark: null,
    loading: false,
    banner: null,
    chatMessages: [],
    chatStreaming: false,
    activeEvidence: null,
  });

  const listeners = new Set();
  const snapshotDocs = new Map(); // key: `${tool}::${snapshotId}` -> doc
  let analysisSeq = 0;
  let selectionGen = 0;

  return {
    getState() {
      return state;
    },
    setState(patch) {
      const next = typeof patch === "function" ? patch(state) : { ...state, ...patch };
      state = Object.freeze(next);
      for (const listener of listeners) {
        listener(state);
      }
      return state;
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    nextAnalysisSeq() {
      analysisSeq += 1;
      return analysisSeq;
    },
    isCurrentAnalysisSeq(seq) {
      return seq === analysisSeq;
    },
    bumpSelectionGen() {
      selectionGen += 1;
      analysisSeq += 1;
      return selectionGen;
    },
    getSelectionGen() {
      return selectionGen;
    },
    registerSnapshotDoc(tool, doc) {
      const snapId = doc?.version?.snapshot_id;
      if (!tool || !snapId) return;
      const key = `${tool}::${snapId}`;
      snapshotDocs.set(key, doc);
      if (snapshotDocs.size > 64) {
        const oldest = snapshotDocs.keys().next().value;
        if (oldest !== undefined) snapshotDocs.delete(oldest);
      }
    },
    lookupSnapshotDoc(tool, snapshotId) {
      if (!tool || !snapshotId) return null;
      return snapshotDocs.get(`${tool}::${snapshotId}`) ?? null;
    },
  };
}
