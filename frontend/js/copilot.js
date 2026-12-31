/**
 * TripGuard (行程防崩盾) — Streaming Grounded Copilot Drawer
 * Connects to POST /api/agent/chat (SSE stream=true with JSON fallback) and POST /api/agent/replan.
 * Enforces:
 * - Selection-generation & source-context guards (delayed responses never overwrite a new scenario)
 * - Strict (tool, snapshot_id)-indexed RFC 6901 Evidence verification (never resolves against unrelated docs)
 * - Clean scalar kappa formatting & savings_vs_panic_cny highlight mapping
 * - Clean error recovery on truncated/malformed SSE frames
 */

import { ApiError, chatAgentJson, chatAgentStream } from "./api.js";
import {
  RECOMMENDATION_META,
  buildReadSource,
  evidenceValuesMatch,
  formatCny,
  formatLocalTime,
  formatPct,
  resolveJsonPointer,
  toNum,
} from "./state.js";

const QUICK_PROMPTS = [
  "现在该立刻改签还是等到费率悬崖再决定？",
  "枢纽风暴关联度 κ 变化会怎样影响最优决策？",
  "请拆解期望现金损失与会议失约效用并附证据指针",
  "为什么在极端滞留场景下会建议主动止损放弃？",
];

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function formatEvidenceValue(ev, tz = "Asia/Shanghai") {
  if (typeof ev.pointer === "string" && (ev.pointer === "/posterior/kappa" || ev.pointer.endsWith("/kappa"))) {
    const n = toNum(ev.value);
    return n !== null ? n.toFixed(2) : String(ev.value ?? "—");
  }
  if (ev.unit === "CNY") return formatCny(ev.value);
  if (ev.unit === "probability") return formatPct(ev.value, 2);
  if (ev.unit === "UTC") return formatLocalTime(String(ev.value), tz, true);
  return String(ev.value ?? "—");
}

/**
 * Maps an RFC 6901 JSON Pointer to the dashboard DOM element selector to highlight.
 */
export function mapPointerToTarget(pointer) {
  if (typeof pointer !== "string") return "hero";
  if (pointer.startsWith("/policy/decision_cliff_at")) return "cliff-clock";
  if (pointer.startsWith("/policy/savings_")) return "kpi-savings";
  if (pointer.startsWith("/policy/metrics/expected_cash_loss")) return "kpi-cash";
  if (pointer.startsWith("/policy/metrics/expected_loss")) return "kpi-loss";
  if (pointer.startsWith("/policy/metrics/on_time_prob")) return "kpi-ontime";
  if (pointer.startsWith("/policy/metrics/strand_prob") || pointer.startsWith("/policy/metrics/abort_prob")) {
    return "kpi-strand";
  }
  if (pointer.startsWith("/policy")) return "hero";
  if (pointer.startsWith("/posterior")) return "posterior-box";
  if (pointer.includes("/breakdown")) return "breakdown-box";
  if (pointer.includes("/arrival_pmf")) return "pmf-panel";
  if (pointer.includes("/legs")) return "timeline-panel";
  if (pointer.startsWith("/curve")) return "cliff-panel";
  if (pointer.startsWith("/frontier")) return "pareto-panel";
  if (pointer.startsWith("/strategies")) return "strategy-table-panel";
  return "hero";
}

/**
 * Strictly resolves an Evidence record ONLY against a document indexed by (tool, snapshot_id).
 * Never resolves historical evidence from one scenario/snapshot against another document.
 */
export function verifyEvidenceAgainstSnapshot(store, ev, msgComparison) {
  const state = store.getState();
  const activeSnap = state.version?.snapshot_id ?? null;
  const snapMatchesActive = Boolean(activeSnap && ev.snapshot_id === activeSnap);

  let doc = store.lookupSnapshotDoc(ev.tool, ev.snapshot_id);
  if (!doc && ev.tool === "compare_strategies" && msgComparison?.version?.snapshot_id === ev.snapshot_id) {
    doc = msgComparison;
  }

  if (!doc || doc?.version?.snapshot_id !== ev.snapshot_id) {
    return {
      status: "unavailable",
      found: false,
      value: undefined,
      snapMatchesActive,
    };
  }

  const res = resolveJsonPointer(doc, ev.pointer);
  if (!res.found) {
    return {
      status: "mismatch",
      found: false,
      value: undefined,
      snapMatchesActive,
    };
  }

  const agrees = evidenceValuesMatch(res.value, ev.value, ev.unit);
  return {
    status: agrees ? "verified" : "mismatch",
    found: true,
    value: res.value,
    snapMatchesActive,
  };
}

export function createCopilotController({
  store,
  elements,
  onSyncComparison,
  onTriggerReplan,
}) {
  let activeAbort = null;
  let streamEnabled = true;

  function cancelActiveRequest() {
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    store.setState((prev) => ({
      ...prev,
      chatStreaming: false,
      chatMessages: prev.chatMessages.map((m) =>
        m.streaming ? { ...m, streaming: false, text: m.text || "（已切换场景，取消旧流）" } : m
      ),
    }));
  }

  function renderQuickPrompts() {
    if (!elements.promptsContainer) return;
    elements.promptsContainer.innerHTML = QUICK_PROMPTS.map(
      (q, i) => `<button type="button" class="prompt-chip" data-prompt-idx="${i}">${escapeHtml(q)}</button>`
    ).join("");
    elements.promptsContainer.querySelectorAll(".prompt-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-prompt-idx"));
        const prompt = QUICK_PROMPTS[idx];
        if (prompt) sendPrompt(prompt);
      });
    });
  }

  function highlightEvidence(ev, msgComparison) {
    const state = store.getState();
    const tz = state.trip?.timezone ?? "Asia/Shanghai";
    const check = verifyEvidenceAgainstSnapshot(store, ev, msgComparison);

    document.querySelectorAll(".evidence-highlight").forEach((el) => {
      el.classList.remove("evidence-highlight");
    });

    // Only highlight live dashboard cards when the evidence belongs to the CURRENT active snapshot
    if (check.snapMatchesActive) {
      const targetKey = mapPointerToTarget(ev.pointer);
      const targetEl = document.querySelector(`[data-evidence-target="${targetKey}"]`);
      if (targetEl) {
        targetEl.classList.add("evidence-highlight");
        targetEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
        window.setTimeout(() => targetEl.classList.remove("evidence-highlight"), 2800);
      }
    }

    store.setState({ activeEvidence: { ...ev, verification: check } });

    if (elements.evidenceInspector) {
      elements.evidenceInspector.classList.remove("hidden");
      let statusHtml;
      if (check.status === "verified") {
        statusHtml = `· 指针实测一致: <span class="mono" style="color:var(--accent-emerald);">${escapeHtml(String(check.value))}</span>`;
      } else if (check.status === "mismatch") {
        statusHtml = `· <span style="color:var(--accent-rose);">核验不匹配（文档值: ${escapeHtml(String(check.value ?? "未命中"))}）</span>`;
      } else {
        statusHtml = `· <span style="color:var(--accent-amber);">当前本地缓存不含 (${escapeHtml(ev.tool)}, ${escapeHtml(ev.snapshot_id)}) 文档，无法重算核验（仅显示快照引用值）</span>`;
      }

      elements.evidenceInspector.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
          <strong style="color:var(--accent-cyan);">RFC 6901 证据核验 · ${escapeHtml(ev.id)}</strong>
          <button type="button" class="btn btn-sm" id="closeEvidenceBtn" style="padding:2px 6px;font-size:10.5px;">关闭</button>
        </div>
        <div class="mono" style="font-size:11px;color:var(--ink-primary);margin-bottom:3px;">
          指针: ${escapeHtml(ev.pointer)}
        </div>
        <div class="mono" style="font-size:11px;color:var(--ink-muted);">
          工具: ${escapeHtml(ev.tool)} · 快照: ${escapeHtml(ev.snapshot_id)} (${check.snapMatchesActive ? "✓ 当前视图快照" : "历史/非当前快照"})
        </div>
        <div style="margin-top:4px;font-size:11.5px;">
          引用值: <strong class="mono">${escapeHtml(formatEvidenceValue(ev, tz))}</strong> (${escapeHtml(ev.unit)})
          ${statusHtml}
        </div>
      `;
      const closeBtn = elements.evidenceInspector.querySelector("#closeEvidenceBtn");
      if (closeBtn) {
        closeBtn.addEventListener("click", () => {
          elements.evidenceInspector.classList.add("hidden");
          store.setState({ activeEvidence: null });
        });
      }
    }
  }

  function renderMessages(state) {
    if (!elements.messagesContainer) return;
    const tz = state.trip?.timezone ?? "Asia/Shanghai";
    const msgs = state.chatMessages;

    if (msgs.length === 0) {
      elements.messagesContainer.innerHTML = `
        <div class="msg-bubble assistant">
          <div class="msg-meta">
            <span>TripGuard 零幻觉副驾</span>
            <span class="mono">RFC 6901 Grounded</span>
          </div>
          <div>所有金额、概率与费率悬崖均直接绑定引擎 <span class="mono">snapshot_id</span> 与可点击 JSON Pointer 证据。点击上方快捷问题，或输入你的联程调度疑问。</div>
        </div>
      `;
      return;
    }

    elements.messagesContainer.innerHTML = msgs
      .map((msg, msgIdx) => {
        if (msg.role === "user") {
          return `<div class="msg-bubble user">${escapeHtml(msg.text)}</div>`;
        }
        if (msg.role === "error") {
          return `<div class="msg-bubble system-err">${escapeHtml(msg.text)}</div>`;
        }

        const recLabel = msg.recommendation
          ? RECOMMENDATION_META[msg.recommendation]?.zh ?? msg.recommendation
          : null;
        const snap = msg.version?.snapshot_id ?? msg.meta?.snapshot_id ?? "";
        const traces = msg.toolTrace ?? [];
        const evidence = msg.evidence ?? [];

        const traceHtml =
          traces.length > 0
            ? `
            <details class="tool-trace" ${msg.streaming ? "open" : ""}>
              <summary>工具调用轨迹 ToolTrace (${traces.length})</summary>
              <div class="tool-trace-list">
                ${traces
                  .map(
                    (t) => `
                  <div class="tool-trace-item mono">
                    <span>${escapeHtml(t.call_id)} · ${escapeHtml(t.tool)}</span>
                    <span style="color:${t.ok === false ? "var(--accent-rose)" : t.done ? "var(--accent-emerald)" : "var(--accent-amber)"};">
                      ${t.done ? (t.ok ? `OK · ${escapeHtml(t.snapshot_id ?? "")}` : "ERR") : "执行中..."}
                    </span>
                  </div>
                `
                  )
                  .join("")}
              </div>
            </details>`
            : "";

        const evidenceHtml =
          evidence.length > 0
            ? `
            <div class="evidence-pills">
              ${evidence
                .map(
                  (ev, evIdx) => `
                <button type="button" class="evidence-pill mono" data-msg-idx="${msgIdx}" data-ev-idx="${evIdx}" title="${escapeHtml(ev.pointer)}">
                  <span>[${escapeHtml(ev.id)}]</span>
                  <span>${escapeHtml(formatEvidenceValue(ev, tz))}</span>
                </button>`
                )
                .join("")}
            </div>`
            : "";

        return `
          <div class="msg-bubble assistant">
            <div class="msg-meta">
              <span>${recLabel ? `建议: <strong>${escapeHtml(recLabel)}</strong>` : "TripGuard 副驾"}</span>
              <span class="mono">${escapeHtml(snap)}${msg.streaming ? " · 流式输出中" : ""}</span>
            </div>
            <div>${escapeHtml(msg.text || (msg.streaming ? "正在调用数值引擎核验..." : ""))}</div>
            ${traceHtml}
            ${evidenceHtml}
          </div>
        `;
      })
      .join("");

    elements.messagesContainer.querySelectorAll(".evidence-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const mIdx = Number(pill.getAttribute("data-msg-idx"));
        const eIdx = Number(pill.getAttribute("data-ev-idx"));
        const msg = store.getState().chatMessages[mIdx];
        const ev = msg?.evidence?.[eIdx];
        if (ev) highlightEvidence(ev, msg.comparison);
      });
    });

    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
  }

  function updateAssistantMessage(msgId, updater) {
    store.setState((prev) => ({
      ...prev,
      chatMessages: prev.chatMessages.map((m) => (m.id === msgId ? updater(m) : m)),
    }));
  }

  async function sendPrompt(rawText) {
    const text = String(rawText ?? "").trim();
    if (!text) return;

    if (activeAbort) {
      activeAbort.abort();
    }
    activeAbort = new AbortController();
    const { signal } = activeAbort;

    const state = store.getState();
    const capturedContext = {
      selectionGen: store.getSelectionGen(),
      scenarioId: state.scenarioId,
      planId: state.planId,
      kappa: state.kappa,
      draftPreviewActive: state.draftPreviewActive,
    };
    const isStillCurrent = () => store.getSelectionGen() === capturedContext.selectionGen;

    const userMsg = { id: `u_${Date.now()}`, role: "user", text };
    const assistantId = `a_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const assistantMsg = {
      id: assistantId,
      role: "assistant",
      text: "",
      streaming: true,
      meta: null,
      toolTrace: [],
      evidence: [],
      recommendation: null,
      version: null,
      comparison: null,
    };

    store.setState((prev) => ({
      ...prev,
      chatStreaming: true,
      chatMessages: [...prev.chatMessages, userMsg, assistantMsg],
    }));

    const payload = {
      ...buildReadSource(state),
      kappa: state.kappa,
      message: text,
      locale: "zh-CN",
    };

    try {
      if (streamEnabled) {
        await chatAgentStream(
          payload,
          {
            onMeta(meta) {
              if (!isStillCurrent()) return;
              updateAssistantMessage(assistantId, (m) => ({ ...m, meta }));
            },
            onToolStart(ev) {
              if (!isStillCurrent()) return;
              updateAssistantMessage(assistantId, (m) => ({
                ...m,
                toolTrace: [
                  ...m.toolTrace,
                  { call_id: ev.call_id, tool: ev.tool, done: false, ok: null, snapshot_id: null },
                ],
              }));
            },
            onToolResult(ev) {
              if (!isStillCurrent()) return;
              updateAssistantMessage(assistantId, (m) => ({
                ...m,
                toolTrace: m.toolTrace.map((t) =>
                  t.call_id === ev.call_id
                    ? { ...t, done: true, ok: ev.ok, snapshot_id: ev.snapshot_id }
                    : t
                ),
              }));
            },
            onDelta(ev) {
              if (!isStillCurrent()) return;
              const chunk = ev?.text ?? "";
              if (!chunk) return;
              updateAssistantMessage(assistantId, (m) => ({
                ...m,
                text: m.text + chunk,
              }));
            },
            onDone(chatResp) {
              if (!isStillCurrent()) return;
              if (chatResp?.comparison) {
                store.registerSnapshotDoc("compare_strategies", chatResp.comparison);
              }
              updateAssistantMessage(assistantId, (m) => ({
                ...m,
                streaming: false,
                text: chatResp?.text ?? m.text,
                recommendation: chatResp?.recommendation ?? null,
                evidence: chatResp?.evidence ?? [],
                version: chatResp?.version ?? null,
                comparison: chatResp?.comparison ?? null,
              }));
              if (chatResp?.comparison && onSyncComparison) {
                onSyncComparison(chatResp.comparison, capturedContext);
              }
            },
            onError(err) {
              if (!isStillCurrent()) return;
              updateAssistantMessage(assistantId, () => ({
                id: assistantId,
                role: "error",
                streaming: false,
                text: `副驾流式响应错误 [${err.code}]: ${err.message}`,
              }));
            },
          },
          signal
        );
      } else {
        const chatResp = await chatAgentJson(payload, signal);
        if (!isStillCurrent()) return;
        if (chatResp?.comparison) {
          store.registerSnapshotDoc("compare_strategies", chatResp.comparison);
        }
        updateAssistantMessage(assistantId, (m) => ({
          ...m,
          streaming: false,
          text: chatResp.text ?? "",
          recommendation: chatResp.recommendation ?? null,
          evidence: chatResp.evidence ?? [],
          version: chatResp.version ?? null,
          comparison: chatResp.comparison ?? null,
        }));
        if (chatResp.comparison && onSyncComparison) {
          onSyncComparison(chatResp.comparison, capturedContext);
        }
      }
    } catch (err) {
      if (!isStillCurrent()) return;
      if (err?.name === "AbortError") {
        updateAssistantMessage(assistantId, (m) => ({
          ...m,
          streaming: false,
          text: m.text || "（已取消本次请求）",
        }));
      } else if (err instanceof ApiError && err.code === "AGENT_UNAVAILABLE") {
        updateAssistantMessage(assistantId, () => ({
          id: assistantId,
          role: "error",
          streaming: false,
          text: "副驾模块当前不可用 (503 AGENT_UNAVAILABLE)，但数值引擎与图表均可继续离线交互。",
        }));
      } else if (err instanceof ApiError && (err.code === "STREAM_TRUNCATED" || err.code === "SSE_PROTOCOL_ERROR")) {
        updateAssistantMessage(assistantId, () => ({
          id: assistantId,
          role: "error",
          streaming: false,
          text: `流式传输中断或协议异常 [${err.code}]: ${err.message}`,
        }));
      } else {
        updateAssistantMessage(assistantId, () => ({
          id: assistantId,
          role: "error",
          streaming: false,
          text: `请求失败: ${err?.message ?? String(err)}`,
        }));
      }
    } finally {
      if (isStillCurrent()) {
        store.setState({ chatStreaming: false });
      }
      if (activeAbort?.signal === signal) {
        activeAbort = null;
      }
    }
  }

  function bindEvents() {
    renderQuickPrompts();

    if (elements.form) {
      elements.form.addEventListener("submit", (evt) => {
        evt.preventDefault();
        const val = elements.input?.value ?? "";
        if (!val.trim()) return;
        if (elements.input) elements.input.value = "";
        sendPrompt(val);
      });
    }

    if (elements.streamToggle) {
      elements.streamToggle.checked = streamEnabled;
      elements.streamToggle.addEventListener("change", () => {
        streamEnabled = Boolean(elements.streamToggle.checked);
      });
    }

    if (elements.replanBtn && onTriggerReplan) {
      elements.replanBtn.addEventListener("click", () => {
        onTriggerReplan();
      });
    }
  }

  return {
    bindEvents,
    cancelActiveRequest,
    highlightEvidence,
    renderMessages,
    sendPrompt,
  };
}
