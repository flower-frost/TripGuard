/**
 * TripGuard (行程防崩盾) — Native Fetch & UTF-8 ReadableStream SSE Client
 * Strictly aligned to docs/api_contract.md v1.0.0 (10 locked HTTP/SSE routes).
 * Enforces API-02: strict integer SSE ID monotonicity, event grammar order,
 * UTF-8 incremental chunk decoding, and premature EOF error reporting.
 */

export class ApiError extends Error {
  constructor(message, { status = 0, code = "NETWORK_ERROR", details = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function parseErrorResponse(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  const err = payload && typeof payload === "object" ? payload.error : null;
  if (err && typeof err === "object") {
    return new ApiError(err.message ?? `HTTP ${response.status}`, {
      status: response.status,
      code: err.code ?? `HTTP_${response.status}`,
      details: err.details ?? null,
    });
  }
  return new ApiError(`HTTP ${response.status} ${response.statusText || ""}`.trim(), {
    status: response.status,
    code: `HTTP_${response.status}`,
    details: payload,
  });
}

async function requestJson(url, { method = "GET", body = undefined, signal = undefined } = {}) {
  const headers = { Accept: "application/json" };
  let serialized;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    serialized = JSON.stringify(body);
  }
  const response = await fetch(url, {
    method,
    headers,
    body: serialized,
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}

export function getHealth(signal) {
  return requestJson("/api/health", { signal });
}

export function listScenarios(signal) {
  return requestJson("/api/scenarios", { signal });
}

export function getScenario(scenarioId, signal) {
  return requestJson(`/api/scenarios/${encodeURIComponent(scenarioId)}`, { signal });
}

export function evaluateItinerary(payload, signal) {
  return requestJson("/api/itinerary/evaluate", { method: "POST", body: payload, signal });
}

export function compareStrategies(payload, signal) {
  return requestJson("/api/itinerary/compare", { method: "POST", body: payload, signal });
}

export function getFeeCliff(payload, signal) {
  return requestJson("/api/itinerary/fee-cliff", { method: "POST", body: payload, signal });
}

export function reportDisruption(payload, signal) {
  return requestJson("/api/disruptions", { method: "POST", body: payload, signal });
}

export function getBenchmarkSummary(signal) {
  return requestJson("/api/benchmarks/summary", { signal });
}

export function replanItinerary(payload, signal) {
  return requestJson("/api/agent/replan", { method: "POST", body: payload, signal });
}

export function chatAgentJson(payload, signal) {
  return requestJson("/api/agent/chat", {
    method: "POST",
    body: { ...payload, stream: false },
    signal,
  });
}

/**
 * Parse a single SSE event block into { id, event, data }.
 */
export function parseSseBlock(rawBlock) {
  let id = null;
  let event = "message";
  const dataLines = [];
  const lines = rawBlock.split(/\r?\n/);

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
    if (value.startsWith(" ")) value = value.slice(1);

    if (field === "id") {
      id = value;
    } else if (field === "event") {
      event = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0 && id === null) {
    return null;
  }

  const rawData = dataLines.join("\n");
  let data = rawData;
  if (rawData.length > 0) {
    try {
      data = JSON.parse(rawData);
    } catch {
      data = rawData;
    }
  }
  return { id, event, data };
}

const VALID_SSE_ID_RE = /^[1-9]\d*$/;
const KNOWN_SSE_EVENTS = new Set(["meta", "tool_start", "tool_result", "delta", "done", "error"]);

/**
 * Streaming chat via POST /api/agent/chat (stream=true) using UTF-8 ReadableStream.
 * Automatically falls back to JSON if the server returns application/json.
 * Enforces:
 * - Strictly increasing positive integer SSE IDs (rejects duplicate / out-of-order IDs)
 * - Grammar order: meta -> (tool_start -> tool_result)* -> delta* -> (done | error)
 * - Exactly one terminal frame; premature EOF raises ApiError(code="STREAM_TRUNCATED")
 */
export async function chatAgentStream(payload, handlers = {}, signal) {
  const response = await fetch("/api/agent/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream, application/json",
    },
    body: JSON.stringify({ ...payload, stream: true }),
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !response.body) {
    const json = await response.json();
    if (handlers.onDone) handlers.onDone(json);
    return json;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let lastNumericId = 0;
  let phase = "init"; // "init" -> "meta" -> "tools" -> "delta" -> "terminal"
  let terminalReceived = false;
  let finalResponse = null;

  const dispatchBlock = (block) => {
    const parsed = parseSseBlock(block);
    if (!parsed) return;

    if (terminalReceived) {
      throw new ApiError("Unexpected SSE frame after terminal event", {
        status: 502,
        code: "SSE_PROTOCOL_ERROR",
        details: { event: parsed.event, id: parsed.id },
      });
    }

    if (!KNOWN_SSE_EVENTS.has(parsed.event)) {
      throw new ApiError(`Unknown SSE event type: ${parsed.event}`, {
        status: 502,
        code: "SSE_PROTOCOL_ERROR",
        details: { event: parsed.event },
      });
    }

    if (parsed.id === null || !VALID_SSE_ID_RE.test(parsed.id)) {
      throw new ApiError(`Invalid SSE event id: ${String(parsed.id)}`, {
        status: 502,
        code: "SSE_PROTOCOL_ERROR",
        details: { id: parsed.id },
      });
    }
    const numericId = Number(parsed.id);
    if (numericId <= lastNumericId) {
      throw new ApiError(
        `Non-monotonic or duplicate SSE event id ${numericId} (last=${lastNumericId})`,
        {
          status: 502,
          code: "SSE_PROTOCOL_ERROR",
          details: { id: numericId, last_id: lastNumericId },
        }
      );
    }
    lastNumericId = numericId;

    switch (parsed.event) {
      case "meta":
        if (phase !== "init") {
          throw new ApiError("Duplicate or out-of-order SSE meta event", {
            status: 502,
            code: "SSE_PROTOCOL_ERROR",
          });
        }
        phase = "meta";
        if (handlers.onMeta) handlers.onMeta(parsed.data, parsed.id);
        break;
      case "tool_start":
        if (phase !== "meta" && phase !== "tools") {
          throw new ApiError("Out-of-order SSE tool_start event", {
            status: 502,
            code: "SSE_PROTOCOL_ERROR",
          });
        }
        phase = "tools";
        if (handlers.onToolStart) handlers.onToolStart(parsed.data, parsed.id);
        break;
      case "tool_result":
        if (phase !== "tools") {
          throw new ApiError("Out-of-order SSE tool_result event", {
            status: 502,
            code: "SSE_PROTOCOL_ERROR",
          });
        }
        if (handlers.onToolResult) handlers.onToolResult(parsed.data, parsed.id);
        break;
      case "delta":
        if (phase !== "meta" && phase !== "tools" && phase !== "delta") {
          throw new ApiError("Out-of-order SSE delta event", {
            status: 502,
            code: "SSE_PROTOCOL_ERROR",
          });
        }
        phase = "delta";
        if (handlers.onDelta) handlers.onDelta(parsed.data, parsed.id);
        break;
      case "done":
        if (phase === "init") {
          throw new ApiError("SSE done received before meta", {
            status: 502,
            code: "SSE_PROTOCOL_ERROR",
          });
        }
        phase = "terminal";
        terminalReceived = true;
        finalResponse = parsed.data;
        if (handlers.onDone) handlers.onDone(parsed.data, parsed.id);
        break;
      case "error": {
        phase = "terminal";
        terminalReceived = true;
        const env = parsed.data && parsed.data.error ? parsed.data.error : parsed.data;
        const apiErr = new ApiError(env?.message ?? "Stream error", {
          status: 500,
          code: env?.code ?? "STREAM_ERROR",
          details: env?.details ?? null,
        });
        if (handlers.onError) handlers.onError(apiErr, parsed.id);
        throw apiErr;
      }
      default:
        break;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });

      let match;
      const boundary = /\r?\n\r?\n/;
      while ((match = boundary.exec(buffer)) !== null) {
        const block = buffer.slice(0, match.index);
        buffer = buffer.slice(match.index + match[0].length);
        dispatchBlock(block);
      }
    }

    if (buffer.trim().length > 0) {
      dispatchBlock(buffer);
    }

    if (!terminalReceived) {
      const truncErr = new ApiError("SSE stream truncated before terminal done/error frame", {
        status: 502,
        code: "STREAM_TRUNCATED",
        details: { last_id: lastNumericId, phase },
      });
      if (handlers.onError) handlers.onError(truncErr, null);
      throw truncErr;
    }
  } finally {
    reader.releaseLock();
  }

  return finalResponse;
}
