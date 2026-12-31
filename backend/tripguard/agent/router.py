"""FastAPI agent router exporting /chat (JSON + UTF-8 SSE) and /replan."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from tripguard.agent.orchestrator import AgentOrchestrator, ToolTrace
from tripguard.contracts import ChatRequest, ChatResponse, ReplanRequest, ReplanResponse
from tripguard.protocol import TripGuardError, TripGuardServiceProtocol

_DELTA_CHUNK_CHARS = 36


def _format_sse_frame(event_id: int, event_name: str, data: dict[str, Any]) -> bytes:
    """Serialize one valid UTF-8 SSE frame with strict finite JSON."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    frame = f"id: {event_id}\nevent: {event_name}\ndata: {payload}\n\n"
    return frame.encode("utf-8")


def _chunk_text_utf8(text: str, chunk_chars: int = _DELTA_CHUNK_CHARS) -> list[str]:
    """Split text on Unicode code point boundaries so UTF-8 characters are never torn."""
    if not text:
        return []
    return [text[i : i + chunk_chars] for i in range(0, len(text), chunk_chars)]


def create_agent_router(
    service: TripGuardServiceProtocol,
    *,
    orchestrator: AgentOrchestrator | None = None,
) -> APIRouter:
    """Create the /chat and /replan router mounted by main.py under /api/agent."""
    router = APIRouter(tags=["agent"])
    active_orchestrator = orchestrator or AgentOrchestrator(service)

    @router.post("/chat", response_model=None)
    async def agent_chat(
        payload: ChatRequest,
        http_request: Request,
    ) -> ChatResponse | StreamingResponse:
        accept = http_request.headers.get("accept", "")
        should_stream = payload.stream or ("text/event-stream" in accept.lower())

        if not should_stream:
            return await active_orchestrator.chat(payload)

        async def event_stream() -> AsyncIterator[bytes]:
            seq_id = 0

            def next_id() -> int:
                nonlocal seq_id
                seq_id += 1
                return seq_id

            traces: list[ToolTrace] = []
            try:
                execution = await active_orchestrator.execute_chat(payload, trace_sink=traces)
            except TripGuardError as exc:
                yield _format_sse_frame(
                    next_id(),
                    "meta",
                    {
                        "plan_id": payload.plan_id,
                        "revision": 0,
                        "state_seq": 0,
                        "snapshot_id": None,
                    },
                )
                for trace in traces:
                    yield _format_sse_frame(
                        next_id(),
                        "tool_start",
                        {"call_id": trace.call_id, "tool": trace.tool},
                    )
                    yield _format_sse_frame(
                        next_id(),
                        "tool_result",
                        {
                            "call_id": trace.call_id,
                            "tool": trace.tool,
                            "ok": trace.ok,
                            "snapshot_id": trace.snapshot_id,
                        },
                    )
                yield _format_sse_frame(next_id(), "error", exc.to_envelope())
                return
            except Exception:
                yield _format_sse_frame(
                    next_id(),
                    "meta",
                    {
                        "plan_id": payload.plan_id,
                        "revision": 0,
                        "state_seq": 0,
                        "snapshot_id": None,
                    },
                )
                for trace in traces:
                    yield _format_sse_frame(
                        next_id(),
                        "tool_start",
                        {"call_id": trace.call_id, "tool": trace.tool},
                    )
                    yield _format_sse_frame(
                        next_id(),
                        "tool_result",
                        {
                            "call_id": trace.call_id,
                            "tool": trace.tool,
                            "ok": trace.ok,
                            "snapshot_id": trace.snapshot_id,
                        },
                    )
                yield _format_sse_frame(
                    next_id(),
                    "error",
                    {
                        "error": {
                            "code": "INVARIANT_VIOLATION",
                            "message": "Internal agent execution error.",
                            "details": {},
                        }
                    },
                )
                return

            resp = execution.response
            version = resp.version

            # 1. meta frame
            yield _format_sse_frame(
                next_id(),
                "meta",
                {
                    "plan_id": version.plan_id,
                    "revision": version.revision,
                    "state_seq": version.state_seq,
                    "snapshot_id": version.snapshot_id,
                },
            )

            # 2. tool_start -> tool_result pairs
            for trace in execution.traces:
                yield _format_sse_frame(
                    next_id(),
                    "tool_start",
                    {"call_id": trace.call_id, "tool": trace.tool},
                )
                yield _format_sse_frame(
                    next_id(),
                    "tool_result",
                    {
                        "call_id": trace.call_id,
                        "tool": trace.tool,
                        "ok": trace.ok,
                        "snapshot_id": trace.snapshot_id,
                    },
                )

            # 3. delta frames (guaranteed D6-verified text, valid UTF-8 chunking)
            for chunk in _chunk_text_utf8(resp.text):
                yield _format_sse_frame(next_id(), "delta", {"text": chunk})

            # 4. single terminal done frame with complete serialized ChatResponse
            yield _format_sse_frame(next_id(), "done", resp.model_dump(mode="json"))

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @router.post("/replan", response_model=ReplanResponse)
    async def agent_replan(payload: ReplanRequest) -> ReplanResponse:
        return await active_orchestrator.replan(payload)

    return router
