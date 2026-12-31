"""Tests for /api/agent/chat (JSON + UTF-8 SSE), /api/agent/replan CAS, and isolation."""

from __future__ import annotations

import ast
import codecs
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from .conftest import StubTripGuardService


def _parse_sse_stream_with_arbitrary_byte_splits(
    raw_bytes: bytes,
    chunk_size: int,
) -> list[dict[str, Any]]:
    """Decode raw SSE bytes split at arbitrary byte offsets (mid-UTF-8 multibyte chars)."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    events: list[dict[str, Any]] = []

    for offset in range(0, len(raw_bytes), chunk_size):
        piece = raw_bytes[offset : offset + chunk_size]
        buffer += decoder.decode(piece, final=False)
        while "\n\n" in buffer:
            block, buffer = buffer.split("\n\n", 1)
            events.append(_parse_sse_block(block))

    buffer += decoder.decode(b"", final=True)
    if buffer.strip():
        events.append(_parse_sse_block(buffer))
    return events


def _parse_sse_block(block: str) -> dict[str, Any]:
    event_id: int | None = None
    event_name = ""
    data_lines: list[str] = []
    for line in block.splitlines():
        if line.startswith("id: "):
            event_id = int(line[4:])
        elif line.startswith("event: "):
            event_name = line[7:]
        elif line.startswith("data: "):
            data_lines.append(line[6:])
    return {
        "id": event_id,
        "event": event_name,
        "data": json.loads("\n".join(data_lines)),
    }


async def test_api_02_chat_json_and_sse_equivalence_and_utf8_splits(
    agent_app: FastAPI,
) -> None:
    transport = httpx.ASGITransport(app=agent_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        req_body = {
            "scenario_id": "case_a_fee_cliff_window",
            "message": "费率悬崖是几点？请对比硬扛与改签方案。",
            "locale": "zh-CN",
            "stream": False,
        }
        json_resp = await client.post("/api/agent/chat", json=req_body)
        assert json_resp.status_code == 200
        json_payload = json_resp.json()

        sse_resp = await client.post(
            "/api/agent/chat",
            json={**req_body, "stream": True},
        )
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        assert "charset=utf-8" in sse_resp.headers["content-type"].lower()
        assert sse_resp.headers["cache-control"] == "no-cache, no-transform"
        assert sse_resp.headers["x-accel-buffering"] == "no"

        raw_bytes = sse_resp.content
        # Verify mid-character UTF-8 splits (1, 5, 13 bytes) decode losslessly.
        for step in (1, 5, 13):
            events = _parse_sse_stream_with_arbitrary_byte_splits(raw_bytes, step)
            ids = [ev["id"] for ev in events]
            assert ids == list(range(1, len(events) + 1))

            names = [ev["event"] for ev in events]
            assert names[0] == "meta"
            assert names[-1] == "done"
            assert names.count("done") == 1
            assert "error" not in names

            # Check strict tool_start -> tool_result pairing before deltas.
            idx = 1
            tool_pairs = 0
            while idx < len(names) and names[idx] == "tool_start":
                assert names[idx + 1] == "tool_result"
                assert events[idx]["data"]["call_id"] == events[idx + 1]["data"]["call_id"]
                assert events[idx]["data"]["tool"] == events[idx + 1]["data"]["tool"]
                assert events[idx + 1]["data"]["ok"] is True
                tool_pairs += 1
                idx += 2
            assert tool_pairs >= 1

            delta_texts: list[str] = []
            while idx < len(names) - 1:
                assert names[idx] == "delta"
                delta_texts.append(events[idx]["data"]["text"])
                idx += 1

            done_payload = events[-1]["data"]
            assert "".join(delta_texts) == done_payload["text"]
            assert done_payload == json_payload
            assert events[0]["data"]["snapshot_id"] == json_payload["version"]["snapshot_id"]

        # Also verify Accept: text/event-stream triggers SSE even with stream=False.
        accept_resp = await client.post(
            "/api/agent/chat",
            json=req_body,
            headers={"Accept": "text/event-stream"},
        )
        assert accept_resp.status_code == 200
        assert "text/event-stream" in accept_resp.headers["content-type"]
        accept_events = _parse_sse_stream_with_arbitrary_byte_splits(accept_resp.content, 7)
        assert accept_events[-1]["event"] == "done"
        assert accept_events[-1]["data"] == json_payload


async def test_api_02_sse_domain_error_envelope_and_pre_stream_422(
    agent_app: FastAPI,
) -> None:
    transport = httpx.ASGITransport(app=agent_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Pre-stream invalid input returns HTTP 422 (never opens an SSE stream).
        bad_resp = await client.post(
            "/api/agent/chat",
            json={
                "scenario_id": "case_a_fee_cliff_window",
                "plan_id": "plan_cas",
                "message": "invalid dual source",
                "stream": True,
            },
        )
        assert bad_resp.status_code == 422

        # Domain error inside SSE emits standard error envelope and terminates cleanly.
        err_resp = await client.post(
            "/api/agent/chat",
            json={
                "plan_id": "nonexistent_plan",
                "message": "check my plan",
                "stream": True,
            },
        )
        assert err_resp.status_code == 200
        events = _parse_sse_stream_with_arbitrary_byte_splits(err_resp.content, 5)
        names = [ev["event"] for ev in events]
        assert names[0] == "meta"
        assert names[-1] == "error"
        assert "done" not in names
        assert events[-1]["data"]["error"]["code"] == "PLAN_NOT_FOUND"
        # Failed tool trace preserved before error frame.
        assert "tool_start" in names
        assert "tool_result" in names
        tr = next(ev for ev in events if ev["event"] == "tool_result")
        assert tr["data"]["ok"] is False


async def test_agent_replan_cas_conflict_and_duplicate_event(
    agent_app: FastAPI,
    stub_service: StubTripGuardService,
) -> None:
    transport = httpx.ASGITransport(app=agent_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Preview replan (persist=false default) never mutates state.
        preview = await client.post(
            "/api/agent/replan",
            json={"scenario_id": "case_a_fee_cliff_window"},
        )
        assert preview.status_code == 200
        assert preview.json()["persisted"] is False
        assert stub_service.mutated_calls == 0

        # Stale CAS counters -> 409 PLAN_CONFLICT.
        conflict = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_cas",
                "persist": True,
                "expected_revision": 99,
                "expected_state_seq": 1,
            },
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "PLAN_CONFLICT"

        # Conflicting duplicate event_id -> 409 DUPLICATE_EVENT.
        dup = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_cas",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 1,
                "events": [
                    {"id": "ev_1", "at": "2026-12-30T22:05:00Z", "kind": "clock"},
                ],
            },
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "DUPLICATE_EVENT"

        # Valid CAS update succeeds and increments revision.
        ok = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_cas",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 1,
                "events": [
                    {"id": "ev_new", "at": "2026-12-30T22:05:00Z", "kind": "clock"},
                ],
            },
        )
        assert ok.status_code == 200
        assert ok.json()["persisted"] is True
        assert ok.json()["version"]["revision"] == 2
        assert ok.json()["version"]["state_seq"] == 2


def test_dependency_isolation_no_engine_or_storage_imports() -> None:
    """Enforce architecture rule: agent/* NEVER imports tripguard.engine or tripguard.storage."""
    agent_dir = Path(__file__).resolve().parents[2] / "backend" / "tripguard" / "agent"
    py_files = sorted(agent_dir.glob("*.py"))
    assert len(py_files) == 6

    forbidden_prefixes = ("tripguard.engine", "tripguard.storage")
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import {alias.name} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden import {node.module} in {path.name}"
                )
