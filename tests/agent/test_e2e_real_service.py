"""End-to-end tests against real TripGuardService, FastAPI app, and real stdio MCP subprocesses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from tripguard.agent.grounding import resolve_pointer, verify_grounded_text
from tripguard.agent.mcp_server import ERR_INVALID_REQUEST, MCP_PROTOCOL_VERSION
from tripguard.agent.tools import TOOL_NAMES
from tripguard.contracts import ChatResponse
from tripguard.main import create_app

from .test_router_sse import _parse_sse_stream_with_arbitrary_byte_splits

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_EXE = REPO_ROOT / ".venv" / "Scripts" / "tripguard-mcp.exe"


@pytest.mark.parametrize(
    ("scenario_id", "expected_rec", "message"),
    [
        (
            "case_a_fee_cliff_window",
            "HOLD_UNTIL_CLIFF",
            "现在该立刻改签还是等到费率悬崖再决定？",
        ),
        (
            "case_b_correlated_hub_flip",
            "REBOOK_NOW",
            "枢纽风暴关联度 κ 变化会怎样影响最优决策？",
        ),
        (
            "case_c_feeder_rescue",
            "SWITCH_FEEDER",
            "请对比地铁和网约车接驳方案的预期损失与准点率",
        ),
        (
            "case_d_stranding_min_loss",
            "ABORT_MIN_LOSS",
            "为什么在极端滞留场景下会建议主动止损放弃？",
        ),
    ],
)
async def test_e2e_real_service_golden_cases_json_and_sse(
    tmp_path: Path,
    scenario_id: str,
    expected_rec: str,
    message: str,
) -> None:
    app = create_app(db_path=tmp_path / "e2e.sqlite3")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["agent_available"] is True

        req = {
            "scenario_id": scenario_id,
            "message": message,
            "locale": "zh-CN",
            "stream": False,
        }
        resp = await client.post("/api/agent/chat", json=req)
        assert resp.status_code == 200
        chat = ChatResponse.model_validate(resp.json())
        assert chat.recommendation == expected_rec
        assert chat.comparison is not None
        assert chat.evidence

        compare_payload = chat.comparison.model_dump(mode="json")
        for ev in chat.evidence:
            assert ev.snapshot_id == chat.version.snapshot_id
            if ev.tool == "compare_strategies":
                resolved = resolve_pointer(compare_payload, ev.pointer)
                if isinstance(ev.value, float):
                    assert abs(float(resolved) - ev.value) < 1e-9
                else:
                    assert resolved == ev.value

        report = verify_grounded_text(
            chat.text,
            chat.evidence,
            chat.comparison,
            timezone_name=chat.comparison.timezone,
        )
        assert report.ok, f"D6 violation on {scenario_id}: {report.reasons}\n{chat.text}"

        # SSE equivalence against real engine.
        sse_resp = await client.post("/api/agent/chat", json={**req, "stream": True})
        assert sse_resp.status_code == 200
        events = _parse_sse_stream_with_arbitrary_byte_splits(sse_resp.content, 11)
        assert events[0]["event"] == "meta"
        assert events[-1]["event"] == "done"
        assert events[-1]["data"] == resp.json()
    app.state.repository.close()


async def test_e2e_real_service_stale_plan_recompute_and_cas(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "stale_cas.sqlite3")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Create plan via /api/agent/replan (0, 0).
        created = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_e2e_1",
                "scenario_id": "case_a_fee_cliff_window",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 0,
            },
        )
        assert created.status_code == 200
        c_body = created.json()
        assert c_body["persisted"] is True
        assert c_body["version"]["revision"] == 1
        assert c_body["version"]["state_seq"] == 0
        assert c_body["version"]["stale"] is False

        # 2. Inject a live disruption -> state_seq becomes 1 while based_on_state_seq stays 0!
        disrupt = await client.post(
            "/api/disruptions",
            json={
                "plan_id": "plan_e2e_1",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 0,
                "events": [
                    {
                        "id": "obs_warn_1",
                        "at": "2026-12-30T23:29:00Z",
                        "kind": "signal",
                        "signal_id": "warn",
                        "value": 1,
                    }
                ],
            },
        )
        assert disrupt.status_code == 200
        d_body = disrupt.json()
        assert d_body["version"]["state_seq"] == 1
        assert d_body["version"]["stale"] is True

        # 3. Chat against stale plan_id triggers fresh preview recomputation without mutating plan.
        sse_resp = await client.post(
            "/api/agent/chat",
            json={
                "plan_id": "plan_e2e_1",
                "message": "收到新预警后现在该怎么选？",
                "stream": True,
            },
        )
        assert sse_resp.status_code == 200
        events = _parse_sse_stream_with_arbitrary_byte_splits(sse_resp.content, 9)
        tool_names = [e["data"]["tool"] for e in events if e["event"] == "tool_start"]
        assert "compare_strategies" in tool_names
        assert "replan" in tool_names
        done_chat = ChatResponse.model_validate(events[-1]["data"])
        assert "新观测更新" in done_chat.text
        assert done_chat.version.revision == 1
        assert done_chat.version.state_seq == 1

        # 4. Stale CAS replan rejected with 409 PLAN_CONFLICT.
        conflict = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_e2e_1",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 0,
            },
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "PLAN_CONFLICT"

        # 5. Valid CAS replan advances revision to 2 and clears stale flag.
        updated = await client.post(
            "/api/agent/replan",
            json={
                "plan_id": "plan_e2e_1",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 1,
            },
        )
        assert updated.status_code == 200
        assert updated.json()["version"]["revision"] == 2
        assert updated.json()["version"]["stale"] is False
    app.state.repository.close()


def _run_mcp_stdio_session(cmd: list[str], db_path: Path) -> list[dict[str, Any]]:
    env = dict(os.environ)
    env["TRIPGUARD_DB_PATH"] = str(db_path)
    env["PYTHONUTF8"] = "1"

    frames = [
        # 1. Pre-init tools/list MUST fail with -32600.
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        # 2. Initialize handshake.
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "subprocess-test", "version": "1.0"},
            },
        },
        # 3. Initialized notification (no response).
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        # 4. tools/list -> exact 7 tools.
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        # 5. Real compare_strategies call on Case A.
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "compare_strategies",
                "arguments": {"scenario_id": "case_a_fee_cliff_window"},
            },
        },
        # 6. Persist a plan via replan(persist=true) to verify SQLite WAL persistence.
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "replan",
                "arguments": {
                    "plan_id": "plan_mcp_shared",
                    "scenario_id": "case_b_correlated_hub_flip",
                    "persist": True,
                    "expected_revision": 0,
                    "expected_state_seq": 0,
                },
            },
        },
        # 7. Duplicate create on same plan_id -> isError=true PLAN_CONFLICT.
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "replan",
                "arguments": {
                    "plan_id": "plan_mcp_shared",
                    "scenario_id": "case_b_correlated_hub_flip",
                    "persist": True,
                    "expected_revision": 0,
                    "expected_state_seq": 0,
                },
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(f, ensure_ascii=False) for f in frames) + "\n"
    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(REPO_ROOT),
        timeout=30,
        check=True,
    )

    # Every single stdout line MUST be valid JSON-RPC 2.0 (zero stray logs on stdout!).
    raw_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(raw_lines) == 6, f"Expected 6 JSON-RPC replies, got {len(raw_lines)}: {proc.stdout}"
    return [json.loads(line) for line in raw_lines]


@pytest.mark.parametrize(
    "cmd_kind",
    ["python_module", "console_script"],
)
async def test_mcp_stdio_real_subprocess_and_cross_process_sqlite(
    tmp_path: Path,
    cmd_kind: str,
) -> None:
    if cmd_kind == "python_module":
        cmd = [sys.executable, "-m", "tripguard.agent.mcp_server"]
    else:
        assert MCP_EXE.is_file(), f"Missing console script: {MCP_EXE}"
        cmd = [str(MCP_EXE)]

    db_path = tmp_path / f"mcp_{cmd_kind}.sqlite3"
    replies = _run_mcp_stdio_session(cmd, db_path)

    # 1. Pre-init tools/list rejected with -32600.
    assert replies[0]["id"] == 1
    assert replies[0]["error"]["code"] == ERR_INVALID_REQUEST

    # 2. Initialize returns protocol 2025-11-25.
    assert replies[1]["id"] == 2
    assert replies[1]["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    # 3. tools/list returns exact 7 tools.
    assert replies[2]["id"] == 3
    tools = replies[2]["result"]["tools"]
    assert tuple(t["name"] for t in tools) == TOOL_NAMES

    # 4. compare_strategies returns real Case A engine output.
    assert replies[3]["id"] == 4
    cmp_res = replies[3]["result"]
    assert cmp_res["isError"] is False
    assert cmp_res["structuredContent"]["policy"]["recommendation"] == "HOLD_UNTIL_CLIFF"
    expected_loss = cmp_res["structuredContent"]["policy"]["metrics"]["expected_loss_cny"]
    assert abs(expected_loss - 159.174138) < 1e-5

    # 5. Persisted replan succeeded in SQLite.
    assert replies[4]["id"] == 5
    rep_res = replies[4]["result"]
    assert rep_res["isError"] is False
    mcp_snap = rep_res["structuredContent"]["version"]["snapshot_id"]
    assert rep_res["structuredContent"]["persisted"] is True

    # 6. Duplicate create returned isError=true PLAN_CONFLICT without structuredContent.
    assert replies[5]["id"] == 6
    err_res = replies[5]["result"]
    assert err_res["isError"] is True
    assert "structuredContent" not in err_res
    assert json.loads(err_res["content"][0]["text"])["error"]["code"] == "PLAN_CONFLICT"

    # 7. Cross-process consistency: FastAPI app reading the same SQLite DB sees exact snapshot_id!
    app = create_app(db_path=db_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        http_cmp = await client.post(
            "/api/itinerary/compare",
            json={"plan_id": "plan_mcp_shared"},
        )
        assert http_cmp.status_code == 200
        assert http_cmp.json()["version"]["snapshot_id"] == mcp_snap
        assert http_cmp.json()["policy"]["recommendation"] == "REBOOK_NOW"
    app.state.repository.close()
