"""Tests for strict MCP 2025-11-25 stdio server (MCP-01, MCP-02, MCP-03 + P2-24/25)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tripguard.agent.mcp_server import (
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    MCP_PROTOCOL_VERSION,
    LifecycleState,
    TripGuardMCPServer,
)
from tripguard.agent.tools import JSON_SCHEMA_DRAFT_2020_12, MINUTE_RFC3339_PATTERN, TOOL_NAMES
from tripguard.contracts import CompareRequest

from .conftest import StubTripGuardService


def _check_replan_schema_rules(schema: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Evaluate Draft 2020-12 conditional source/CAS/non-null rules emitted by tools.py."""
    props = schema["properties"]
    for key, val in payload.items():
        if key not in props:
            return False
        prop_schema = props[key]
        if val is None:
            # Non-null properties reject explicit null.
            if prop_schema.get("type") == "null":
                continue
            any_of = prop_schema.get("anyOf", [])
            if {"type": "null"} not in any_of:
                return False
        elif prop_schema.get("type") == "boolean" and not isinstance(val, bool):
            return False

    persist_is_true = "persist" in payload and payload["persist"] is True
    if persist_is_true:
        for req_key in ("plan_id", "expected_revision", "expected_state_seq"):
            if req_key not in payload:
                return False
        if payload["expected_revision"] == 0 and payload["expected_state_seq"] == 0:
            return sum(k in payload for k in ("scenario_id", "trip")) == 1
        return "scenario_id" not in payload and "trip" not in payload

    if "expected_revision" in payload or "expected_state_seq" in payload:
        return False
    return sum(k in payload for k in ("scenario_id", "trip", "plan_id")) == 1


async def _handshake(server: TripGuardMCPServer) -> dict[str, Any]:
    init_resp = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        }
    )
    assert init_resp is not None
    assert "result" in init_resp
    assert server.state is LifecycleState.INITIALIZING

    notif_resp = await server.handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    assert notif_resp is None
    assert server.state is LifecycleState.READY
    return init_resp["result"]


async def test_mcp_01_strict_lifecycle_and_7_tools(
    stub_service: StubTripGuardService,
) -> None:
    server = TripGuardMCPServer(stub_service)
    assert server.state is LifecycleState.NEW

    # Malformed JSON and nonstandard NaN/Infinity tokens -> -32700 Parse error (P2-24).
    for bad_raw in (
        "{bad json",
        '{"jsonrpc":"2.0","id":9,"method":"ping","params":{"x":NaN}}',
        '{"jsonrpc":"2.0","id":9,"method":"ping","params":{"x":Infinity}}',
    ):
        parse_line = await server.handle_raw_line(bad_raw)
        assert parse_line is not None
        assert json.loads(parse_line)["error"]["code"] == ERR_PARSE

    # Explicit id: null -> -32600 Invalid Request.
    null_id = await server.handle_message({"jsonrpc": "2.0", "id": None, "method": "ping"})
    assert null_id is not None
    assert null_id["error"]["code"] == ERR_INVALID_REQUEST

    # ping works before initialization.
    ping_pre = await server.handle_message({"jsonrpc": "2.0", "id": "p0", "method": "ping"})
    assert ping_pre == {"jsonrpc": "2.0", "id": "p0", "result": {}}

    # Pre-init tools/list and tools/call rejected with -32600.
    pre_list = await server.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    assert pre_list is not None
    assert pre_list["error"]["code"] == ERR_INVALID_REQUEST

    pre_call = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "list_scenarios", "arguments": {}},
        }
    )
    assert pre_call is not None
    assert pre_call["error"]["code"] == ERR_INVALID_REQUEST

    # notifications/initialized before initialize does NOT transition to READY.
    assert (
        await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        is None
    )
    assert server.state is LifecycleState.NEW

    # P2-24: Incomplete initialize params MUST be rejected with -32602 without advancing state.
    for bad_init_params in (
        {"capabilities": {}},
        {"protocolVersion": MCP_PROTOCOL_VERSION},
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": None,
            "clientInfo": {"name": "audit", "version": "1"},
        },
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "audit"},
        },
    ):
        bad_init = await server.handle_message(
            {"jsonrpc": "2.0", "id": 12, "method": "initialize", "params": bad_init_params}
        )
        assert bad_init is not None
        assert bad_init["error"]["code"] == ERR_INVALID_PARAMS
        assert server.state is LifecycleState.NEW

    # Valid initialize transitions NEW -> INITIALIZING; tools/list still rejected before notif!
    init_msg = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        }
    )
    assert init_msg is not None
    result = init_msg["result"]
    assert result["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"] == {"name": "tripguard", "version": "1.0.0"}
    assert "NEVER books" in result["instructions"]
    assert server.state is LifecycleState.INITIALIZING

    mid_list = await server.handle_message({"jsonrpc": "2.0", "id": 13, "method": "tools/list"})
    assert mid_list is not None
    assert mid_list["error"]["code"] == ERR_INVALID_REQUEST

    # Complete handshake -> READY.
    await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert server.state is LifecycleState.READY

    # Second initialize rejected with -32600.
    dup_init = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        }
    )
    assert dup_init is not None
    assert dup_init["error"]["code"] == ERR_INVALID_REQUEST

    # Unknown method -> -32601.
    unknown = await server.handle_message({"jsonrpc": "2.0", "id": 15, "method": "resources/list"})
    assert unknown is not None
    assert unknown["error"]["code"] == ERR_METHOD_NOT_FOUND

    # tools/list returns exactly the 7 locked tools with Draft 2020-12 schemas & annotations.
    listed = await server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    tools = listed["result"]["tools"]
    assert tuple(t["name"] for t in tools) == TOOL_NAMES
    assert len(tools) == 7

    for t in tools:
        assert t["inputSchema"]["$schema"] == JSON_SCHEMA_DRAFT_2020_12
        assert t["inputSchema"]["additionalProperties"] is False
        assert t["outputSchema"]["$schema"] == JSON_SCHEMA_DRAFT_2020_12
        assert t["annotations"]["destructiveHint"] is False
        assert t["annotations"]["openWorldHint"] is False
        assert t["execution"] == {"taskSupport": "forbidden"}
        if t["name"] in ("report_disruption", "replan"):
            assert t["annotations"]["readOnlyHint"] is False
            assert t["annotations"]["idempotentHint"] is False
        else:
            assert t["annotations"]["readOnlyHint"] is True
            assert t["annotations"]["idempotentHint"] is True

    # Verify minute-aligned RFC 3339 pattern appears on date-time schema fields.
    compare_tool = next(t for t in tools if t["name"] == "compare_strategies")
    trip_props = compare_tool["inputSchema"]["$defs"]["Trip"]["properties"]
    assert trip_props["origin_at"]["pattern"] == MINUTE_RFC3339_PATTERN
    assert trip_props["now"]["pattern"] == MINUTE_RFC3339_PATTERN
    assert trip_props["horizon_at"]["pattern"] == MINUTE_RFC3339_PATTERN


@pytest.mark.parametrize(
    ("args", "expected_valid"),
    [
        # Positive fixtures
        ({"scenario_id": "case_a_fee_cliff_window"}, True),
        (
            {
                "scenario_id": "case_c_feeder_rescue",
                "plan_id": "plan_new_ok",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 0,
            },
            True,
        ),
        (
            {
                "plan_id": "plan_cas",
                "persist": True,
                "expected_revision": 1,
                "expected_state_seq": 1,
            },
            True,
        ),
        # Negative fixtures (P2-25 + P1-12 parity between published schema & runtime)
        ({"plan_id": None}, False),
        (
            {
                "plan_id": "plan_cas",
                "persist": True,
                "expected_revision": None,
                "expected_state_seq": 1,
            },
            False,
        ),
        (
            {
                "scenario_id": "case_a_fee_cliff_window",
                "expected_revision": None,
            },
            False,
        ),
        (
            {
                "scenario_id": "case_c_feeder_rescue",
                "plan_id": "q",
                "expected_revision": 0,
                "expected_state_seq": 0,
                "persist": "yes",
            },
            False,
        ),
        (
            {
                "scenario_id": "case_c_feeder_rescue",
                "plan_id": "q",
                "expected_revision": 0,
                "expected_state_seq": 0,
                "persist": 1,
            },
            False,
        ),
        ({"plan_id": "plan_cas", "persist": True}, False),
    ],
)
async def test_mcp_02_schema_and_runtime_parity_for_persist_and_cas(
    stub_service: StubTripGuardService,
    args: dict[str, Any],
    expected_valid: bool,
) -> None:
    server = TripGuardMCPServer(stub_service)
    await _handshake(server)

    listed = await server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    by_name = {t["name"]: t for t in listed["result"]["tools"]}
    replan_schema = by_name["replan"]["inputSchema"]
    assert replan_schema["properties"]["persist"]["default"] is False
    assert "if" in replan_schema and "then" in replan_schema and "else" in replan_schema

    # Published schema and runtime MUST agree on every positive & negative fixture!
    assert _check_replan_schema_rules(replan_schema, args) is expected_valid

    call_resp = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "replan", "arguments": args},
        }
    )
    assert call_resp is not None
    if expected_valid:
        assert call_resp["result"]["isError"] is False
    else:
        assert call_resp["result"]["isError"] is True
        assert "structuredContent" not in call_resp["result"]
        err_env = json.loads(call_resp["result"]["content"][0]["text"])
        assert err_env["error"]["code"] == "VALIDATION_ERROR"
        assert stub_service.mutated_calls == 0


async def test_mcp_03_structured_content_matches_http_and_unexpected_errors_caught(
    stub_service: StubTripGuardService,
) -> None:
    server = TripGuardMCPServer(stub_service)
    await _handshake(server)

    # structuredContent matches service DTO identically.
    direct_dto = await stub_service.compare(CompareRequest(scenario_id="case_a_fee_cliff_window"))
    mcp_resp = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "compare_strategies",
                "arguments": {"scenario_id": "case_a_fee_cliff_window"},
            },
        }
    )
    assert mcp_resp is not None
    res = mcp_resp["result"]
    assert res["isError"] is False
    expected_payload = direct_dto.model_dump(mode="json")
    assert res["structuredContent"] == expected_payload
    assert json.loads(res["content"][0]["text"]) == expected_payload

    # Business CAS conflict returns isError=true with unified error envelope (no structuredContent).
    cas_err = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "replan",
                "arguments": {
                    "plan_id": "plan_cas",
                    "persist": True,
                    "expected_revision": 42,
                    "expected_state_seq": 1,
                },
            },
        }
    )
    assert cas_err is not None
    assert cas_err["result"]["isError"] is True
    assert "structuredContent" not in cas_err["result"]
    env = json.loads(cas_err["result"]["content"][0]["text"])
    assert env["error"]["code"] == "PLAN_CONFLICT"

    # Unknown tool name -> JSON-RPC -32602.
    bad_tool = await server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}},
        }
    )
    assert bad_tool is not None
    assert bad_tool["error"]["code"] == ERR_INVALID_PARAMS

    # Unexpected per-frame exception -> -32603 without crashing loop.
    async def _boom(_req: Any) -> Any:
        raise RuntimeError("synthetic boom")

    stub_service.list_scenarios = _boom  # type: ignore[method-assign]
    boom_line = await server.handle_raw_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {"name": "list_scenarios", "arguments": {}},
            }
        )
    )
    assert boom_line is not None
    boom_parsed = json.loads(boom_line)
    assert boom_parsed["id"] == 23
    assert boom_parsed["error"]["code"] == ERR_INTERNAL

    # Loop stays alive after -32603!
    alive = await server.handle_raw_line(
        json.dumps({"jsonrpc": "2.0", "id": 24, "method": "ping"})
    )
    assert alive is not None
    assert json.loads(alive) == {"jsonrpc": "2.0", "id": 24, "result": {}}
