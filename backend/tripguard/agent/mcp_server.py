"""Strict MCP 2025-11-25 stdio JSON-RPC 2.0 server for TripGuard (`tripguard-mcp`)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from enum import Enum
from typing import Any, TextIO

from tripguard.agent.tools import ToolRegistry
from tripguard.protocol import TripGuardError, TripGuardServiceProtocol

MCP_PROTOCOL_VERSION = "2025-11-25"
SERVER_NAME = "tripguard"
SERVER_VERSION = "1.0.0"

SERVER_INSTRUCTIONS = (
    "TripGuard (行程防崩盾) probabilistic travel risk simulator and fee-cliff optimal-stopping "
    "advisor. Read-only tools never mutate plans. report_disruption and replan default to "
    "persist=false (preview); setting persist=true updates TripGuard plan records via atomic "
    "CAS only and NEVER books, changes, cancels, or refunds real commercial tickets or hotels."
)

# JSON-RPC 2.0 standard error codes
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603


class LifecycleState(Enum):
    """Strict MCP handshake state machine: NEW -> INITIALIZING -> READY."""

    NEW = "NEW"
    INITIALIZING = "INITIALIZING"
    READY = "READY"


def _configure_stderr_logging() -> logging.Logger:
    logger = logging.getLogger("tripguard.mcp")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric token rejected: {token}")


def _json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _make_result(req_id: str | int, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _make_error(
    req_id: str | int | None,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class TripGuardMCPServer:
    """Protocol-strict MCP 2025-11-25 JSON-RPC 2.0 server backed by TripGuardServiceProtocol."""

    def __init__(self, service: TripGuardServiceProtocol) -> None:
        self._registry = ToolRegistry(service)
        self._state = LifecycleState.NEW
        self._logger = _configure_stderr_logging()

    @property
    def state(self) -> LifecycleState:
        return self._state

    async def handle_raw_line(self, line: str) -> str | None:
        """Parse and dispatch one newline-delimited JSON-RPC frame; return reply line or None."""
        try:
            payload = json.loads(line, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError):
            return _json_dumps_strict(_make_error(None, ERR_PARSE, "Parse error"))

        try:
            response = await self.handle_message(payload)
        except Exception:
            self._logger.exception("Unhandled error while processing MCP JSON-RPC frame")
            req_id = (
                payload.get("id")
                if isinstance(payload, dict)
                and isinstance(payload.get("id"), (str, int))
                and not isinstance(payload.get("id"), bool)
                else None
            )
            return _json_dumps_strict(_make_error(req_id, ERR_INTERNAL, "Internal error"))

        if response is None:
            return None
        return _json_dumps_strict(response)

    async def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Handle a decoded JSON-RPC 2.0 message dictionary."""
        if not isinstance(msg, dict):
            return _make_error(None, ERR_INVALID_REQUEST, "Invalid Request: expected JSON object")

        if msg.get("jsonrpc") != "2.0":
            return _make_error(None, ERR_INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'")

        has_id = "id" in msg
        req_id: str | int | None = None
        if has_id:
            raw_id = msg["id"]
            if raw_id is None or isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
                return _make_error(
                    None,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: 'id' must be a non-null string or integer",
                )
            req_id = raw_id

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return _make_error(
                req_id,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'method' must be a non-empty string",
            )

        params = msg.get("params")

        # Notifications (no id field) never emit a JSON-RPC response.
        if not has_id:
            self._handle_notification(method, params)
            return None

        assert req_id is not None
        return await self._handle_request(req_id, method, params)

    def _handle_notification(self, method: str, _params: Any) -> None:
        if method == "notifications/initialized":
            if self._state is LifecycleState.INITIALIZING:
                self._state = LifecycleState.READY
                self._logger.info("MCP server transitioned to READY")
            return
        if method == "notifications/cancelled":
            return
        self._logger.debug("Ignoring notification method=%s in state=%s", method, self._state.value)

    async def _handle_request(
        self,
        req_id: str | int,
        method: str,
        params: Any,
    ) -> dict[str, Any]:
        if method == "ping":
            if params is not None and not isinstance(params, dict):
                return _make_error(req_id, ERR_INVALID_PARAMS, "ping params must be an object")
            return _make_result(req_id, {})

        if method == "initialize":
            return self._handle_initialize(req_id, params)

        if self._state is not LifecycleState.READY:
            return _make_error(req_id, ERR_INVALID_REQUEST, "Server not initialized")

        if method == "tools/list":
            if params is not None and not isinstance(params, dict):
                return _make_error(
                    req_id, ERR_INVALID_PARAMS, "tools/list params must be an object"
                )
            return _make_result(req_id, {"tools": self._registry.mcp_tool_definitions()})

        if method == "tools/call":
            return await self._handle_tools_call(req_id, params)

        return _make_error(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_initialize(self, req_id: str | int, params: Any) -> dict[str, Any]:
        if self._state is not LifecycleState.NEW:
            return _make_error(req_id, ERR_INVALID_REQUEST, "Server already initialized")

        if not isinstance(params, dict):
            return _make_error(req_id, ERR_INVALID_PARAMS, "initialize params must be an object")

        protocol_version = params.get("protocolVersion")
        if not isinstance(protocol_version, str) or not protocol_version.strip():
            return _make_error(
                req_id,
                ERR_INVALID_PARAMS,
                "initialize requires non-empty string 'protocolVersion'",
            )

        capabilities = params.get("capabilities")
        if not isinstance(capabilities, dict):
            return _make_error(
                req_id,
                ERR_INVALID_PARAMS,
                "initialize requires object 'capabilities'",
            )

        client_info = params.get("clientInfo")
        if (
            not isinstance(client_info, dict)
            or not isinstance(client_info.get("name"), str)
            or not client_info["name"].strip()
            or not isinstance(client_info.get("version"), str)
            or not client_info["version"].strip()
        ):
            return _make_error(
                req_id,
                ERR_INVALID_PARAMS,
                "initialize requires object 'clientInfo' with non-empty 'name' and 'version'",
            )

        self._state = LifecycleState.INITIALIZING
        self._logger.info("MCP initialize accepted (client protocolVersion=%s)", protocol_version)
        return _make_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": SERVER_INSTRUCTIONS,
            },
        )

    async def _handle_tools_call(self, req_id: str | int, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _make_error(req_id, ERR_INVALID_PARAMS, "tools/call params must be an object")

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _make_error(req_id, ERR_INVALID_PARAMS, "tools/call requires string 'name'")

        if not self._registry.has_tool(tool_name):
            return _make_error(req_id, ERR_INVALID_PARAMS, f"Unknown tool: {tool_name}")

        raw_args = params.get("arguments", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return _make_error(
                req_id,
                ERR_INVALID_PARAMS,
                "tools/call 'arguments' must be an object",
            )

        try:
            _dto, payload = await self._registry.call_tool(tool_name, raw_args)
        except TripGuardError as exc:
            envelope_json = _json_dumps_strict(exc.to_envelope())
            return _make_result(
                req_id,
                {
                    "content": [{"type": "text", "text": envelope_json}],
                    "isError": True,
                },
            )

        payload_json = _json_dumps_strict(payload)
        return _make_result(
            req_id,
            {
                "content": [{"type": "text", "text": payload_json}],
                "structuredContent": payload,
                "isError": False,
            },
        )

    async def serve_streams(self, reader: TextIO, writer: TextIO) -> None:
        """Serve newline-delimited JSON-RPC 2.0 over text streams until EOF."""
        for raw_line in reader:
            stripped = raw_line.strip()
            if not stripped:
                continue
            reply = await self.handle_raw_line(stripped)
            if reply is not None:
                writer.write(reply + "\n")
                writer.flush()


def _build_default_service() -> tuple[TripGuardServiceProtocol, Any]:
    """Lazily construct the default TripGuardService via tripguard.main for CLI usage."""
    from tripguard.main import create_app  # noqa: PLC0415

    app = create_app()
    svc: TripGuardServiceProtocol = app.state.service
    repo = getattr(app.state, "repository", None)
    closer = getattr(repo, "close", None)
    return svc, closer


def main() -> None:
    """CLI entrypoint for `tripguard-mcp` and `python -m tripguard.agent.mcp_server`."""
    logger = _configure_stderr_logging()
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    service, closer = _build_default_service()
    server = TripGuardMCPServer(service)
    logger.info("TripGuard MCP stdio server started (protocol %s)", MCP_PROTOCOL_VERSION)
    try:
        asyncio.run(server.serve_streams(sys.stdin, sys.stdout))
    except KeyboardInterrupt:
        logger.info("TripGuard MCP stdio server interrupted")
    finally:
        if callable(closer):
            try:
                closer()
            except Exception:
                logger.exception("Error while closing TripGuard service")


if __name__ == "__main__":
    main()
