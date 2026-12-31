"""Exact 7-tool registry and JSON Schema Draft 2020-12 builder for TripGuard."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from tripguard.contracts import (
    CompareRequest,
    CompareResponse,
    DisruptionRequest,
    DisruptionResponse,
    EvaluateRequest,
    EvaluationResponse,
    FeeCliffRequest,
    FeeCliffResponse,
    FrozenDTO,
    ReplanRequest,
    ReplanResponse,
    ScenarioId,
    ScenarioList,
    ScenarioResponse,
)
from tripguard.protocol import (
    InvalidItineraryError,
    InvalidPMFError,
    ModelTooLargeError,
    TripGuardServiceProtocol,
    ValidationFailedError,
)

JSON_SCHEMA_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
MINUTE_RFC3339_PATTERN = r"^\d{4}-\d\d-\d\dT\d\d:\d\d:00(Z|[+-]\d\d:\d\d)$"

TOOL_NAMES: tuple[str, ...] = (
    "list_scenarios",
    "get_scenario",
    "evaluate_itinerary",
    "compare_strategies",
    "fee_cliff",
    "report_disruption",
    "replan",
)

_NON_NULL_SOURCE_KEYS: tuple[str, ...] = ("scenario_id", "trip", "plan_id")
_NON_NULL_CAS_KEYS: tuple[str, ...] = ("expected_revision", "expected_state_seq")


class ListScenariosRequest(FrozenDTO):
    """Empty validated request for list_scenarios."""


class GetScenarioRequest(FrozenDTO):
    """Validated request for get_scenario."""

    scenario_id: ScenarioId


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and invocation binding for one locked TripGuard tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    read_only: bool
    idempotent: bool
    source_rule: str  # "none" | "read_one_of" | "mutation_cas"
    invoker: Callable[[TripGuardServiceProtocol, Any], Awaitable[BaseModel]]


def _patch_schema_node(node: Any) -> Any:
    """Recursively enforce additionalProperties=false and minute-aligned RFC 3339 pattern."""
    if isinstance(node, list):
        return [_patch_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    patched: dict[str, Any] = {k: _patch_schema_node(v) for k, v in node.items()}

    if patched.get("type") == "object" or "properties" in patched:
        patched["additionalProperties"] = False

    if patched.get("format") == "date-time":
        patched["pattern"] = MINUTE_RFC3339_PATTERN

    return patched


def _strip_nullable_property(prop_schema: dict[str, Any]) -> dict[str, Any]:
    """Strip explicit nullability from an optional top-level property schema."""
    cleaned = dict(prop_schema)
    if cleaned.get("default") is None:
        cleaned.pop("default", None)

    any_of = cleaned.get("anyOf")
    if isinstance(any_of, list):
        non_null = [branch for branch in any_of if branch != {"type": "null"}]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            title = cleaned.get("title")
            description = cleaned.get("description")
            merged = dict(non_null[0])
            if title is not None and "title" not in merged:
                merged["title"] = title
            if description is not None and "description" not in merged:
                merged["description"] = description
            return merged
        cleaned["anyOf"] = non_null
    return cleaned


def _apply_read_source_rule(schema: dict[str, Any]) -> dict[str, Any]:
    """Enforce non-null exactly-one-of (scenario_id | trip | plan_id) in Draft 2020-12."""
    props = schema.setdefault("properties", {})
    for key in _NON_NULL_SOURCE_KEYS:
        if key in props and isinstance(props[key], dict):
            props[key] = _strip_nullable_property(props[key])

    schema["oneOf"] = [
        {"required": ["scenario_id"]},
        {"required": ["trip"]},
        {"required": ["plan_id"]},
    ]
    return schema


def _apply_mutation_cas_rule(schema: dict[str, Any]) -> dict[str, Any]:
    """Enforce persist.default=false and non-null conditional CAS rules in Draft 2020-12."""
    props = schema.setdefault("properties", {})
    for key in (*_NON_NULL_SOURCE_KEYS, *_NON_NULL_CAS_KEYS):
        if key in props and isinstance(props[key], dict):
            props[key] = _strip_nullable_property(props[key])

    persist_prop = dict(props.get("persist", {}))
    persist_prop["type"] = "boolean"
    persist_prop["default"] = False
    props["persist"] = persist_prop

    schema["if"] = {
        "properties": {"persist": {"const": True}},
        "required": ["persist"],
    }
    schema["then"] = {
        "required": ["plan_id", "expected_revision", "expected_state_seq"],
        "if": {
            "properties": {
                "expected_revision": {"const": 0},
                "expected_state_seq": {"const": 0},
            },
            "required": ["expected_revision", "expected_state_seq"],
        },
        "then": {
            "oneOf": [
                {"required": ["scenario_id"]},
                {"required": ["trip"]},
            ]
        },
        "else": {
            "not": {
                "anyOf": [
                    {"required": ["scenario_id"]},
                    {"required": ["trip"]},
                ]
            }
        },
    }
    schema["else"] = {
        "oneOf": [
            {"required": ["scenario_id"]},
            {"required": ["trip"]},
            {"required": ["plan_id"]},
        ],
        "not": {
            "anyOf": [
                {"required": ["expected_revision"]},
                {"required": ["expected_state_seq"]},
            ]
        },
    }
    return schema


def build_input_schema(spec: ToolSpec) -> dict[str, Any]:
    """Build a strict JSON Schema Draft 2020-12 inputSchema for a tool."""
    raw = spec.input_model.model_json_schema(mode="validation")
    schema: dict[str, Any] = _patch_schema_node(raw)
    schema["$schema"] = JSON_SCHEMA_DRAFT_2020_12
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    schema["additionalProperties"] = False

    if spec.source_rule == "read_one_of":
        _apply_read_source_rule(schema)
    elif spec.source_rule == "mutation_cas":
        _apply_mutation_cas_rule(schema)

    return schema


def build_output_schema(spec: ToolSpec) -> dict[str, Any]:
    """Build outputSchema directly from OutputDTO.model_json_schema(mode='serialization')."""
    schema = spec.output_model.model_json_schema(mode="serialization")
    schema["$schema"] = JSON_SCHEMA_DRAFT_2020_12
    return schema


def _validate_tool_arg_envelope(spec: ToolSpec, raw_args: dict[str, Any]) -> None:
    """Keep runtime validation strictly aligned with published Draft 2020-12 conditional schemas."""
    if spec.source_rule == "read_one_of":
        for key in _NON_NULL_SOURCE_KEYS:
            if key in raw_args and raw_args[key] is None:
                raise ValidationFailedError(
                    f"Field '{key}' must not be null when supplied.",
                    details={"field": key},
                )
        return

    if spec.source_rule == "mutation_cas":
        if "persist" in raw_args and not isinstance(raw_args["persist"], bool):
            raise ValidationFailedError(
                "Field 'persist' must be a strict JSON boolean.",
                details={"field": "persist"},
            )
        for key in (*_NON_NULL_SOURCE_KEYS, *_NON_NULL_CAS_KEYS):
            if key in raw_args and raw_args[key] is None:
                raise ValidationFailedError(
                    f"Field '{key}' must not be null when supplied.",
                    details={"field": key},
                )
        persist_val = raw_args.get("persist", False)
        if not persist_val and (
            "expected_revision" in raw_args or "expected_state_seq" in raw_args
        ):
            raise ValidationFailedError(
                "expected_revision and expected_state_seq are forbidden when persist=False.",
                details={"fields": ["expected_revision", "expected_state_seq"]},
            )


async def _call_list_scenarios(
    service: TripGuardServiceProtocol,
    _req: ListScenariosRequest,
) -> ScenarioList:
    return await service.list_scenarios()


async def _call_get_scenario(
    service: TripGuardServiceProtocol,
    req: GetScenarioRequest,
) -> ScenarioResponse:
    return await service.get_scenario(req.scenario_id)


async def _call_evaluate(
    service: TripGuardServiceProtocol,
    req: EvaluateRequest,
) -> EvaluationResponse:
    return await service.evaluate(req)


async def _call_compare(
    service: TripGuardServiceProtocol,
    req: CompareRequest,
) -> CompareResponse:
    return await service.compare(req)


async def _call_fee_cliff(
    service: TripGuardServiceProtocol,
    req: FeeCliffRequest,
) -> FeeCliffResponse:
    return await service.fee_cliff(req)


async def _call_report_disruption(
    service: TripGuardServiceProtocol,
    req: DisruptionRequest,
) -> DisruptionResponse:
    return await service.report_disruption(req)


async def _call_replan(
    service: TripGuardServiceProtocol,
    req: ReplanRequest,
) -> ReplanResponse:
    return await service.replan(req)


_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_scenarios",
        description="List the 4 built-in TripGuard Golden Demo travel scenarios.",
        input_model=ListScenariosRequest,
        output_model=ScenarioList,
        read_only=True,
        idempotent=True,
        source_rule="none",
        invoker=_call_list_scenarios,
    ),
    ToolSpec(
        name="get_scenario",
        description="Fetch a full Golden Demo scenario itinerary, signals, and fee terms.",
        input_model=GetScenarioRequest,
        output_model=ScenarioResponse,
        read_only=True,
        idempotent=True,
        source_rule="none",
        invoker=_call_get_scenario,
    ),
    ToolSpec(
        name="evaluate_itinerary",
        description=(
            "Evaluate exact 1-minute arrival PMF, Bayesian hub posterior, and loss breakdown "
            "for a single travel strategy (read-only)."
        ),
        input_model=EvaluateRequest,
        output_model=EvaluationResponse,
        read_only=True,
        idempotent=True,
        source_rule="read_one_of",
        invoker=_call_evaluate,
    ),
    ToolSpec(
        name="compare_strategies",
        description=(
            "Compare all feasible strategies, solve the Bellman fee-cliff optimal-stopping policy, "
            "and compute the exact multi-objective Pareto frontier (read-only)."
        ),
        input_model=CompareRequest,
        output_model=CompareResponse,
        read_only=True,
        idempotent=True,
        source_rule="read_one_of",
        invoker=_call_compare,
    ),
    ToolSpec(
        name="fee_cliff",
        description=(
            "Compute the piecewise 12306/airline/hotel fee-cliff schedule, forced-deferral loss "
            "curve, and exact decision_cliff_at timestamp (read-only)."
        ),
        input_model=FeeCliffRequest,
        output_model=FeeCliffResponse,
        read_only=True,
        idempotent=True,
        source_rule="read_one_of",
        invoker=_call_fee_cliff,
    ),
    ToolSpec(
        name="report_disruption",
        description=(
            "Ingest live delay/signal/position/clock observations and re-evaluate risk. "
            "Defaults to persist=false (preview); persist=true updates TripGuard plan state "
            "using atomic CAS and never modifies commercial tickets."
        ),
        input_model=DisruptionRequest,
        output_model=DisruptionResponse,
        read_only=False,
        idempotent=False,
        source_rule="mutation_cas",
        invoker=_call_report_disruption,
    ),
    ToolSpec(
        name="replan",
        description=(
            "Optionally ingest observations and compute a fresh strategy comparison + fee-cliff "
            "replan. Defaults to persist=false (preview); persist=true updates TripGuard plan "
            "records via atomic CAS and never books, changes, or refunds commercial tickets."
        ),
        input_model=ReplanRequest,
        output_model=ReplanResponse,
        read_only=False,
        idempotent=False,
        source_rule="mutation_cas",
        invoker=_call_replan,
    ),
)

_TOOL_SPECS_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in _TOOL_SPECS}


def validation_error_to_domain_error(exc: ValidationError) -> ValidationFailedError:
    """Convert Pydantic ValidationError into a safe, contract-aligned TripGuardError."""
    errors = exc.errors()
    safe_errors: list[dict[str, Any]] = []
    detected_code: str | None = None

    for item in errors:
        msg = str(item.get("msg", "Invalid value"))
        loc = [str(part) for part in item.get("loc", ())]
        if "INVALID_PMF:" in msg:
            detected_code = "INVALID_PMF"
        elif "INVALID_ITINERARY:" in msg and detected_code is None:
            detected_code = "INVALID_ITINERARY"
        elif "MODEL_TOO_LARGE:" in msg and detected_code is None:
            detected_code = "MODEL_TOO_LARGE"
        safe_errors.append({"loc": loc, "msg": msg, "type": str(item.get("type", "value_error"))})

    summary = safe_errors[0]["msg"] if safe_errors else "Request validation failed."
    details = {"errors": safe_errors}

    if detected_code == "INVALID_PMF":
        return InvalidPMFError(summary, details=details)
    if detected_code == "INVALID_ITINERARY":
        return InvalidItineraryError(summary, details=details)
    if detected_code == "MODEL_TOO_LARGE":
        return ModelTooLargeError(summary, details=details)
    return ValidationFailedError(summary, details=details)


class ToolRegistry:
    """Registry exposing the exact 7 locked TripGuard tools for MCP and Agent Orchestrator."""

    def __init__(self, service: TripGuardServiceProtocol) -> None:
        self._service = service
        self._mcp_defs: list[dict[str, Any]] | None = None

    @property
    def tool_names(self) -> tuple[str, ...]:
        return TOOL_NAMES

    def has_tool(self, name: str) -> bool:
        return name in _TOOL_SPECS_BY_NAME

    def get_spec(self, name: str) -> ToolSpec:
        if name not in _TOOL_SPECS_BY_NAME:
            raise KeyError(f"Unknown tool: {name}")
        return _TOOL_SPECS_BY_NAME[name]

    def mcp_tool_definitions(self) -> list[dict[str, Any]]:
        """Return MCP 2025-11-25 tool descriptors for tools/list."""
        if self._mcp_defs is None:
            defs: list[dict[str, Any]] = []
            for spec in _TOOL_SPECS:
                defs.append(
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "inputSchema": build_input_schema(spec),
                        "outputSchema": build_output_schema(spec),
                        "annotations": {
                            "readOnlyHint": spec.read_only,
                            "destructiveHint": False,
                            "idempotentHint": spec.idempotent,
                            "openWorldHint": False,
                        },
                        "execution": {
                            "taskSupport": "forbidden",
                        },
                    }
                )
            self._mcp_defs = defs
        return list(self._mcp_defs)

    def openai_tool_definitions(self, *, read_only_only: bool = True) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function tool descriptors."""
        tools: list[dict[str, Any]] = []
        for spec in _TOOL_SPECS:
            if read_only_only and not spec.read_only:
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": build_input_schema(spec),
                    },
                }
            )
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[BaseModel, dict[str, Any]]:
        """Validate arguments, invoke TripGuardServiceProtocol, and return (dto, json_dict)."""
        spec = self.get_spec(name)
        raw_args = {} if arguments is None else arguments
        _validate_tool_arg_envelope(spec, raw_args)
        try:
            validated = spec.input_model.model_validate(raw_args)
        except ValidationError as exc:
            raise validation_error_to_domain_error(exc) from exc

        result_dto = await spec.invoker(self._service, validated)
        payload = result_dto.model_dump(mode="json")
        return result_dto, payload
