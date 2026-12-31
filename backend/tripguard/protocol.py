"""Narrow service protocol and domain exception hierarchy for TripGuard."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from tripguard.contracts import (
    BenchmarkResponse,
    CompareRequest,
    CompareResponse,
    DisruptionRequest,
    DisruptionResponse,
    ErrorCode,
    EvaluateRequest,
    EvaluationResponse,
    FeeCliffRequest,
    FeeCliffResponse,
    ReplanRequest,
    ReplanResponse,
    ScenarioId,
    ScenarioList,
    ScenarioResponse,
)


class TripGuardError(Exception):
    """Base domain exception mapped to the unified HTTP/MCP error envelope."""

    status_code: int = 500
    code: ErrorCode = "INVARIANT_VIOLATION"

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details: dict[str, Any] = dict(details) if details else {}

    def to_envelope(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class ScenarioNotFoundError(TripGuardError):
    status_code = 404
    code: ErrorCode = "SCENARIO_NOT_FOUND"


class PlanNotFoundError(TripGuardError):
    status_code = 404
    code: ErrorCode = "PLAN_NOT_FOUND"


class PlanConflictError(TripGuardError):
    status_code = 409
    code: ErrorCode = "PLAN_CONFLICT"


class DuplicateEventError(TripGuardError):
    status_code = 409
    code: ErrorCode = "DUPLICATE_EVENT"


class StaleObservationError(TripGuardError):
    status_code = 409
    code: ErrorCode = "STALE_OBSERVATION"


class ValidationFailedError(TripGuardError):
    status_code = 422
    code: ErrorCode = "VALIDATION_ERROR"


class InvalidItineraryError(TripGuardError):
    status_code = 422
    code: ErrorCode = "INVALID_ITINERARY"


class InvalidPMFError(TripGuardError):
    status_code = 422
    code: ErrorCode = "INVALID_PMF"


class ImpossibleObservationError(TripGuardError):
    status_code = 422
    code: ErrorCode = "IMPOSSIBLE_OBSERVATION"


class ActionUnavailableError(TripGuardError):
    status_code = 422
    code: ErrorCode = "ACTION_UNAVAILABLE"


class ModelTooLargeError(TripGuardError):
    status_code = 422
    code: ErrorCode = "MODEL_TOO_LARGE"


class InvariantViolationError(TripGuardError):
    status_code = 500
    code: ErrorCode = "INVARIANT_VIOLATION"


class AgentUnavailableError(TripGuardError):
    status_code = 503
    code: ErrorCode = "AGENT_UNAVAILABLE"


@runtime_checkable
class TripGuardServiceProtocol(Protocol):
    """Single narrow protocol backing HTTP routes, Agent Copilot, and MCP stdio."""

    async def list_scenarios(self) -> ScenarioList: ...

    async def get_scenario(self, scenario_id: ScenarioId) -> ScenarioResponse: ...

    async def evaluate(self, request: EvaluateRequest) -> EvaluationResponse: ...

    async def compare(self, request: CompareRequest) -> CompareResponse: ...

    async def fee_cliff(self, request: FeeCliffRequest) -> FeeCliffResponse: ...

    async def report_disruption(self, request: DisruptionRequest) -> DisruptionResponse: ...

    async def replan(self, request: ReplanRequest) -> ReplanResponse: ...

    async def benchmark_summary(self) -> BenchmarkResponse: ...
