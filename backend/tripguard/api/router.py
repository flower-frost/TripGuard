"""8 locked backend HTTP routes and unified error envelope exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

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
    HealthResponse,
    ScenarioList,
    ScenarioResponse,
)
from tripguard.protocol import AgentUnavailableError, TripGuardError, TripGuardServiceProtocol


def _infer_validation_code(errors: list[dict[str, Any]]) -> ErrorCode:
    for err in errors:
        msg = str(err.get("msg", ""))
        if "INVALID_PMF:" in msg:
            return "INVALID_PMF"
        if "INVALID_ITINERARY:" in msg:
            return "INVALID_ITINERARY"
        if "MODEL_TOO_LARGE:" in msg:
            return "MODEL_TOO_LARGE"
    return "VALIDATION_ERROR"


def _sanitize_validation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for err in errors:
        sanitized.append(
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return sanitized


def register_exception_handlers(app: FastAPI) -> None:
    """Install unified TripGuard error envelope handlers on the FastAPI app."""

    @app.exception_handler(TripGuardError)
    async def _handle_domain_error(_request: Request, exc: TripGuardError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_envelope())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        raw_errors = list(exc.errors())
        code = _infer_validation_code(raw_errors)
        sanitized = _sanitize_validation_errors(raw_errors)
        message = sanitized[0]["msg"] if sanitized else "Request validation failed."
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": code,
                    "message": message,
                    "details": {"errors": sanitized},
                }
            },
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INVARIANT_VIOLATION",
                    "message": "Internal engine error occurred.",
                    "details": {},
                }
            },
        )


def register_unavailable_agent_routes(app: FastAPI) -> None:
    """Register 503 AGENT_UNAVAILABLE fallback routes when tripguard.agent.router is absent."""

    @app.post("/api/agent/chat")
    async def _agent_chat_unavailable() -> JSONResponse:
        err = AgentUnavailableError("Agent module is not available in this build.")
        return JSONResponse(status_code=err.status_code, content=err.to_envelope())

    @app.post("/api/agent/replan")
    async def _agent_replan_unavailable() -> JSONResponse:
        err = AgentUnavailableError("Agent module is not available in this build.")
        return JSONResponse(status_code=err.status_code, content=err.to_envelope())


def create_backend_router(service: TripGuardServiceProtocol) -> APIRouter:
    """Create the APIRouter exposing all 8 backend /api/* endpoints."""
    router = APIRouter(prefix="/api", tags=["tripguard"])

    @router.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        agent_avail = bool(getattr(request.app.state, "agent_available", False))
        return HealthResponse(agent_available=agent_avail)

    @router.get("/scenarios", response_model=ScenarioList)
    async def list_scenarios() -> ScenarioList:
        return await service.list_scenarios()

    @router.get("/scenarios/{scenario_id}", response_model=ScenarioResponse)
    async def get_scenario(scenario_id: str) -> ScenarioResponse:
        return await service.get_scenario(scenario_id)  # type: ignore[arg-type]

    @router.post("/itinerary/evaluate", response_model=EvaluationResponse)
    async def evaluate_itinerary(payload: EvaluateRequest) -> EvaluationResponse:
        return await service.evaluate(payload)

    @router.post("/itinerary/compare", response_model=CompareResponse)
    async def compare_strategies(payload: CompareRequest) -> CompareResponse:
        return await service.compare(payload)

    @router.post("/itinerary/fee-cliff", response_model=FeeCliffResponse)
    async def fee_cliff(payload: FeeCliffRequest) -> FeeCliffResponse:
        return await service.fee_cliff(payload)

    @router.post("/disruptions", response_model=DisruptionResponse)
    async def report_disruption(payload: DisruptionRequest) -> DisruptionResponse:
        return await service.report_disruption(payload)

    @router.get("/benchmarks/summary", response_model=BenchmarkResponse)
    async def benchmark_summary() -> BenchmarkResponse:
        return await service.benchmark_summary()

    return router
