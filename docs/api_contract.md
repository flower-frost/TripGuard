# TripGuard（「行程防崩盾」）— Locked API, DTO, Service Protocol & MCP `2025-11-25` Contract

> **Contract Version**: `1.0.0` (Phase 1 Locked)  
> **Binding For**: `tg-backend`, `tg-agent`, `tg-frontend` (zero breaking changes allowed in Phase 2)

---

## 1. Frozen Pydantic v2 DTO Conventions

All request, domain, and response DTOs in `backend/tripguard/contracts.py` inherit from `FrozenDTO`:

```python
from datetime import timezone
from decimal import Decimal
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field


class FrozenDTO(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


def _normalize_minute_utc(value: AwareDatetime) -> AwareDatetime:
    if value.second != 0 or value.microsecond != 0:
        raise ValueError("Timestamp must be minute-aligned (second=0, microsecond=0)")
    return value.astimezone(timezone.utc)


def _validate_iana_tz(value: str) -> str:
    ZoneInfo(value)  # raises ZoneInfoNotFoundError if invalid
    return value


Time = Annotated[AwareDatetime, AfterValidator(_normalize_minute_utc)]
Timezone = Annotated[str, Field(min_length=1, max_length=64), AfterValidator(_validate_iana_tz)]
Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$", max_length=64)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveProbability = Annotated[float, Field(gt=0.0, le=1.0)]
Minute = Annotated[int, Field(ge=0, le=43200, strict=True)]
Counter = Annotated[int, Field(ge=0, le=9007199254740991, strict=True)]
Money = Annotated[Decimal, Field(ge=Decimal("0"), le=Decimal("10000000"), decimal_places=2)]
SignedMoney = Annotated[Decimal, Field(ge=Decimal("-10000000"), le=Decimal("10000000"), decimal_places=2)]
ExpectedMoney = float  # finite float64 (allow_inf_nan=False enforced by FrozenDTO)
RegimeVector = tuple[Probability, Probability, Probability, Probability, Probability]
```

- Always use `tuple[...]` (never `list[...]`) inside `FrozenDTO` so nested sequences are deeply immutable.
- Reject booleans coerced as numeric values (use strict numeric checks / validators).
- Wire timestamps MUST include an explicit offset or `Z` (e.g. `2026-12-31T07:29:00+08:00` normalizes to `2026-12-30T23:29:00Z`).

### 1.1 Locked Enums & Scenario IDs

```python
ScenarioId = Literal[
    "case_a_fee_cliff_window",
    "case_b_correlated_hub_flip",
    "case_c_feeder_rescue",
    "case_d_stranding_min_loss",
]
ContinuousMode = Literal["metro", "taxi", "walk", "security", "transfer"]
ScheduledMode = Literal["hsr", "flight"]
Regime = Literal["calm", "mild", "moderate", "severe", "extreme"]
Strategy = Literal[
    "HOLD_FOREVER",
    "REBOOK_BACKUP",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
    "OPTIMAL",
]
Action = Literal[
    "HOLD",
    "HOLD_FOREVER",
    "REBOOK_BACKUP",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
]
Recommendation = Literal[
    "HOLD",
    "HOLD_UNTIL_CLIFF",
    "REBOOK_NOW",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
]
```

---

## 2. Domain & Request DTO Graph

### 2.1 Itinerary, Signal & Observation Models

```text
MassPoint       { value: Minute, p: RegimeVector }
Law             = tuple[MassPoint, ...]                         # 1..256, strictly increasing values, each regime col sums to 1 ± 1e-12

ContinuousLeg   { id: Id, mode: ContinuousMode, duration: Law, start_after: Time | None = None }
Service         { id: Id, check_in_cutoff: Time, boarding_close: Time,
                  scheduled_departure: Time, scheduled_arrival: Time,
                  seat_available_prob: PositiveProbability,
                  fare_cny: Money, supplement_cny: Money, delay: Law }
ScheduledLeg    { id: Id, mode: ScheduledMode, services: tuple[Service, ...] }  # 1..16
Leg             = ContinuousLeg | ScheduledLeg

Signal          { id: Id, at: Time, law: Law, add_to_leg_id: Id | None = None }
SignalEvent     { id: Id, at: Time, kind: "signal", signal_id: Id, value: Minute }
DelayEvent      { id: Id, at: Time, kind: "delay", service_id: Id, delay_min: Minute }
PositionEvent   { id: Id, at: Time, kind: "position", leg_id: Id, status: "moving" | "finished",
                  started_at: Time, service_id: Id | None = None }
ClockEvent      { id: Id, at: Time, kind: "clock" }
Observation     = SignalEvent | DelayEvent | PositionEvent | ClockEvent

Terms           { hard_meeting_deadline: Time, hotel_free_cancel_deadline: Time,
                  late_cny: Money, strand_meeting_cny: Money, overnight_cny: Money,
                  hotel_penalty_cny: Money, replacement_cny: Money, abort_meeting_cny: Money }
Markup          { at: Time, extra_cny: Money }                  # step replacement from `at` onward (not cumulative)
RebookOption    { line: ScheduledLeg, markups: tuple[Markup, ...] = () }        # 0..32
FeederOption    { leg_id: Id, run: ContinuousLeg, extra_cny: Money }

Trip            { timezone: Timezone, origin_at: Time, now: Time, horizon_at: Time,
                  kappa: Probability, prior: RegimeVector,
                  legs: tuple[Leg, ...],                        # 1..32
                  ticket_leg_id: Id, lock_at: Time, terms: Terms,
                  signals: tuple[Signal, ...] = (),             # 0..32
                  observations: tuple[Observation, ...] = (),   # 0..256
                  rebook: RebookOption | None = None,
                  switch: FeederOption | None = None }
```

Cross-field invariants (`422 INVALID_ITINERARY` / `422 INVALID_PMF` / `422 MODEL_TOO_LARGE`):
1. `origin_at <= now <= horizon_at`, horizon in `[1, 43200]` minutes, `lock_at >= origin_at`.
2. Unique IDs within legs, services, signals, and observations; `ticket_leg_id` references a `ScheduledLeg`; `switch.leg_id` references a `ContinuousLeg`.
3. `check_in_cutoff <= scheduled_departure`, `boarding_close <= scheduled_departure`, `scheduled_departure < scheduled_arrival`; backup departures strictly increasing.
4. `prior` sums to `1 ± 1e-12` with positive severity variance; every `Law` column sums to `1 ± 1e-12`.
5. Observations have `event.at <= now`; completed feeders cannot be switched; future signal tree has `<= 4096` positive-probability leaves.

### 2.2 Request DTOs & Source / CAS Rules

**Read Requests** (MUST provide **exact one** of `scenario_id`, `trip`, or `plan_id`):
```text
EvaluateRequest   { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id,
                    kappa?: Probability, strategy: Strategy = "HOLD_FOREVER" }
CompareRequest    { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id, kappa?: Probability }
FeeCliffRequest   { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id, kappa?: Probability }
ChatRequest       { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id, kappa?: Probability,
                    message: str (1..4000), locale: "zh-CN" | "en-US" = "zh-CN", stream: bool = False }
```

**Mutation-Capable Requests** (`persist: bool = False` by default):
```text
DisruptionRequest { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id,
                    events: tuple[Observation, ...],            # 1..32
                    persist: bool = False,
                    expected_revision?: Counter, expected_state_seq?: Counter }
ReplanRequest     { scenario_id?: ScenarioId, trip?: Trip, plan_id?: Id,
                    events: tuple[Observation, ...] = (),       # 0..32
                    persist: bool = False,
                    expected_revision?: Counter, expected_state_seq?: Counter }
```

| Mode | Required Fields | Forbidden Fields |
|---|---|---|
| Preview (`persist=False`) | Exactly one of `scenario_id`, `trip`, `plan_id` | `expected_revision`, `expected_state_seq` |
| Create plan (`persist=True`, counters `0, 0`) | `plan_id`, `expected_revision=0`, `expected_state_seq=0`, and exactly one of `scenario_id` or `trip` | — |
| Update plan (`persist=True`, any counter `> 0`) | `plan_id`, `expected_revision`, `expected_state_seq` | `scenario_id`, `trip` |

---

## 3. Response DTOs

```text
Version           { plan_id: Id | None, revision: Counter, state_seq: Counter,
                    based_on_state_seq: Counter | None, stale: bool, snapshot_id: Id }
Posterior         { regimes: tuple[Regime, ...], prior: RegimeVector, posterior: RegimeVector, kappa: Probability }
ArrivalPoint      { at: Time, probability: Probability }
ServiceOutcome    { service_id: Id, boarded_prob: Probability, supplement_cny: ExpectedMoney }
LegOutcome        { leg_id: Id, arrival_pmf: tuple[ArrivalPoint, ...], strand_prob: Probability,
                    horizon_overflow_prob: Probability, services: tuple[ServiceOutcome, ...] }
Metrics           { expected_loss_cny: ExpectedMoney, expected_cash_loss_cny: ExpectedMoney,
                    on_time_prob: Probability, late_prob: Probability, strand_prob: Probability,
                    abort_prob: Probability, horizon_overflow_prob: Probability }
LossBreakdown     { fee_cny: ExpectedMoney, fare_delta_cny: ExpectedMoney, feeder_cny: ExpectedMoney,
                    fallback_cny: ExpectedMoney, meeting_cny: ExpectedMoney, overnight_cny: ExpectedMoney,
                    hotel_cny: ExpectedMoney, wasted_ticket_cny: ExpectedMoney, replacement_cny: ExpectedMoney }
StrategyResult    { strategy: Strategy, metrics: Metrics, breakdown: LossBreakdown,
                    arrival_pmf: tuple[ArrivalPoint, ...], legs: tuple[LegOutcome, ...] }
ActionValue       { action: Action, metrics: Metrics }
Branch            { signal_id: Id, value: Minute, probability: Probability, posterior: RegimeVector,
                    action: Action, metrics: Metrics, children: tuple["Branch", ...] = () }
Policy            { action: Action, recommendation: Recommendation, decision_cliff_at: Time | None,
                    metrics: Metrics, savings_vs_hold_cny: ExpectedMoney,
                    savings_vs_panic_cny: ExpectedMoney | None, branches: tuple[Branch, ...] }
FrontierPoint     { policy_id: Id, label: str, strategy: Strategy, metrics: Metrics, branches: tuple[Branch, ...] }
CurvePoint        { at: Time, fee_cny: Money | None, fare_delta_cny: SignedMoney | None,
                    hotel_cancel_fee_cny: Money, optimal: Metrics,
                    action_values: tuple[ActionValue, ...], branches: tuple[Branch, ...] }

HealthResponse     { status: "ok", version: "1.0.0", engine: "discrete-pmf-v1",
                     agent_available: bool, mcp_version: "2025-11-25" }
ScenarioSummary    { scenario_id: ScenarioId, title: str, subtitle: str, timezone: Timezone, now: Time }
ScenarioList       { scenarios: tuple[ScenarioSummary, ...] }
ScenarioResponse   { scenario_id: ScenarioId, title: str, description: str, trip: Trip }
EvaluationResponse { version: Version, timezone: Timezone, now: Time, posterior: Posterior, result: StrategyResult }
CompareResponse    { version: Version, timezone: Timezone, now: Time, posterior: Posterior,
                     strategies: tuple[StrategyResult, ...], policy: Policy, frontier: tuple[FrontierPoint, ...] }
FeeCliffResponse   { version: Version, timezone: Timezone, now: Time, policy: Policy, curve: tuple[CurvePoint, ...] }
DisruptionResponse { version: Version, persisted: bool, accepted_event_ids: tuple[Id, ...],
                     replayed_event_ids: tuple[Id, ...] = (), trip: Trip, evaluation: EvaluationResponse }
ReplanResponse     { version: Version, persisted: bool, accepted_event_ids: tuple[Id, ...],
                     replayed_event_ids: tuple[Id, ...] = (), trip: Trip,
                     comparison: CompareResponse, fee_cliff: FeeCliffResponse }
BenchmarkRow       { cohort: "golden" | "stress", model: str, sample_count: Counter,
                     mean_loss_cny: ExpectedMoney | None, mean_on_time_prob: Probability | None,
                     mean_strand_prob: Probability | None, brier: Probability | None,
                     ece: Probability | None, mean_saving_cny: ExpectedMoney | None }
BenchmarkResponse  { seed: Literal[20261231], monte_carlo_n: Literal[20000], golden_count: Literal[4],
                     stress_count: Literal[400], synthetic: Literal[True], rows: tuple[BenchmarkRow, ...],
                     max_mass_error: float, max_mc_on_time_error: Probability, max_mc_strand_error: Probability }
Evidence           { id: Id, snapshot_id: Id, tool: str, pointer: str,
                     value: str | float | bool, unit: "CNY" | "probability" | "UTC" | "text" }
ChatResponse       { version: Version, text: str, recommendation: Recommendation | None,
                     evidence: tuple[Evidence, ...], comparison: CompareResponse | None }
```

*(Note: `Version.snapshot_id` is deterministically derived as `"snap_" + sha256(canonical_json(plan_id, revision, state_seq, trip, kappa))[:16]`, giving every HTTP, Agent, and MCP response a reproducible cryptographic binding.)*

---

## 4. `TripGuardServiceProtocol` (`backend/tripguard/protocol.py`)

```python
from typing import Protocol, runtime_checkable
from tripguard.contracts import (
    BenchmarkResponse, CompareRequest, CompareResponse,
    DisruptionRequest, DisruptionResponse, EvaluateRequest, EvaluationResponse,
    FeeCliffRequest, FeeCliffResponse, ReplanRequest, ReplanResponse,
    ScenarioId, ScenarioList, ScenarioResponse,
)

@runtime_checkable
class TripGuardServiceProtocol(Protocol):
    async def list_scenarios(self) -> ScenarioList: ...
    async def get_scenario(self, scenario_id: ScenarioId) -> ScenarioResponse: ...
    async def evaluate(self, request: EvaluateRequest) -> EvaluationResponse: ...
    async def compare(self, request: CompareRequest) -> CompareResponse: ...
    async def fee_cliff(self, request: FeeCliffRequest) -> FeeCliffResponse: ...
    async def report_disruption(self, request: DisruptionRequest) -> DisruptionResponse: ...
    async def replan(self, request: ReplanRequest) -> ReplanResponse: ...
    async def benchmark_summary(self) -> BenchmarkResponse: ...
```

---

## 5. Locked HTTP + SSE Routes (10 Endpoints)

| Method | Route | Request DTO | Response DTO | Owner |
|---|---|---|---|---|
| `GET` | `/api/health` | — | `HealthResponse` | `tg-backend` |
| `GET` | `/api/scenarios` | — | `ScenarioList` | `tg-backend` |
| `GET` | `/api/scenarios/{scenario_id}` | path `ScenarioId` | `ScenarioResponse` | `tg-backend` |
| `POST` | `/api/itinerary/evaluate` | `EvaluateRequest` | `EvaluationResponse` | `tg-backend` |
| `POST` | `/api/itinerary/compare` | `CompareRequest` | `CompareResponse` | `tg-backend` |
| `POST` | `/api/itinerary/fee-cliff` | `FeeCliffRequest` | `FeeCliffResponse` | `tg-backend` |
| `POST` | `/api/disruptions` | `DisruptionRequest` | `DisruptionResponse` | `tg-backend` |
| `GET` | `/api/benchmarks/summary` | — | `BenchmarkResponse` | `tg-backend` |
| `POST` | `/api/agent/chat` | `ChatRequest` | `ChatResponse` (`stream=false`) or SSE (`stream=true`) | `tg-agent` |
| `POST` | `/api/agent/replan` | `ReplanRequest` | `ReplanResponse` | `tg-agent` |

### 5.1 Unified Error Envelope

```json
{
  "error": {
    "code": "PLAN_CONFLICT",
    "message": "The plan changed after the supplied snapshot.",
    "details": { "actual_revision": 2, "actual_state_seq": 5 }
  }
}
```

Status mapping: `404` (`SCENARIO_NOT_FOUND`, `PLAN_NOT_FOUND`), `409` (`PLAN_CONFLICT`, `DUPLICATE_EVENT`, `STALE_OBSERVATION`), `422` (`VALIDATION_ERROR`, `INVALID_ITINERARY`, `INVALID_PMF`, `IMPOSSIBLE_OBSERVATION`, `ACTION_UNAVAILABLE`, `MODEL_TOO_LARGE`), `500` (`INVARIANT_VIOLATION`), `503` (`AGENT_UNAVAILABLE`). Never leak stack traces or host paths in `details`.

### 5.2 SSE Streaming Contract (`POST /api/agent/chat` with `stream=true`)

- Response headers: `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`.
- Strictly ordered event grammar with monotonically increasing integer `id` starting at `1`:
  `meta` → (`tool_start` → `tool_result`)* → `delta`* → (`done` | `error`).
- `meta`: `{"plan_id":..., "revision":..., "state_seq":..., "snapshot_id":...}`
- `tool_start`: `{"call_id":"c1", "tool":"compare_strategies"}`
- `tool_result`: `{"call_id":"c1", "tool":"compare_strategies", "ok":true, "snapshot_id":"snap_..."}`
- `delta`: `{"text":"..."}`
- `done`: complete serialized `ChatResponse` (terminal; no events after).
- `error`: standard error envelope (terminal; no events after). Pre-stream input validation errors return ordinary HTTP `4xx`.

---

## 6. MCP `2025-11-25` Stdio Server Contract (`tripguard-mcp`)

### 6.1 Lifecycle & Handshake (Invariant D6)

- Transport: UTF-8 newline-delimited JSON-RPC 2.0 over `stdin`/`stdout`; logs go strictly to `stderr`.
- Required protocol methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `notifications/cancelled`.
- Strict state machine:
  1. Before `initialize` + `notifications/initialized`, only `initialize` and `ping` are allowed; `tools/list` and `tools/call` MUST fail with JSON-RPC error `-32600` (`Server not initialized`).
  2. `initialize` responds with `protocolVersion: "2025-11-25"`, `capabilities: {"tools": {"listChanged": false}}`, `serverInfo: {"name": "tripguard", "version": "1.0.0"}`, and safety instructions clarifying that persistent writes update TripGuard plans only (never commercial tickets).

### 6.2 Exactly 7 Locked Tools (`persist.default = false`)

| # | Tool Name | Service Method | Output DTO | `readOnlyHint` | `persist` Default |
|---:|---|---|---|---|---|
| 1 | `list_scenarios` | `list_scenarios()` | `ScenarioList` | `true` | N/A |
| 2 | `get_scenario` | `get_scenario()` | `ScenarioResponse` | `true` | N/A |
| 3 | `evaluate_itinerary` | `evaluate()` | `EvaluationResponse` | `true` | N/A |
| 4 | `compare_strategies` | `compare()` | `CompareResponse` | `true` | N/A |
| 5 | `fee_cliff` | `fee_cliff()` | `FeeCliffResponse` | `true` | N/A |
| 6 | `report_disruption` | `report_disruption()` | `DisruptionResponse` | `false` | **`false`** |
| 7 | `replan` | `replan()` | `ReplanResponse` | `false` | **`false`** |

All 7 tools set `destructiveHint: false`, `openWorldHint: false`, and `execution: {"taskSupport": "forbidden"}` (first 5 set `idempotentHint: true`; write-capable 6 & 7 set `idempotentHint: false`).

### 6.3 Exact JSON Schema Draft 2020-12 Input & Output Rules

- Each tool's `inputSchema` enforces `additionalProperties: false`, `oneOf` source selection (`scenario_id` | `trip` | `plan_id`), minute-aligned RFC 3339 timestamps (`^\d{4}-\d\d-\d\dT\d\d:\d\d:00(Z|[+-]\d\d:\d\d)$`), and conditional `if/then/else` CAS rules on `report_disruption` and `replan`:
  - `persist` defaults to `false`; when `false` or omitted, `expected_revision` and `expected_state_seq` are forbidden and exactly one source is required.
  - When `persist: true`, `plan_id`, `expected_revision`, and `expected_state_seq` are required; if both counters are `0`, exactly one of `scenario_id` or `trip` is required; otherwise both `scenario_id` and `trip` are forbidden.
- Each tool's `outputSchema` is generated directly via `OutputDTO.model_json_schema(mode="serialization")`.
- Successful `tools/call` returns BOTH `structuredContent: payload` AND `content: [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)}]`, `isError: false`.
- Protocol errors use standard JSON-RPC codes (`-32700`, `-32600`, `-32601`, `-32602`, `-32603`); domain/CAS errors return a tool result with `isError: true` and the JSON error envelope in `content[0].text` (omitting `structuredContent`).

---

## 7. Agent Grounding & Zero-Hallucination Rules (`D6`)

1. `/api/agent/chat` is strictly read-only and NEVER mutates persisted plans.
2. Every response invokes the 7-tool registry via `TripGuardServiceProtocol` (deterministic grounded synthesizer by default when no external LLM key is configured; optional LLM narrative wrapper must pass `grounding.py` numeric verification).
3. Every numerical value in `ChatResponse.text` (CNY amount, probability percentage, minute offset, UTC/local timestamp, or recommendation) MUST have a matching `Evidence` entry pointing via RFC 6901 JSON Pointer (`pointer`) into the tool output bound to `version.snapshot_id`.
4. If a referenced `plan_id` has `version.stale == true`, the orchestrator MUST compute a fresh comparison before answering.
5. Whenever `abort_prob > 0`, the explanation MUST explicitly distinguish intentional trip abandonment from successful arrival, and MUST NEVER claim an actual commercial ticket was purchased, changed, or refunded.
