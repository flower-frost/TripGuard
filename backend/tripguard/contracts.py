"""Frozen Pydantic v2 DTOs and cross-field validators for TripGuard (Contract v1.0.0)."""

from __future__ import annotations

from datetime import UTC
from decimal import Decimal
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)

MASS_TOLERANCE = 1e-12
MIN_HORIZON_MINUTES = 1
MAX_HORIZON_MINUTES = 43200
MAX_SIGNAL_TREE_LEAVES = 4096


class FrozenDTO(BaseModel):
    """Base DTO enforcing deep immutability, strict extra rejection, and finite floats."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    return value


def _reject_numeric_timestamp(value: Any) -> Any:
    if isinstance(value, (int, float, bool)):
        raise ValueError("Wire timestamp must be an RFC 3339 string with explicit offset or Z")
    return value


def _normalize_minute_utc(value: AwareDatetime) -> AwareDatetime:
    if value.second != 0 or value.microsecond != 0:
        raise ValueError("Timestamp must be minute-aligned (second=0, microsecond=0)")
    return value.astimezone(UTC)


def _validate_iana_tz(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Invalid IANA timezone: {value}") from exc
    return value


Time = Annotated[
    AwareDatetime,
    BeforeValidator(_reject_numeric_timestamp),
    AfterValidator(_normalize_minute_utc),
]
Timezone = Annotated[str, Field(min_length=1, max_length=64), AfterValidator(_validate_iana_tz)]
Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$", max_length=64)]
Probability = Annotated[float, BeforeValidator(_reject_bool), Field(ge=0.0, le=1.0)]
PositiveProbability = Annotated[float, BeforeValidator(_reject_bool), Field(gt=0.0, le=1.0)]
Minute = Annotated[int, Field(ge=0, le=43200, strict=True)]
Counter = Annotated[int, Field(ge=0, le=9007199254740991, strict=True)]
Money = Annotated[
    Decimal,
    BeforeValidator(_reject_bool),
    Field(ge=Decimal("0"), le=Decimal("10000000"), decimal_places=2),
]
SignedMoney = Annotated[
    Decimal,
    BeforeValidator(_reject_bool),
    Field(ge=Decimal("-10000000"), le=Decimal("10000000"), decimal_places=2),
]
ExpectedMoney = Annotated[float, BeforeValidator(_reject_bool)]
RegimeVector = tuple[Probability, Probability, Probability, Probability, Probability]

# Locked enums and scenario identifiers
ScenarioId = Literal[
    "case_a_fee_cliff_window",
    "case_b_correlated_hub_flip",
    "case_c_feeder_rescue",
    "case_d_stranding_min_loss",
]
ContinuousMode = Literal["metro", "taxi", "walk", "security", "transfer"]
ScheduledMode = Literal["hsr", "flight"]
Regime = Literal["calm", "mild", "moderate", "severe", "extreme"]
REGIMES: tuple[Regime, ...] = ("calm", "mild", "moderate", "severe", "extreme")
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
ErrorCode = Literal[
    "SCENARIO_NOT_FOUND",
    "PLAN_NOT_FOUND",
    "PLAN_CONFLICT",
    "DUPLICATE_EVENT",
    "STALE_OBSERVATION",
    "VALIDATION_ERROR",
    "INVALID_ITINERARY",
    "INVALID_PMF",
    "IMPOSSIBLE_OBSERVATION",
    "ACTION_UNAVAILABLE",
    "MODEL_TOO_LARGE",
    "INVARIANT_VIOLATION",
    "AGENT_UNAVAILABLE",
]


class MassPoint(FrozenDTO):
    value: Minute
    p: RegimeVector


def _validate_law(points: tuple[MassPoint, ...]) -> tuple[MassPoint, ...]:
    prev_val = -1
    col_sums = [0.0, 0.0, 0.0, 0.0, 0.0]
    for pt in points:
        if pt.value <= prev_val:
            raise ValueError("INVALID_PMF: Law mass points must have strictly increasing values")
        prev_val = pt.value
        for k in range(5):
            col_sums[k] += pt.p[k]
    for k, total in enumerate(col_sums):
        if abs(total - 1.0) > MASS_TOLERANCE:
            raise ValueError(
                f"INVALID_PMF: Regime column {k} sums to {total:.15f}, expected 1.0 +/- 1e-12"
            )
    return points


Law = Annotated[
    tuple[MassPoint, ...],
    Field(min_length=1, max_length=256),
    AfterValidator(_validate_law),
]


class ContinuousLeg(FrozenDTO):
    id: Id
    mode: ContinuousMode
    duration: Law
    start_after: Time | None = None


class Service(FrozenDTO):
    id: Id
    check_in_cutoff: Time
    boarding_close: Time
    scheduled_departure: Time
    scheduled_arrival: Time
    seat_available_prob: PositiveProbability
    fare_cny: Money
    supplement_cny: Money
    delay: Law

    @model_validator(mode="after")
    def _validate_service_times(self) -> Service:
        if self.check_in_cutoff > self.scheduled_departure:
            raise ValueError(
                "INVALID_ITINERARY: check_in_cutoff must be <= scheduled_departure"
            )
        if self.boarding_close > self.scheduled_departure:
            raise ValueError(
                "INVALID_ITINERARY: boarding_close must be <= scheduled_departure"
            )
        if self.scheduled_departure >= self.scheduled_arrival:
            raise ValueError(
                "INVALID_ITINERARY: scheduled_departure must be < scheduled_arrival"
            )
        return self


class ScheduledLeg(FrozenDTO):
    id: Id
    mode: ScheduledMode
    services: tuple[Service, ...] = Field(..., min_length=1, max_length=16)

    @model_validator(mode="after")
    def _validate_services(self) -> ScheduledLeg:
        seen: set[str] = set()
        prev_dep = None
        for svc in self.services:
            if svc.id in seen:
                raise ValueError(
                    f"INVALID_ITINERARY: Duplicate service id '{svc.id}' in leg '{self.id}'"
                )
            seen.add(svc.id)
            if prev_dep is not None and svc.scheduled_departure <= prev_dep:
                raise ValueError(
                    "INVALID_ITINERARY: Services must have strictly increasing scheduled_departure"
                )
            prev_dep = svc.scheduled_departure
        return self


Leg = ContinuousLeg | ScheduledLeg


class Signal(FrozenDTO):
    id: Id
    at: Time
    law: Law
    add_to_leg_id: Id | None = None


class SignalEvent(FrozenDTO):
    id: Id
    at: Time
    kind: Literal["signal"] = "signal"
    signal_id: Id
    value: Minute


class DelayEvent(FrozenDTO):
    id: Id
    at: Time
    kind: Literal["delay"] = "delay"
    service_id: Id
    delay_min: Minute


class PositionEvent(FrozenDTO):
    id: Id
    at: Time
    kind: Literal["position"] = "position"
    leg_id: Id
    status: Literal["moving", "finished"]
    started_at: Time
    service_id: Id | None = None

    @model_validator(mode="after")
    def _validate_position_times(self) -> PositionEvent:
        if self.started_at > self.at:
            raise ValueError("INVALID_ITINERARY: PositionEvent started_at must be <= at")
        return self


class ClockEvent(FrozenDTO):
    id: Id
    at: Time
    kind: Literal["clock"] = "clock"


Observation = Annotated[
    SignalEvent | DelayEvent | PositionEvent | ClockEvent,
    Field(discriminator="kind"),
]


class Terms(FrozenDTO):
    hard_meeting_deadline: Time
    hotel_free_cancel_deadline: Time
    late_cny: Money
    strand_meeting_cny: Money
    overnight_cny: Money
    hotel_penalty_cny: Money
    replacement_cny: Money
    abort_meeting_cny: Money


class Markup(FrozenDTO):
    at: Time
    extra_cny: Money


class RebookOption(FrozenDTO):
    line: ScheduledLeg
    markups: tuple[Markup, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def _validate_markups(self) -> RebookOption:
        seen_at: set[Any] = set()
        for m in self.markups:
            if m.at in seen_at:
                raise ValueError("INVALID_ITINERARY: Duplicate markup timestamp in RebookOption")
            seen_at.add(m.at)
        return self


class FeederOption(FrozenDTO):
    leg_id: Id
    run: ContinuousLeg
    extra_cny: Money


class Trip(FrozenDTO):
    timezone: Timezone
    origin_at: Time
    now: Time
    horizon_at: Time
    kappa: Probability
    prior: RegimeVector
    legs: tuple[Leg, ...] = Field(..., min_length=1, max_length=32)
    ticket_leg_id: Id
    lock_at: Time
    terms: Terms
    signals: tuple[Signal, ...] = Field(default=(), max_length=32)
    observations: tuple[Observation, ...] = Field(default=(), max_length=256)
    rebook: RebookOption | None = None
    switch: FeederOption | None = None

    @model_validator(mode="after")
    def _validate_trip(self) -> Trip:
        if not (self.origin_at <= self.now <= self.horizon_at):
            raise ValueError(
                "INVALID_ITINERARY: Must satisfy origin_at <= now <= horizon_at"
            )
        horizon_min = int((self.horizon_at - self.origin_at).total_seconds() // 60)
        if not (MIN_HORIZON_MINUTES <= horizon_min <= MAX_HORIZON_MINUTES):
            raise ValueError(
                "INVALID_ITINERARY: Horizon must be between 1 and 43200 minutes"
            )
        if self.lock_at < self.origin_at:
            raise ValueError("INVALID_ITINERARY: lock_at must be >= origin_at")

        # Validate prior sums to 1 and has positive severity variance
        prior_sum = sum(self.prior)
        if abs(prior_sum - 1.0) > MASS_TOLERANCE:
            raise ValueError(
                f"INVALID_PMF: prior sums to {prior_sum:.15f}, expected 1.0 +/- 1e-12"
            )
        mean_k = sum(k * p for k, p in enumerate(self.prior))
        var_k = sum(p * ((k - mean_k) ** 2) for k, p in enumerate(self.prior))
        if var_k <= MASS_TOLERANCE:
            raise ValueError("INVALID_PMF: prior must have positive severity variance")

        # Unique leg IDs and service IDs
        legs_by_id: dict[str, Leg] = {}
        services_by_id: dict[str, tuple[str, Service]] = {}
        for leg in self.legs:
            if leg.id in legs_by_id:
                raise ValueError(f"INVALID_ITINERARY: Duplicate leg id '{leg.id}'")
            legs_by_id[leg.id] = leg
            if isinstance(leg, ScheduledLeg):
                for svc in leg.services:
                    if svc.id in services_by_id:
                        raise ValueError(
                            f"INVALID_ITINERARY: Duplicate service id '{svc.id}'"
                        )
                    services_by_id[svc.id] = (leg.id, svc)

        # ticket_leg_id references a ScheduledLeg
        ticket_leg = legs_by_id.get(self.ticket_leg_id)
        if not isinstance(ticket_leg, ScheduledLeg):
            raise ValueError(
                f"INVALID_ITINERARY: ticket_leg_id '{self.ticket_leg_id}' must reference a ScheduledLeg"
            )

        # switch.leg_id references a ContinuousLeg and replacement leg id cannot collide
        if self.switch is not None:
            target_leg = legs_by_id.get(self.switch.leg_id)
            if not isinstance(target_leg, ContinuousLeg):
                raise ValueError(
                    f"INVALID_ITINERARY: switch.leg_id '{self.switch.leg_id}' must reference a ContinuousLeg"
                )
            other_leg_ids = {leg.id for leg in self.legs if leg.id != self.switch.leg_id}
            if self.switch.run.id in other_leg_ids:
                raise ValueError(
                    f"INVALID_ITINERARY: switch.run.id '{self.switch.run.id}' collides with another leg"
                )

        # rebook.line id and service ids cannot collide with non-replaced legs/services,
        # and derived fare delta + markup must remain within SignedMoney bounds
        if self.rebook is not None:
            other_leg_ids = {leg.id for leg in self.legs if leg.id != self.ticket_leg_id}
            if self.rebook.line.id in other_leg_ids:
                raise ValueError(
                    f"INVALID_ITINERARY: rebook.line.id '{self.rebook.line.id}' collides with another leg"
                )
            other_service_ids = {
                s_id for s_id, (l_id, _) in services_by_id.items() if l_id != self.ticket_leg_id
            }
            for svc in self.rebook.line.services:
                if svc.id in other_service_ids:
                    raise ValueError(
                        f"INVALID_ITINERARY: rebook service id '{svc.id}' collides with another service"
                    )
            orig_fare = ticket_leg.services[0].fare_cny
            base_delta = self.rebook.line.services[0].fare_cny - orig_fare
            money_limit = Decimal("10000000")
            if abs(base_delta) > money_limit:
                raise ValueError("INVALID_ITINERARY: Derived rebook fare delta exceeds bounds")
            for mk in self.rebook.markups:
                if abs(base_delta + mk.extra_cny) > money_limit:
                    raise ValueError(
                        "INVALID_ITINERARY: Derived rebook fare delta plus markup exceeds bounds"
                    )

        # Unique signal IDs and valid add_to_leg_id
        signals_by_id: dict[str, Signal] = {}
        for sig in self.signals:
            if sig.id in signals_by_id:
                raise ValueError(f"INVALID_ITINERARY: Duplicate signal id '{sig.id}'")
            if sig.add_to_leg_id is not None:
                add_leg = legs_by_id.get(sig.add_to_leg_id)
                if not isinstance(add_leg, ContinuousLeg):
                    raise ValueError(
                        f"INVALID_ITINERARY: signal '{sig.id}' add_to_leg_id must reference a ContinuousLeg"
                    )
            signals_by_id[sig.id] = sig

        # Unique observation IDs, causal timestamps, and valid references
        obs_ids: set[str] = set()
        seen_signal_vals: dict[str, int] = {}
        for obs in self.observations:
            if obs.id in obs_ids:
                raise ValueError(f"INVALID_ITINERARY: Duplicate observation id '{obs.id}'")
            obs_ids.add(obs.id)
            if obs.at > self.now:
                raise ValueError(
                    f"INVALID_ITINERARY: Observation '{obs.id}' timestamp exceeds trip.now"
                )
            if isinstance(obs, SignalEvent):
                if obs.signal_id not in signals_by_id:
                    raise ValueError(
                        f"INVALID_ITINERARY: Unknown signal_id '{obs.signal_id}' in observation '{obs.id}'"
                    )
                sig = signals_by_id[obs.signal_id]
                if obs.at < sig.at:
                    raise ValueError(
                        f"INVALID_ITINERARY: SignalEvent '{obs.id}' occurs before signal.at"
                    )
                if obs.signal_id in seen_signal_vals and seen_signal_vals[obs.signal_id] != obs.value:
                    raise ValueError(
                        f"INVALID_ITINERARY: Conflicting observations for signal '{obs.signal_id}'"
                    )
                seen_signal_vals[obs.signal_id] = obs.value
            elif isinstance(obs, DelayEvent):
                if obs.service_id not in services_by_id:
                    raise ValueError(
                        f"INVALID_ITINERARY: Unknown service_id '{obs.service_id}' in observation '{obs.id}'"
                    )
            elif isinstance(obs, PositionEvent):
                if obs.leg_id not in legs_by_id:
                    raise ValueError(
                        f"INVALID_ITINERARY: Unknown leg_id '{obs.leg_id}' in observation '{obs.id}'"
                    )
                target = legs_by_id[obs.leg_id]
                if isinstance(target, ContinuousLeg):
                    if target.start_after is not None and obs.started_at < target.start_after:
                        raise ValueError(
                            f"INVALID_ITINERARY: PositionEvent '{obs.id}' started_at precedes leg.start_after"
                        )
                elif (
                    isinstance(target, ScheduledLeg)
                    and obs.service_id is None
                    and len(target.services) > 1
                ):
                    raise ValueError(
                        f"INVALID_ITINERARY: Scheduled PositionEvent '{obs.id}' requires service_id"
                    )
                if obs.service_id is not None:
                    svc_info = services_by_id.get(obs.service_id)
                    if svc_info is None or svc_info[0] != obs.leg_id:
                        raise ValueError(
                            f"INVALID_ITINERARY: service_id '{obs.service_id}' does not belong to leg '{obs.leg_id}'"
                        )

        return self


# --- Request DTOs ---


def _validate_single_read_source(
    scenario_id: ScenarioId | None,
    trip: Trip | None,
    plan_id: Id | None,
) -> None:
    count = sum(x is not None for x in (scenario_id, trip, plan_id))
    if count != 1:
        raise ValueError("Provide exactly one of 'scenario_id', 'trip', or 'plan_id'")


def _validate_mutation_source_and_cas(
    scenario_id: ScenarioId | None,
    trip: Trip | None,
    plan_id: Id | None,
    persist: bool,
    expected_revision: Counter | None,
    expected_state_seq: Counter | None,
) -> None:
    if not persist:
        if expected_revision is not None or expected_state_seq is not None:
            raise ValueError(
                "expected_revision and expected_state_seq are forbidden when persist=False"
            )
        _validate_single_read_source(scenario_id, trip, plan_id)
        return

    if plan_id is None or expected_revision is None or expected_state_seq is None:
        raise ValueError(
            "plan_id, expected_revision, and expected_state_seq are required when persist=True"
        )
    if expected_revision == 0 and expected_state_seq == 0:
        if sum(x is not None for x in (scenario_id, trip)) != 1:
            raise ValueError(
                "Creating a plan (0, 0) requires exactly one of 'scenario_id' or 'trip'"
            )
    else:
        if scenario_id is not None or trip is not None:
            raise ValueError(
                "Updating an existing plan forbids 'scenario_id' and 'trip'"
            )


class EvaluateRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    kappa: Probability | None = None
    strategy: Strategy = "HOLD_FOREVER"

    @model_validator(mode="after")
    def _check_source(self) -> EvaluateRequest:
        _validate_single_read_source(self.scenario_id, self.trip, self.plan_id)
        return self


class CompareRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    kappa: Probability | None = None

    @model_validator(mode="after")
    def _check_source(self) -> CompareRequest:
        _validate_single_read_source(self.scenario_id, self.trip, self.plan_id)
        return self


class FeeCliffRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    kappa: Probability | None = None

    @model_validator(mode="after")
    def _check_source(self) -> FeeCliffRequest:
        _validate_single_read_source(self.scenario_id, self.trip, self.plan_id)
        return self


class ChatRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    kappa: Probability | None = None
    message: str = Field(..., min_length=1, max_length=4000)
    locale: Literal["zh-CN", "en-US"] = "zh-CN"
    stream: StrictBool = False

    @model_validator(mode="after")
    def _check_source(self) -> ChatRequest:
        _validate_single_read_source(self.scenario_id, self.trip, self.plan_id)
        return self


class DisruptionRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    events: tuple[Observation, ...] = Field(..., min_length=1, max_length=32)
    persist: StrictBool = False
    expected_revision: Counter | None = None
    expected_state_seq: Counter | None = None

    @model_validator(mode="after")
    def _check_cas(self) -> DisruptionRequest:
        _validate_mutation_source_and_cas(
            self.scenario_id,
            self.trip,
            self.plan_id,
            self.persist,
            self.expected_revision,
            self.expected_state_seq,
        )
        return self


class ReplanRequest(FrozenDTO):
    scenario_id: ScenarioId | None = None
    trip: Trip | None = None
    plan_id: Id | None = None
    events: tuple[Observation, ...] = Field(default=(), max_length=32)
    persist: StrictBool = False
    expected_revision: Counter | None = None
    expected_state_seq: Counter | None = None

    @model_validator(mode="after")
    def _check_cas(self) -> ReplanRequest:
        _validate_mutation_source_and_cas(
            self.scenario_id,
            self.trip,
            self.plan_id,
            self.persist,
            self.expected_revision,
            self.expected_state_seq,
        )
        return self


# --- Response DTOs ---


class Version(FrozenDTO):
    plan_id: Id | None
    revision: Counter
    state_seq: Counter
    based_on_state_seq: Counter | None
    stale: bool
    snapshot_id: Id


class Posterior(FrozenDTO):
    regimes: tuple[Regime, ...]
    prior: RegimeVector
    posterior: RegimeVector
    kappa: Probability


class ArrivalPoint(FrozenDTO):
    at: Time
    probability: Probability


class ServiceOutcome(FrozenDTO):
    service_id: Id
    boarded_prob: Probability
    supplement_cny: ExpectedMoney


class LegOutcome(FrozenDTO):
    leg_id: Id
    arrival_pmf: tuple[ArrivalPoint, ...]
    strand_prob: Probability
    horizon_overflow_prob: Probability
    services: tuple[ServiceOutcome, ...]


class Metrics(FrozenDTO):
    expected_loss_cny: ExpectedMoney
    expected_cash_loss_cny: ExpectedMoney
    on_time_prob: Probability
    late_prob: Probability
    strand_prob: Probability
    abort_prob: Probability
    horizon_overflow_prob: Probability


class LossBreakdown(FrozenDTO):
    fee_cny: ExpectedMoney
    fare_delta_cny: ExpectedMoney
    feeder_cny: ExpectedMoney
    fallback_cny: ExpectedMoney
    meeting_cny: ExpectedMoney
    overnight_cny: ExpectedMoney
    hotel_cny: ExpectedMoney
    wasted_ticket_cny: ExpectedMoney
    replacement_cny: ExpectedMoney


class StrategyResult(FrozenDTO):
    strategy: Strategy
    metrics: Metrics
    breakdown: LossBreakdown
    arrival_pmf: tuple[ArrivalPoint, ...]
    legs: tuple[LegOutcome, ...]


class ActionValue(FrozenDTO):
    action: Action
    metrics: Metrics


class Branch(FrozenDTO):
    signal_id: Id
    value: Minute
    probability: Probability
    posterior: RegimeVector
    action: Action
    metrics: Metrics
    children: tuple[Branch, ...] = ()


class Policy(FrozenDTO):
    action: Action
    recommendation: Recommendation
    decision_cliff_at: Time | None
    metrics: Metrics
    savings_vs_hold_cny: ExpectedMoney
    savings_vs_panic_cny: ExpectedMoney | None
    branches: tuple[Branch, ...]


class FrontierPoint(FrozenDTO):
    policy_id: Id
    label: str
    strategy: Strategy
    metrics: Metrics
    branches: tuple[Branch, ...]


class CurvePoint(FrozenDTO):
    at: Time
    fee_cny: Money | None
    fare_delta_cny: SignedMoney | None
    hotel_cancel_fee_cny: Money
    optimal: Metrics
    action_values: tuple[ActionValue, ...]
    branches: tuple[Branch, ...]


class HealthResponse(FrozenDTO):
    status: Literal["ok"] = "ok"
    version: Literal["1.0.0"] = "1.0.0"
    engine: Literal["discrete-pmf-v1"] = "discrete-pmf-v1"
    agent_available: bool
    mcp_version: Literal["2025-11-25"] = "2025-11-25"


class ScenarioSummary(FrozenDTO):
    scenario_id: ScenarioId
    title: str
    subtitle: str
    timezone: Timezone
    now: Time


class ScenarioList(FrozenDTO):
    scenarios: tuple[ScenarioSummary, ...]


class ScenarioResponse(FrozenDTO):
    scenario_id: ScenarioId
    title: str
    description: str
    trip: Trip


class EvaluationResponse(FrozenDTO):
    version: Version
    timezone: Timezone
    now: Time
    posterior: Posterior
    result: StrategyResult


class CompareResponse(FrozenDTO):
    version: Version
    timezone: Timezone
    now: Time
    posterior: Posterior
    strategies: tuple[StrategyResult, ...]
    policy: Policy
    frontier: tuple[FrontierPoint, ...]


class FeeCliffResponse(FrozenDTO):
    version: Version
    timezone: Timezone
    now: Time
    policy: Policy
    curve: tuple[CurvePoint, ...]


class DisruptionResponse(FrozenDTO):
    version: Version
    persisted: bool
    accepted_event_ids: tuple[Id, ...]
    replayed_event_ids: tuple[Id, ...] = ()
    trip: Trip
    evaluation: EvaluationResponse


class ReplanResponse(FrozenDTO):
    version: Version
    persisted: bool
    accepted_event_ids: tuple[Id, ...]
    replayed_event_ids: tuple[Id, ...] = ()
    trip: Trip
    comparison: CompareResponse
    fee_cliff: FeeCliffResponse


class BenchmarkRow(FrozenDTO):
    cohort: Literal["golden", "stress"]
    model: str
    sample_count: Counter
    mean_loss_cny: ExpectedMoney | None = None
    mean_on_time_prob: Probability | None = None
    mean_strand_prob: Probability | None = None
    brier: Probability | None = None
    ece: Probability | None = None
    mean_saving_cny: ExpectedMoney | None = None


class BenchmarkResponse(FrozenDTO):
    seed: Literal[20261231]
    monte_carlo_n: Literal[20000]
    golden_count: Literal[4]
    stress_count: Literal[400]
    synthetic: Literal[True]
    rows: tuple[BenchmarkRow, ...]
    max_mass_error: ExpectedMoney
    max_mc_on_time_error: Probability
    max_mc_strand_error: Probability


class Evidence(FrozenDTO):
    id: Id
    snapshot_id: Id
    tool: str
    pointer: str
    value: str | bool | float
    unit: Literal["CNY", "probability", "UTC", "text"]


class ChatResponse(FrozenDTO):
    version: Version
    text: str
    recommendation: Recommendation | None
    evidence: tuple[Evidence, ...]
    comparison: CompareResponse | None


class ErrorBody(FrozenDTO):
    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(FrozenDTO):
    error: ErrorBody
