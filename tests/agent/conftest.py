"""Shared fixtures and faithful TripGuardServiceProtocol stub for agent tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from tripguard.agent.router import create_agent_router
from tripguard.contracts import (
    REGIMES,
    ArrivalPoint,
    BenchmarkResponse,
    BenchmarkRow,
    CompareRequest,
    CompareResponse,
    ContinuousLeg,
    CurvePoint,
    DisruptionRequest,
    DisruptionResponse,
    EvaluateRequest,
    EvaluationResponse,
    FeeCliffRequest,
    FeeCliffResponse,
    FrontierPoint,
    LegOutcome,
    LossBreakdown,
    MassPoint,
    Metrics,
    Policy,
    Posterior,
    ReplanRequest,
    ReplanResponse,
    ScenarioId,
    ScenarioList,
    ScenarioResponse,
    ScenarioSummary,
    ScheduledLeg,
    Service,
    ServiceOutcome,
    StrategyResult,
    Terms,
    Trip,
    Version,
)
from tripguard.protocol import (
    DuplicateEventError,
    PlanConflictError,
    PlanNotFoundError,
    ScenarioNotFoundError,
    TripGuardError,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _make_minimal_trip(origin_utc: datetime, kappa: float = 0.94) -> Trip:
    law_flat = (MassPoint(value=10, p=(1.0, 1.0, 1.0, 1.0, 1.0)),)
    delay_flat = (MassPoint(value=0, p=(1.0, 1.0, 1.0, 1.0, 1.0)),)
    return Trip(
        timezone="Asia/Shanghai",
        origin_at=origin_utc,
        now=origin_utc,
        horizon_at=origin_utc + timedelta(minutes=720),
        kappa=kappa,
        prior=(0.50, 0.25, 0.13, 0.08, 0.04),
        legs=(
            ContinuousLeg(
                id="feeder",
                mode="metro",
                duration=law_flat,
                start_after=origin_utc + timedelta(minutes=10),
            ),
            ScheduledLeg(
                id="main_hsr",
                mode="hsr",
                services=(
                    Service(
                        id="svc_primary",
                        check_in_cutoff=origin_utc + timedelta(minutes=195),
                        boarding_close=origin_utc + timedelta(minutes=205),
                        scheduled_departure=origin_utc + timedelta(minutes=210),
                        scheduled_arrival=origin_utc + timedelta(minutes=465),
                        seat_available_prob=1.0,
                        fare_cny=Decimal("600.00"),
                        supplement_cny=Decimal("0.00"),
                        delay=delay_flat,
                    ),
                ),
            ),
        ),
        ticket_leg_id="main_hsr",
        lock_at=origin_utc + timedelta(minutes=181),
        terms=Terms(
            hard_meeting_deadline=origin_utc + timedelta(minutes=525),
            hotel_free_cancel_deadline=origin_utc + timedelta(minutes=155),
            late_cny=Decimal("1050.00"),
            strand_meeting_cny=Decimal("1050.00"),
            overnight_cny=Decimal("600.00"),
            hotel_penalty_cny=Decimal("480.00"),
            replacement_cny=Decimal("330.00"),
            abort_meeting_cny=Decimal("1050.00"),
        ),
    )


def _zero_breakdown(**overrides: float) -> LossBreakdown:
    base: dict[str, float] = {
        "fee_cny": 0.0,
        "fare_delta_cny": 0.0,
        "feeder_cny": 0.0,
        "fallback_cny": 0.0,
        "meeting_cny": 0.0,
        "overnight_cny": 0.0,
        "hotel_cny": 0.0,
        "wasted_ticket_cny": 0.0,
        "replacement_cny": 0.0,
    }
    base.update(overrides)
    return LossBreakdown(**base)


def _make_strategy(
    strategy: Any,
    *,
    loss: float,
    cash: float,
    on_time: float,
    late: float,
    strand: float,
    abort: float,
    now_utc: datetime,
    breakdown: LossBreakdown | None = None,
) -> StrategyResult:
    return StrategyResult(
        strategy=strategy,
        metrics=Metrics(
            expected_loss_cny=loss,
            expected_cash_loss_cny=cash,
            on_time_prob=on_time,
            late_prob=late,
            strand_prob=strand,
            abort_prob=abort,
            horizon_overflow_prob=0.0,
        ),
        breakdown=breakdown or _zero_breakdown(meeting_cny=loss - cash, fee_cny=cash),
        arrival_pmf=(ArrivalPoint(at=now_utc + timedelta(minutes=300), probability=1.0 - strand),),
        legs=(
            LegOutcome(
                leg_id="main_hsr",
                arrival_pmf=(
                    ArrivalPoint(at=now_utc + timedelta(minutes=300), probability=1.0 - strand),
                ),
                strand_prob=strand,
                horizon_overflow_prob=0.0,
                services=(
                    ServiceOutcome(
                        service_id="svc_primary",
                        boarded_prob=1.0 - strand,
                        supplement_cny=0.0,
                    ),
                ),
            ),
        ),
    )


class StubTripGuardService:
    """Faithful in-memory TripGuardServiceProtocol stub covering Golden Cases A-D and CAS."""

    def __init__(self) -> None:
        self.mutated_calls: int = 0
        self.compare_calls: int = 0
        self.replan_calls: int = 0
        self.last_compare_request: CompareRequest | None = None
        self.plans: dict[str, dict[str, Any]] = {}

        # Pre-seed a stale plan (state_seq=2, based_on_state_seq=1) for GND-02 testing.
        self.plans["plan_stale"] = {
            "scenario_id": "case_b_correlated_hub_flip",
            "revision": 1,
            "state_seq": 2,
            "based_on_state_seq": 1,
            "events": {"ev_init": "hash_init"},
        }
        # Pre-seed a fresh plan for CAS conflict / duplicate event testing.
        self.plans["plan_cas"] = {
            "scenario_id": "case_a_fee_cliff_window",
            "revision": 1,
            "state_seq": 1,
            "based_on_state_seq": 1,
            "events": {"ev_1": "sig_1"},
        }

    def _build_case_payload(
        self,
        scenario_id: ScenarioId,
        *,
        version: Version,
        kappa_override: float | None = None,
    ) -> tuple[Trip, CompareResponse, FeeCliffResponse]:
        if scenario_id == "case_a_fee_cliff_window":
            now_utc = _utc(2026, 12, 30, 22, 0)  # 06:00 CST
            cliff_utc = _utc(2026, 12, 30, 23, 29)  # 07:29 CST
            kappa = 0.94 if kappa_override is None else kappa_override
            trip = _make_minimal_trip(now_utc, kappa=kappa)
            opt_m = Metrics(
                expected_loss_cny=159.174138,
                expected_cash_loss_cny=39.174138,
                on_time_prob=0.88563687,
                late_prob=0.10697908,
                strand_prob=0.00738405,
                abort_prob=0.0,
                horizon_overflow_prob=0.0,
            )
            policy = Policy(
                action="HOLD",
                recommendation="HOLD_UNTIL_CLIFF",
                decision_cliff_at=cliff_utc,
                metrics=opt_m,
                savings_vs_hold_cny=67.875862,
                savings_vs_panic_cny=60.945862,
                branches=(),
            )
            strategies = (
                _make_strategy(
                    "HOLD_FOREVER",
                    loss=227.05,
                    cash=45.0,
                    on_time=0.82,
                    late=0.16,
                    strand=0.02,
                    abort=0.0,
                    now_utc=now_utc,
                ),
                _make_strategy(
                    "REBOOK_BACKUP",
                    loss=220.12,
                    cash=140.0,
                    on_time=0.92,
                    late=0.07,
                    strand=0.01,
                    abort=0.0,
                    now_utc=now_utc,
                ),
                _make_strategy(
                    "OPTIMAL",
                    loss=159.174138,
                    cash=39.174138,
                    on_time=0.88563687,
                    late=0.10697908,
                    strand=0.00738405,
                    abort=0.0,
                    now_utc=now_utc,
                ),
            )
            post_vec = (0.50, 0.25, 0.13, 0.08, 0.04)
            fee_val = Decimal("0.00")
            hotel_val = Decimal("0.00")
            hotel_after = Decimal("480.00")
        elif scenario_id == "case_b_correlated_hub_flip":
            now_utc = _utc(2026, 12, 31, 1, 0)  # 09:00 CST
            cliff_utc = _utc(2026, 12, 31, 1, 14)  # 09:14 CST
            kappa = 0.78 if kappa_override is None else kappa_override
            trip = _make_minimal_trip(now_utc, kappa=kappa)
            opt_m = Metrics(
                expected_loss_cny=596.925030,
                expected_cash_loss_cny=350.0,
                on_time_prob=0.79422914,
                late_prob=0.20577086,
                strand_prob=0.0,
                abort_prob=0.0,
                horizon_overflow_prob=0.0,
            )
            policy = Policy(
                action="REBOOK_BACKUP",
                recommendation="REBOOK_NOW",
                decision_cliff_at=cliff_utc,
                metrics=opt_m,
                savings_vs_hold_cny=147.274970,
                savings_vs_panic_cny=0.0,
                branches=(),
            )
            strategies = (
                _make_strategy(
                    "HOLD_FOREVER",
                    loss=744.20,
                    cash=120.0,
                    on_time=0.45,
                    late=0.45,
                    strand=0.10,
                    abort=0.0,
                    now_utc=now_utc,
                ),
                _make_strategy(
                    "REBOOK_BACKUP",
                    loss=596.925030,
                    cash=350.0,
                    on_time=0.79422914,
                    late=0.20577086,
                    strand=0.0,
                    abort=0.0,
                    now_utc=now_utc,
                ),
            )
            post_vec = (0.04, 0.08, 0.132279, 0.447721, 0.300000)
            fee_val = Decimal("400.00")
            hotel_val = Decimal("0.00")
            hotel_after = Decimal("360.00")
        elif scenario_id == "case_c_feeder_rescue":
            now_utc = _utc(2026, 12, 31, 0, 0)  # 08:00 CST
            cliff_utc = _utc(2026, 12, 31, 0, 0)  # 08:00 CST
            kappa = 0.60 if kappa_override is None else kappa_override
            trip = _make_minimal_trip(now_utc, kappa=kappa)
            opt_m = Metrics(
                expected_loss_cny=173.244017,
                expected_cash_loss_cny=95.0,
                on_time_prob=0.92661915,
                late_prob=0.04847819,
                strand_prob=0.02490266,
                abort_prob=0.0,
                horizon_overflow_prob=0.0,
            )
            policy = Policy(
                action="SWITCH_FEEDER",
                recommendation="SWITCH_FEEDER",
                decision_cliff_at=cliff_utc,
                metrics=opt_m,
                savings_vs_hold_cny=991.44,
                savings_vs_panic_cny=88.88,
                branches=(),
            )
            strategies = (
                _make_strategy(
                    "HOLD_FOREVER",
                    loss=1164.684017,
                    cash=300.0,
                    on_time=0.2194,
                    late=0.40,
                    strand=0.3806,
                    abort=0.0,
                    now_utc=now_utc,
                ),
                _make_strategy(
                    "SWITCH_FEEDER",
                    loss=173.244017,
                    cash=95.0,
                    on_time=0.92661915,
                    late=0.04847819,
                    strand=0.02490266,
                    abort=0.0,
                    now_utc=now_utc,
                ),
            )
            post_vec = (0.35, 0.25, 0.18, 0.13, 0.09)
            fee_val = Decimal("0.00")
            hotel_val = Decimal("0.00")
            hotel_after = Decimal("350.00")
        else:
            now_utc = _utc(2026, 12, 31, 13, 0)  # 21:00 CST
            cliff_utc = _utc(2026, 12, 31, 13, 9)  # 21:09 CST
            kappa = 0.95 if kappa_override is None else kappa_override
            trip = _make_minimal_trip(now_utc, kappa=kappa)
            opt_m = Metrics(
                expected_loss_cny=1005.0,
                expected_cash_loss_cny=105.0,
                on_time_prob=0.0,
                late_prob=0.0,
                strand_prob=0.0,
                abort_prob=1.0,
                horizon_overflow_prob=0.0,
            )
            policy = Policy(
                action="ABORT_MIN_LOSS",
                recommendation="ABORT_MIN_LOSS",
                decision_cliff_at=cliff_utc,
                metrics=opt_m,
                savings_vs_hold_cny=1567.18,
                savings_vs_panic_cny=500.0,
                branches=(),
            )
            strategies = (
                _make_strategy(
                    "HOLD_FOREVER",
                    loss=2572.18,
                    cash=1672.18,
                    on_time=0.02,
                    late=0.08,
                    strand=0.90,
                    abort=0.0,
                    now_utc=now_utc,
                ),
                _make_strategy(
                    "ABORT_MIN_LOSS",
                    loss=1005.0,
                    cash=105.0,
                    on_time=0.0,
                    late=0.0,
                    strand=0.0,
                    abort=1.0,
                    now_utc=now_utc,
                ),
            )
            post_vec = (0.01, 0.02, 0.07, 0.45, 0.45)
            fee_val = Decimal("105.00")
            hotel_val = Decimal("0.00")
            hotel_after = Decimal("680.00")

        posterior = Posterior(
            regimes=REGIMES,
            prior=(0.50, 0.25, 0.13, 0.08, 0.04),
            posterior=post_vec,
            kappa=kappa,
        )
        compare_res = CompareResponse(
            version=version,
            timezone="Asia/Shanghai",
            now=now_utc,
            posterior=posterior,
            strategies=strategies,
            policy=policy,
            frontier=(
                FrontierPoint(
                    policy_id="pol_opt",
                    label="Optimal",
                    strategy="OPTIMAL",
                    metrics=opt_m,
                    branches=(),
                ),
            ),
        )
        fee_cliff_res = FeeCliffResponse(
            version=version,
            timezone="Asia/Shanghai",
            now=now_utc,
            policy=policy,
            curve=(
                CurvePoint(
                    at=cliff_utc,
                    fee_cny=fee_val,
                    fare_delta_cny=Decimal("140.00"),
                    hotel_cancel_fee_cny=hotel_val,
                    optimal=opt_m,
                    action_values=(),
                    branches=(),
                ),
                CurvePoint(
                    at=cliff_utc + timedelta(minutes=1),
                    fee_cny=fee_val,
                    fare_delta_cny=Decimal("340.00"),
                    hotel_cancel_fee_cny=hotel_after,
                    optimal=opt_m,
                    action_values=(),
                    branches=(),
                ),
            ),
        )
        return trip, compare_res, fee_cliff_res

    def _resolve_source(
        self,
        scenario_id: ScenarioId | None,
        trip: Trip | None,
        plan_id: str | None,
    ) -> tuple[ScenarioId, Version]:
        if plan_id is not None:
            plan = self.plans.get(plan_id)
            if plan is None:
                raise PlanNotFoundError(f"Plan '{plan_id}' not found.")
            stale = (
                plan["based_on_state_seq"] is not None
                and plan["based_on_state_seq"] != plan["state_seq"]
            )
            snap = f"snap_{plan_id}_r{plan['revision']}_s{plan['state_seq']}"
            return (
                plan["scenario_id"],
                Version(
                    plan_id=plan_id,
                    revision=plan["revision"],
                    state_seq=plan["state_seq"],
                    based_on_state_seq=plan["based_on_state_seq"],
                    stale=stale,
                    snapshot_id=snap,
                ),
            )
        sid: ScenarioId = scenario_id or "case_a_fee_cliff_window"
        snap = f"snap_{sid[:6]}_v0"
        return (
            sid,
            Version(
                plan_id=None,
                revision=0,
                state_seq=0,
                based_on_state_seq=None,
                stale=False,
                snapshot_id=snap,
            ),
        )

    async def list_scenarios(self) -> ScenarioList:
        now = _utc(2026, 12, 30, 22, 0)
        return ScenarioList(
            scenarios=(
                ScenarioSummary(
                    scenario_id="case_a_fee_cliff_window",
                    title="Case A",
                    subtitle="Fee cliff",
                    timezone="Asia/Shanghai",
                    now=now,
                ),
                ScenarioSummary(
                    scenario_id="case_b_correlated_hub_flip",
                    title="Case B",
                    subtitle="Hub flip",
                    timezone="Asia/Shanghai",
                    now=now,
                ),
                ScenarioSummary(
                    scenario_id="case_c_feeder_rescue",
                    title="Case C",
                    subtitle="Feeder rescue",
                    timezone="Asia/Shanghai",
                    now=now,
                ),
                ScenarioSummary(
                    scenario_id="case_d_stranding_min_loss",
                    title="Case D",
                    subtitle="Min loss",
                    timezone="Asia/Shanghai",
                    now=now,
                ),
            )
        )

    async def get_scenario(self, scenario_id: ScenarioId) -> ScenarioResponse:
        if scenario_id not in (
            "case_a_fee_cliff_window",
            "case_b_correlated_hub_flip",
            "case_c_feeder_rescue",
            "case_d_stranding_min_loss",
        ):
            raise ScenarioNotFoundError(f"Unknown scenario: {scenario_id}")
        _, version = self._resolve_source(scenario_id, None, None)
        trip, _, _ = self._build_case_payload(scenario_id, version=version)
        return ScenarioResponse(
            scenario_id=scenario_id,
            title=scenario_id,
            description="Golden Demo Case",
            trip=trip,
        )

    async def evaluate(self, request: EvaluateRequest) -> EvaluationResponse:
        sid, version = self._resolve_source(request.scenario_id, request.trip, request.plan_id)
        _, comp, _ = self._build_case_payload(sid, version=version, kappa_override=request.kappa)
        return EvaluationResponse(
            version=version,
            timezone=comp.timezone,
            now=comp.now,
            posterior=comp.posterior,
            result=comp.strategies[0],
        )

    async def compare(self, request: CompareRequest) -> CompareResponse:
        self.compare_calls += 1
        self.last_compare_request = request
        sid, version = self._resolve_source(request.scenario_id, request.trip, request.plan_id)
        if version.stale:
            # Simulate a stale cached recommendation (HOLD) before fresh recomputation!
            _, stale_comp, _ = self._build_case_payload(
                "case_a_fee_cliff_window",
                version=version,
                kappa_override=request.kappa,
            )
            return stale_comp
        _, comp, _ = self._build_case_payload(sid, version=version, kappa_override=request.kappa)
        return comp

    async def fee_cliff(self, request: FeeCliffRequest) -> FeeCliffResponse:
        sid, version = self._resolve_source(request.scenario_id, request.trip, request.plan_id)
        _, _, fc = self._build_case_payload(sid, version=version, kappa_override=request.kappa)
        return fc

    async def report_disruption(self, request: DisruptionRequest) -> DisruptionResponse:
        if request.persist:
            self._apply_cas(request.plan_id, request.expected_revision, request.expected_state_seq)
            self.mutated_calls += 1
        sid, version = self._resolve_source(request.scenario_id, request.trip, request.plan_id)
        trip, comp, _ = self._build_case_payload(sid, version=version)
        return DisruptionResponse(
            version=version,
            persisted=request.persist,
            accepted_event_ids=tuple(e.id for e in request.events),
            replayed_event_ids=(),
            trip=trip,
            evaluation=EvaluationResponse(
                version=version,
                timezone=comp.timezone,
                now=comp.now,
                posterior=comp.posterior,
                result=comp.strategies[0],
            ),
        )

    async def replan(self, request: ReplanRequest) -> ReplanResponse:
        self.replan_calls += 1
        if request.persist:
            assert request.plan_id is not None
            self._apply_cas(
                request.plan_id,
                request.expected_revision,
                request.expected_state_seq,
                events=request.events,
            )
            self.mutated_calls += 1

        sid, version = self._resolve_source(request.scenario_id, request.trip, request.plan_id)
        fresh_version = Version(
            plan_id=version.plan_id,
            revision=version.revision,
            state_seq=version.state_seq,
            based_on_state_seq=version.state_seq if version.plan_id else None,
            stale=False,
            snapshot_id=f"{version.snapshot_id}_fresh",
        )
        trip, comp, fc = self._build_case_payload(sid, version=fresh_version)
        return ReplanResponse(
            version=fresh_version,
            persisted=request.persist,
            accepted_event_ids=tuple(e.id for e in request.events),
            replayed_event_ids=(),
            trip=trip,
            comparison=comp,
            fee_cliff=fc,
        )

    def _apply_cas(
        self,
        plan_id: str | None,
        expected_revision: int | None,
        expected_state_seq: int | None,
        events: tuple[Any, ...] = (),
    ) -> None:
        assert plan_id is not None
        if expected_revision == 0 and expected_state_seq == 0:
            if plan_id in self.plans:
                raise PlanConflictError(
                    "Plan already exists.",
                    details={"actual_revision": 1, "actual_state_seq": 1},
                )
            self.plans[plan_id] = {
                "scenario_id": "case_a_fee_cliff_window",
                "revision": 1,
                "state_seq": len(events),
                "based_on_state_seq": len(events),
                "events": {e.id: str(e.at) for e in events},
            }
            return

        plan = self.plans.get(plan_id)
        if plan is None:
            raise PlanNotFoundError(f"Plan '{plan_id}' not found.")

        for ev in events:
            if ev.id in plan["events"] and plan["events"][ev.id] != str(ev.at):
                raise DuplicateEventError(
                    f"Conflicting duplicate event_id '{ev.id}'.",
                    details={"event_id": ev.id},
                )

        if plan["revision"] != expected_revision or plan["state_seq"] != expected_state_seq:
            raise PlanConflictError(
                "The plan changed after the supplied snapshot.",
                details={
                    "actual_revision": plan["revision"],
                    "actual_state_seq": plan["state_seq"],
                },
            )

        plan["revision"] += 1
        plan["state_seq"] += len(events)
        plan["based_on_state_seq"] = plan["state_seq"]
        for ev in events:
            plan["events"][ev.id] = str(ev.at)

    async def benchmark_summary(self) -> BenchmarkResponse:
        return BenchmarkResponse(
            seed=20261231,
            monte_carlo_n=20000,
            golden_count=4,
            stress_count=400,
            synthetic=True,
            rows=(
                BenchmarkRow(
                    cohort="golden",
                    model="fee_cliff_optimal_stopping",
                    sample_count=4,
                    mean_loss_cny=483.59,
                ),
            ),
            max_mass_error=1e-15,
            max_mc_on_time_error=0.006,
            max_mc_strand_error=0.011,
        )


@pytest.fixture()
def stub_service() -> StubTripGuardService:
    return StubTripGuardService()


@pytest.fixture()
def agent_app(stub_service: StubTripGuardService) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(TripGuardError)
    async def _handle_domain_error(_request: Any, exc: TripGuardError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_envelope())

    app.include_router(create_agent_router(stub_service), prefix="/api/agent")
    return app
