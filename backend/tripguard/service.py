"""Concrete TripGuardService implementing TripGuardServiceProtocol."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TypeVar

from tripguard.contracts import (
    REGIMES,
    BenchmarkResponse,
    CompareRequest,
    CompareResponse,
    DisruptionRequest,
    DisruptionResponse,
    EvaluateRequest,
    EvaluationResponse,
    FeeCliffRequest,
    FeeCliffResponse,
    Posterior,
    ReplanRequest,
    ReplanResponse,
    ScenarioId,
    ScenarioList,
    ScenarioResponse,
    Strategy,
    StrategyResult,
    Trip,
    Version,
)
from tripguard.engine import (
    ActionUnavailableEngineError,
    EngineError,
    ImpossibleObservationEngineError,
    InvalidPMFEngineError,
    InvariantViolationEngineError,
    ModelTooLargeEngineError,
    compile_observations,
    compute_pareto_frontier,
    evaluate_static_strategy,
    is_static_action_feasible,
    solve_optimal_stopping,
    to_minute,
    to_regime_vector,
)
from tripguard.protocol import (
    ActionUnavailableError,
    ImpossibleObservationError,
    InvalidPMFError,
    InvariantViolationError,
    ModelTooLargeError,
    PlanNotFoundError,
    ScenarioNotFoundError,
)
from tripguard.storage import (
    InMemoryPlanRepository,
    PlanRepository,
    StoredPlan,
    apply_events_to_trip,
    compute_snapshot_id,
)

T = TypeVar("T")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.scenarios import (  # noqa: E402
    SCENARIO_IDS,
    get_scenario_definition,
    list_scenario_summaries,
)

_COMPARE_STATIC_STRATEGIES: tuple[Strategy, ...] = (
    "HOLD_FOREVER",
    "REBOOK_BACKUP",
    "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS",
)

DEFAULT_BENCHMARK_SUMMARY_PATH = _REPO_ROOT / "benchmarks" / "results" / "summary.json"


def _translate_engine_error(exc: EngineError) -> Exception:
    if isinstance(exc, InvalidPMFEngineError):
        return InvalidPMFError(str(exc))
    if isinstance(exc, ImpossibleObservationEngineError):
        return ImpossibleObservationError(str(exc))
    if isinstance(exc, ActionUnavailableEngineError):
        return ActionUnavailableError(str(exc))
    if isinstance(exc, ModelTooLargeEngineError):
        return ModelTooLargeError(str(exc))
    if isinstance(exc, InvariantViolationEngineError):
        return InvariantViolationError(str(exc))
    return InvariantViolationError(str(exc))


class TripGuardService:
    """Authoritative async service wiring the pure NumPy engine to the versioned PlanRepository."""

    def __init__(
        self,
        repository: PlanRepository | None = None,
        *,
        executor: ThreadPoolExecutor | None = None,
        benchmark_summary_path: Path | None = None,
    ) -> None:
        self._repository: PlanRepository = (
            repository if repository is not None else InMemoryPlanRepository()
        )
        self._executor = executor
        self._benchmark_path = benchmark_summary_path or DEFAULT_BENCHMARK_SUMMARY_PATH
        self._benchmark_cache: BenchmarkResponse | None = None

    @property
    def repository(self) -> PlanRepository:
        return self._repository

    def set_repository(self, repository: PlanRepository) -> None:
        self._repository = repository

    def set_executor(self, executor: ThreadPoolExecutor | None) -> None:
        self._executor = executor

    async def _run_sync(self, fn: Callable[..., T], *args: object, **kwargs: object) -> T:
        loop = asyncio.get_running_loop()
        bound = partial(fn, *args, **kwargs)
        try:
            return await loop.run_in_executor(self._executor, bound)
        except EngineError as exc:
            raise _translate_engine_error(exc) from exc

    def _load_scenario_trip(self, scenario_id: str) -> Trip:
        if scenario_id not in SCENARIO_IDS:
            raise ScenarioNotFoundError(
                f"Scenario '{scenario_id}' was not found.",
                details={"scenario_id": scenario_id},
            )
        return get_scenario_definition(scenario_id).trip  # type: ignore[arg-type]

    def _resolve_read_source(
        self,
        *,
        scenario_id: ScenarioId | None,
        trip: Trip | None,
        plan_id: str | None,
        kappa_override: float | None = None,
    ) -> tuple[Trip, Version, StoredPlan | None]:
        if scenario_id is not None:
            resolved_trip = self._load_scenario_trip(scenario_id)
            snap = compute_snapshot_id(None, 0, 0, resolved_trip, kappa_override)
            version = Version(
                plan_id=None,
                revision=0,
                state_seq=0,
                based_on_state_seq=None,
                stale=False,
                snapshot_id=snap,
            )
            return resolved_trip, version, None

        if trip is not None:
            snap = compute_snapshot_id(None, 0, 0, trip, kappa_override)
            version = Version(
                plan_id=None,
                revision=0,
                state_seq=0,
                based_on_state_seq=None,
                stale=False,
                snapshot_id=snap,
            )
            return trip, version, None

        assert plan_id is not None
        stored = self._repository.get(plan_id)
        if stored is None:
            raise PlanNotFoundError(
                f"Plan '{plan_id}' was not found.",
                details={"plan_id": plan_id},
            )
        return stored.trip, stored.to_version(kappa_override=kappa_override), stored

    def _validate_trip_engine(self, trip: Trip) -> None:
        try:
            compiled = compile_observations(trip)
            solve_optimal_stopping(trip, compiled, kappa=trip.kappa)
        except EngineError as exc:
            raise _translate_engine_error(exc) from exc

    def _evaluate_trip_sync(
        self,
        trip: Trip,
        version: Version,
        *,
        kappa_override: float | None,
        strategy: Strategy,
    ) -> EvaluationResponse:
        eff_kappa = trip.kappa if kappa_override is None else float(kappa_override)
        compiled = compile_observations(trip, kappa_override=eff_kappa)
        if strategy == "OPTIMAL":
            sol = solve_optimal_stopping(trip, compiled, kappa=eff_kappa)
            result = sol.optimal_strategy
        else:
            result = evaluate_static_strategy(trip, compiled, strategy, kappa=eff_kappa)

        posterior = Posterior(
            regimes=REGIMES,
            prior=trip.prior,
            posterior=to_regime_vector(compiled.posterior),
            kappa=eff_kappa,
        )
        return EvaluationResponse(
            version=version,
            timezone=trip.timezone,
            now=trip.now,
            posterior=posterior,
            result=result,
        )

    def _fee_cliff_sync(
        self,
        trip: Trip,
        version: Version,
        *,
        kappa_override: float | None,
    ) -> FeeCliffResponse:
        eff_kappa = trip.kappa if kappa_override is None else float(kappa_override)
        compiled = compile_observations(trip, kappa_override=eff_kappa)
        sol = solve_optimal_stopping(trip, compiled, kappa=eff_kappa)
        return FeeCliffResponse(
            version=version,
            timezone=trip.timezone,
            now=trip.now,
            policy=sol.policy,
            curve=sol.curve,
        )

    def _compare_and_cliff_sync(
        self,
        trip: Trip,
        version: Version,
        *,
        kappa_override: float | None,
    ) -> tuple[CompareResponse, FeeCliffResponse]:
        eff_kappa = trip.kappa if kappa_override is None else float(kappa_override)
        compiled = compile_observations(trip, kappa_override=eff_kappa)
        sol = solve_optimal_stopping(trip, compiled, kappa=eff_kappa)
        frontier = compute_pareto_frontier(trip, compiled, sol, kappa=eff_kappa)

        now_min = to_minute(trip.now, trip.origin_at)
        strategies: list[StrategyResult] = []
        for strat in _COMPARE_STATIC_STRATEGIES:
            if is_static_action_feasible(trip, compiled, strat, now_min):
                strategies.append(
                    evaluate_static_strategy(trip, compiled, strat, kappa=eff_kappa)
                )
        strategies.append(sol.optimal_strategy)

        posterior = Posterior(
            regimes=REGIMES,
            prior=trip.prior,
            posterior=to_regime_vector(compiled.posterior),
            kappa=eff_kappa,
        )
        comparison = CompareResponse(
            version=version,
            timezone=trip.timezone,
            now=trip.now,
            posterior=posterior,
            strategies=tuple(strategies),
            policy=sol.policy,
            frontier=frontier,
        )
        fee_cliff = FeeCliffResponse(
            version=version,
            timezone=trip.timezone,
            now=trip.now,
            policy=sol.policy,
            curve=sol.curve,
        )
        return comparison, fee_cliff

    async def list_scenarios(self) -> ScenarioList:
        return ScenarioList(scenarios=list_scenario_summaries())

    async def get_scenario(self, scenario_id: ScenarioId) -> ScenarioResponse:
        if scenario_id not in SCENARIO_IDS:
            raise ScenarioNotFoundError(
                f"Scenario '{scenario_id}' was not found.",
                details={"scenario_id": scenario_id},
            )
        return get_scenario_definition(scenario_id)

    async def evaluate(self, request: EvaluateRequest) -> EvaluationResponse:
        def _work() -> EvaluationResponse:
            trip, version, _ = self._resolve_read_source(
                scenario_id=request.scenario_id,
                trip=request.trip,
                plan_id=request.plan_id,
                kappa_override=request.kappa,
            )
            return self._evaluate_trip_sync(
                trip,
                version,
                kappa_override=request.kappa,
                strategy=request.strategy,
            )

        return await self._run_sync(_work)

    async def compare(self, request: CompareRequest) -> CompareResponse:
        def _work() -> CompareResponse:
            trip, version, _ = self._resolve_read_source(
                scenario_id=request.scenario_id,
                trip=request.trip,
                plan_id=request.plan_id,
                kappa_override=request.kappa,
            )
            comparison, _ = self._compare_and_cliff_sync(
                trip,
                version,
                kappa_override=request.kappa,
            )
            return comparison

        return await self._run_sync(_work)

    async def fee_cliff(self, request: FeeCliffRequest) -> FeeCliffResponse:
        def _work() -> FeeCliffResponse:
            trip, version, _ = self._resolve_read_source(
                scenario_id=request.scenario_id,
                trip=request.trip,
                plan_id=request.plan_id,
                kappa_override=request.kappa,
            )
            return self._fee_cliff_sync(
                trip,
                version,
                kappa_override=request.kappa,
            )

        return await self._run_sync(_work)

    async def report_disruption(self, request: DisruptionRequest) -> DisruptionResponse:
        def _work() -> DisruptionResponse:
            if not request.persist:
                base_trip, base_ver, _ = self._resolve_read_source(
                    scenario_id=request.scenario_id,
                    trip=request.trip,
                    plan_id=request.plan_id,
                )
                preview_trip = apply_events_to_trip(base_trip, request.events)
                preview_snap = compute_snapshot_id(
                    base_ver.plan_id,
                    base_ver.revision,
                    base_ver.state_seq,
                    preview_trip,
                )
                preview_ver = Version(
                    plan_id=base_ver.plan_id,
                    revision=base_ver.revision,
                    state_seq=base_ver.state_seq,
                    based_on_state_seq=base_ver.based_on_state_seq,
                    stale=base_ver.stale,
                    snapshot_id=preview_snap,
                )
                evaluation = self._evaluate_trip_sync(
                    preview_trip,
                    preview_ver,
                    kappa_override=None,
                    strategy="HOLD_FOREVER",
                )
                return DisruptionResponse(
                    version=preview_ver,
                    persisted=False,
                    accepted_event_ids=tuple(ev.id for ev in request.events),
                    replayed_event_ids=(),
                    trip=preview_trip,
                    evaluation=evaluation,
                )

            assert request.plan_id is not None
            assert request.expected_revision is not None
            assert request.expected_state_seq is not None

            if request.expected_revision == 0 and request.expected_state_seq == 0:
                base_trip = (
                    self._load_scenario_trip(request.scenario_id)
                    if request.scenario_id is not None
                    else request.trip
                )
                assert base_trip is not None
                write_res = self._repository.create_plan(
                    plan_id=request.plan_id,
                    base_trip=base_trip,
                    events=request.events,
                    is_replan=False,
                    validator=self._validate_trip_engine,
                )
            else:
                write_res = self._repository.update_plan(
                    plan_id=request.plan_id,
                    expected_revision=request.expected_revision,
                    expected_state_seq=request.expected_state_seq,
                    events=request.events,
                    is_replan=False,
                    validator=self._validate_trip_engine,
                )

            version = write_res.plan.to_version()
            evaluation = self._evaluate_trip_sync(
                write_res.plan.trip,
                version,
                kappa_override=None,
                strategy="HOLD_FOREVER",
            )
            return DisruptionResponse(
                version=version,
                persisted=True,
                accepted_event_ids=write_res.accepted_event_ids,
                replayed_event_ids=write_res.replayed_event_ids,
                trip=write_res.plan.trip,
                evaluation=evaluation,
            )

        return await self._run_sync(_work)

    async def replan(self, request: ReplanRequest) -> ReplanResponse:
        def _work() -> ReplanResponse:
            if not request.persist:
                base_trip, base_ver, _ = self._resolve_read_source(
                    scenario_id=request.scenario_id,
                    trip=request.trip,
                    plan_id=request.plan_id,
                )
                preview_trip = apply_events_to_trip(base_trip, request.events)
                preview_snap = compute_snapshot_id(
                    base_ver.plan_id,
                    base_ver.revision,
                    base_ver.state_seq,
                    preview_trip,
                )
                preview_ver = Version(
                    plan_id=base_ver.plan_id,
                    revision=base_ver.revision,
                    state_seq=base_ver.state_seq,
                    based_on_state_seq=base_ver.based_on_state_seq,
                    stale=base_ver.stale,
                    snapshot_id=preview_snap,
                )
                comparison, cliff = self._compare_and_cliff_sync(
                    preview_trip,
                    preview_ver,
                    kappa_override=None,
                )
                return ReplanResponse(
                    version=preview_ver,
                    persisted=False,
                    accepted_event_ids=tuple(ev.id for ev in request.events),
                    replayed_event_ids=(),
                    trip=preview_trip,
                    comparison=comparison,
                    fee_cliff=cliff,
                )

            assert request.plan_id is not None
            assert request.expected_revision is not None
            assert request.expected_state_seq is not None

            if request.expected_revision == 0 and request.expected_state_seq == 0:
                base_trip = (
                    self._load_scenario_trip(request.scenario_id)
                    if request.scenario_id is not None
                    else request.trip
                )
                assert base_trip is not None
                write_res = self._repository.create_plan(
                    plan_id=request.plan_id,
                    base_trip=base_trip,
                    events=request.events,
                    is_replan=True,
                    validator=self._validate_trip_engine,
                )
            else:
                write_res = self._repository.update_plan(
                    plan_id=request.plan_id,
                    expected_revision=request.expected_revision,
                    expected_state_seq=request.expected_state_seq,
                    events=request.events,
                    is_replan=True,
                    validator=self._validate_trip_engine,
                )

            version = write_res.plan.to_version()
            comparison, cliff = self._compare_and_cliff_sync(
                write_res.plan.trip,
                version,
                kappa_override=None,
            )
            return ReplanResponse(
                version=version,
                persisted=True,
                accepted_event_ids=write_res.accepted_event_ids,
                replayed_event_ids=write_res.replayed_event_ids,
                trip=write_res.plan.trip,
                comparison=comparison,
                fee_cliff=cliff,
            )

        return await self._run_sync(_work)

    async def benchmark_summary(self) -> BenchmarkResponse:
        if self._benchmark_cache is not None:
            return self._benchmark_cache

        def _work() -> BenchmarkResponse:
            if self._benchmark_path.is_file():
                text = self._benchmark_path.read_text(encoding="utf-8")
                return BenchmarkResponse.model_validate_json(text)
            from benchmarks.run_benchmarks import run_all_benchmarks

            return run_all_benchmarks(seed=20261231, mc_samples=20000, save=False)

        result = await self._run_sync(_work)
        self._benchmark_cache = result
        return result
