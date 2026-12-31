"""Storage, atomic CAS & event idempotency tests covering CON-01, CON-02, CON-03."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from data.scenarios import get_scenario_definition

from tripguard.contracts import (
    ClockEvent,
    DisruptionRequest,
    PositionEvent,
    ReplanRequest,
    SignalEvent,
)
from tripguard.protocol import (
    DuplicateEventError,
    ImpossibleObservationError,
    InvalidItineraryError,
    PlanConflictError,
    StaleObservationError,
)
from tripguard.service import TripGuardService
from tripguard.storage import InMemoryPlanRepository, SQLitePlanRepository


def _make_repos(tmp_path: Path):
    return [
        InMemoryPlanRepository(),
        SQLitePlanRepository(":memory:"),
        SQLitePlanRepository(tmp_path / "tripguard_test.sqlite3"),
    ]


@pytest.mark.asyncio
async def test_con_01_reads_and_previews_never_mutate_repository(tmp_path: Path) -> None:
    """CON-01: All reads and persist=False previews leave stored plan state unchanged."""
    for repo in _make_repos(tmp_path):
        try:
            svc = TripGuardService(repository=repo)
            sc = get_scenario_definition("case_a_fee_cliff_window")
            ev1 = SignalEvent(
                id="ev_warn_1",
                at=sc.trip.origin_at + timedelta(minutes=89),
                signal_id="warn",
                value=1,
            )

            # Create initial persisted plan via replan(0, 0)
            created = await svc.replan(
                ReplanRequest(
                    scenario_id="case_a_fee_cliff_window",
                    plan_id="plan_con1",
                    persist=True,
                    expected_revision=0,
                    expected_state_seq=0,
                )
            )
            assert created.version.revision == 1
            assert created.version.state_seq == 0
            assert created.version.stale is False
            snap_before = created.version.snapshot_id

            # Preview disruption (persist=False) must NOT mutate repo
            preview = await svc.report_disruption(
                DisruptionRequest(plan_id="plan_con1", events=(ev1,), persist=False)
            )
            assert preview.persisted is False
            assert preview.version.state_seq == 0
            stored = repo.get("plan_con1")
            assert stored is not None
            assert stored.revision == 1
            assert stored.state_seq == 0
            assert stored.snapshot_id == snap_before

            # Preview replan (persist=False) must NOT mutate repo
            prev_replan = await svc.replan(
                ReplanRequest(plan_id="plan_con1", events=(ev1,), persist=False)
            )
            assert prev_replan.persisted is False
            stored_after = repo.get("plan_con1")
            assert stored_after is not None
            assert stored_after.revision == 1
            assert stored_after.state_seq == 0
            assert stored_after.snapshot_id == snap_before
        finally:
            repo.close()


@pytest.mark.asyncio
async def test_con_02_cas_conflict_duplicate_event_and_idempotent_replay(tmp_path: Path) -> None:
    """CON-02: Stale CAS -> 409 PLAN_CONFLICT; conflicting event_id -> 409 DUPLICATE_EVENT; retry idempotent."""
    for repo in _make_repos(tmp_path):
        try:
            svc = TripGuardService(repository=repo)
            sc = get_scenario_definition("case_a_fee_cliff_window")
            t89 = sc.trip.origin_at + timedelta(minutes=89)
            ev_warn1 = SignalEvent(id="ev_1", at=t89, signal_id="warn", value=1)
            ev_warn0_same_id = SignalEvent(id="ev_1", at=t89, signal_id="warn", value=0)
            ev_clock = ClockEvent(id="ev_2", at=sc.trip.origin_at + timedelta(minutes=90))

            # Create plan at (0, 0) -> revision=1, state_seq=0
            r0 = await svc.replan(
                ReplanRequest(
                    scenario_id="case_a_fee_cliff_window",
                    plan_id="plan_con2",
                    persist=True,
                    expected_revision=0,
                    expected_state_seq=0,
                )
            )
            assert r0.version.revision == 1 and r0.version.state_seq == 0

            # Duplicate create on existing plan_id -> 409 PLAN_CONFLICT
            with pytest.raises(PlanConflictError) as exc_dup_create:
                await svc.replan(
                    ReplanRequest(
                        scenario_id="case_a_fee_cliff_window",
                        plan_id="plan_con2",
                        persist=True,
                        expected_revision=0,
                        expected_state_seq=0,
                    )
                )
            assert exc_dup_create.value.details["actual_revision"] == 1

            # Persist disruption -> revision=1, state_seq=1, stale=True
            d1 = await svc.report_disruption(
                DisruptionRequest(
                    plan_id="plan_con2",
                    events=(ev_warn1,),
                    persist=True,
                    expected_revision=1,
                    expected_state_seq=0,
                )
            )
            assert d1.version.revision == 1
            assert d1.version.state_seq == 1
            assert d1.version.stale is True
            assert d1.accepted_event_ids == ("ev_1",)

            # Identical retry of ev_1 is idempotent (state_seq unchanged, accepted_event_ids=())
            d1_retry = await svc.report_disruption(
                DisruptionRequest(
                    plan_id="plan_con2",
                    events=(ev_warn1,),
                    persist=True,
                    expected_revision=1,
                    expected_state_seq=1,
                )
            )
            assert d1_retry.version.state_seq == 1
            assert d1_retry.accepted_event_ids == ()
            assert d1_retry.replayed_event_ids == ("ev_1",)

            # Conflicting payload for existing event_id -> 409 DUPLICATE_EVENT
            with pytest.raises(DuplicateEventError):
                await svc.report_disruption(
                    DisruptionRequest(
                        plan_id="plan_con2",
                        events=(ev_warn0_same_id,),
                        persist=True,
                        expected_revision=1,
                        expected_state_seq=1,
                    )
                )

            # Stale CAS (expected_state_seq=0 when actual is 1) -> 409 PLAN_CONFLICT
            with pytest.raises(PlanConflictError) as exc_stale:
                await svc.report_disruption(
                    DisruptionRequest(
                        plan_id="plan_con2",
                        events=(ev_clock,),
                        persist=True,
                        expected_revision=1,
                        expected_state_seq=0,
                    )
                )
            assert exc_stale.value.details == {"actual_revision": 1, "actual_state_seq": 1}

            # Stale observation timestamp (< trip.now) -> 409 STALE_OBSERVATION
            with pytest.raises(StaleObservationError):
                await svc.report_disruption(
                    DisruptionRequest(
                        plan_id="plan_con2",
                        events=(
                            ClockEvent(id="ev_old", at=sc.trip.origin_at + timedelta(minutes=10)),
                        ),
                        persist=True,
                        expected_revision=1,
                        expected_state_seq=1,
                    )
                )

            # Conflicting second SignalEvent for already-observed signal_id -> 422 rollback
            with pytest.raises(InvalidItineraryError):
                await svc.report_disruption(
                    DisruptionRequest(
                        plan_id="plan_con2",
                        events=(SignalEvent(id="ev_conf", at=t89, signal_id="warn", value=99),),
                        persist=True,
                        expected_revision=1,
                        expected_state_seq=1,
                    )
                )

            # Impossible observation (feeder duration 99 not in {5,9,14}) rolls back cleanly
            with pytest.raises(ImpossibleObservationError):
                await svc.report_disruption(
                    DisruptionRequest(
                        plan_id="plan_con2",
                        events=(
                            PositionEvent(
                                id="ev_imp",
                                at=sc.trip.origin_at + timedelta(minutes=280),
                                leg_id="feeder",
                                status="finished",
                                started_at=sc.trip.origin_at + timedelta(minutes=181),
                            ),
                        ),
                        persist=True,
                        expected_revision=1,
                        expected_state_seq=1,
                    )
                )
            stored = repo.get("plan_con2")
            assert stored is not None and stored.state_seq == 1
        finally:
            repo.close()


def test_con_03_concurrent_sqlite_cas_writers_admit_exactly_one_per_version(tmp_path: Path) -> None:
    """CON-03: Concurrent SQLite CAS writers on WAL DB admit exactly one winner per (rev, seq)."""
    db_file = tmp_path / "concurrent_cas.sqlite3"
    sc = get_scenario_definition("case_a_fee_cliff_window")

    # Initialize plan at (revision=1, state_seq=0)
    init_repo = SQLitePlanRepository(db_file)
    try:
        init_repo.create_plan(
            plan_id="plan_race",
            base_trip=sc.trip,
            events=(),
            is_replan=True,
        )
    finally:
        init_repo.close()

    # 8 separate connections race to update (revision=1, state_seq=0) concurrently
    def _worker(idx: int) -> str:
        repo = SQLitePlanRepository(db_file)
        try:
            ev = ClockEvent(
                id=f"race_ev_{idx}",
                at=sc.trip.origin_at + timedelta(minutes=10 + idx),
            )
            repo.update_plan(
                plan_id="plan_race",
                expected_revision=1,
                expected_state_seq=0,
                events=(ev,),
                is_replan=False,
            )
            return "OK"
        except PlanConflictError:
            return "CONFLICT"
        finally:
            repo.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert results.count("OK") == 1
    assert results.count("CONFLICT") == 7

    verify_repo = SQLitePlanRepository(db_file)
    try:
        plan = verify_repo.get("plan_race")
        assert plan is not None
        assert plan.revision == 1
        assert plan.state_seq == 1
    finally:
        verify_repo.close()
