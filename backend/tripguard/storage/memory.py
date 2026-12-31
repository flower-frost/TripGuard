"""Thread-safe in-memory PlanRepository mirroring SQLite CAS and event idempotency rules."""

from __future__ import annotations

import threading

from tripguard.contracts import Observation, Trip
from tripguard.protocol import DuplicateEventError, PlanConflictError, PlanNotFoundError
from tripguard.storage.repository import (
    StoredPlan,
    TripValidator,
    WriteResult,
    apply_events_to_trip,
    compute_event_payload_sha256,
    compute_snapshot_id,
    utc_now,
)


class InMemoryPlanRepository:
    """Single-lock in-memory plan repository enforcing identical CAS/idempotency semantics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plans: dict[str, StoredPlan] = {}
        # plan_id -> {event_id: (seq, payload_sha256, event)}
        self._events: dict[str, dict[str, tuple[int, str, Observation]]] = {}

    def get(self, plan_id: str) -> StoredPlan | None:
        with self._lock:
            return self._plans.get(plan_id)

    def create_plan(
        self,
        *,
        plan_id: str,
        base_trip: Trip,
        events: tuple[Observation, ...],
        is_replan: bool,
        validator: TripValidator | None = None,
    ) -> WriteResult:
        with self._lock:
            existing = self._plans.get(plan_id)
            if existing is not None:
                raise PlanConflictError(
                    f"Plan '{plan_id}' already exists.",
                    details={
                        "actual_revision": existing.revision,
                        "actual_state_seq": existing.state_seq,
                    },
                )

            # Seed event-hash lookup from base_trip.observations (seq=0, no state_seq bump)
            base_hashes: dict[str, str] = {
                ev.id: compute_event_payload_sha256(ev) for ev in base_trip.observations
            }
            seen_hashes: dict[str, str] = dict(base_hashes)
            accepted: list[Observation] = []
            replayed_ids: list[str] = []
            for ev in events:
                sha = compute_event_payload_sha256(ev)
                if ev.id in seen_hashes:
                    if seen_hashes[ev.id] != sha:
                        raise DuplicateEventError(
                            f"Conflicting duplicate event_id '{ev.id}' in request.",
                            details={"event_id": ev.id},
                        )
                    replayed_ids.append(ev.id)
                else:
                    seen_hashes[ev.id] = sha
                    accepted.append(ev)

            accepted_tuple = tuple(accepted)
            new_trip = apply_events_to_trip(base_trip, accepted_tuple)
            if validator is not None:
                validator(new_trip)

            new_rev = 1 if is_replan else 0
            new_seq = len(accepted_tuple)
            based_on = new_seq if is_replan else None
            snap_id = compute_snapshot_id(plan_id, new_rev, new_seq, new_trip)
            stored = StoredPlan(
                plan_id=plan_id,
                revision=new_rev,
                state_seq=new_seq,
                based_on_state_seq=based_on,
                snapshot_id=snap_id,
                trip=new_trip,
                updated_at=utc_now(),
            )
            self._plans[plan_id] = stored
            event_map: dict[str, tuple[int, str, Observation]] = {
                ev.id: (0, base_hashes[ev.id], ev) for ev in base_trip.observations
            }
            for idx, ev in enumerate(accepted_tuple):
                event_map[ev.id] = (idx + 1, seen_hashes[ev.id], ev)
            self._events[plan_id] = event_map
            return WriteResult(
                plan=stored,
                accepted_event_ids=tuple(ev.id for ev in accepted_tuple),
                replayed_event_ids=tuple(replayed_ids),
            )

    def update_plan(
        self,
        *,
        plan_id: str,
        expected_revision: int,
        expected_state_seq: int,
        events: tuple[Observation, ...],
        is_replan: bool,
        validator: TripValidator | None = None,
    ) -> WriteResult:
        with self._lock:
            existing = self._plans.get(plan_id)
            if existing is None:
                raise PlanNotFoundError(
                    f"Plan '{plan_id}' was not found.",
                    details={"plan_id": plan_id},
                )

            plan_ev_map = self._events[plan_id]
            batch_hashes: dict[str, str] = {}
            accepted: list[Observation] = []
            replayed_ids: list[str] = []

            for ev in events:
                sha = compute_event_payload_sha256(ev)
                if ev.id in plan_ev_map:
                    _, existing_sha, _ = plan_ev_map[ev.id]
                    if existing_sha != sha:
                        raise DuplicateEventError(
                            f"Event '{ev.id}' already exists with a different payload.",
                            details={"event_id": ev.id},
                        )
                    replayed_ids.append(ev.id)
                    continue
                if ev.id in batch_hashes:
                    if batch_hashes[ev.id] != sha:
                        raise DuplicateEventError(
                            f"Conflicting duplicate event_id '{ev.id}' in request.",
                            details={"event_id": ev.id},
                        )
                    replayed_ids.append(ev.id)
                    continue
                batch_hashes[ev.id] = sha
                accepted.append(ev)

            # Pure idempotent disruption retry: return current snapshot without mutating state_seq
            if not accepted and not is_replan:
                return WriteResult(
                    plan=existing,
                    accepted_event_ids=(),
                    replayed_event_ids=tuple(replayed_ids),
                )

            # Atomic CAS check on (revision, state_seq)
            if (
                existing.revision != expected_revision
                or existing.state_seq != expected_state_seq
            ):
                raise PlanConflictError(
                    "The plan changed after the supplied snapshot.",
                    details={
                        "actual_revision": existing.revision,
                        "actual_state_seq": existing.state_seq,
                    },
                )

            accepted_tuple = tuple(accepted)
            new_trip = apply_events_to_trip(existing.trip, accepted_tuple)
            if validator is not None:
                validator(new_trip)

            new_rev = existing.revision + (1 if is_replan else 0)
            new_seq = existing.state_seq + len(accepted_tuple)
            based_on = new_seq if is_replan else existing.based_on_state_seq
            snap_id = compute_snapshot_id(plan_id, new_rev, new_seq, new_trip)
            stored = StoredPlan(
                plan_id=plan_id,
                revision=new_rev,
                state_seq=new_seq,
                based_on_state_seq=based_on,
                snapshot_id=snap_id,
                trip=new_trip,
                updated_at=utc_now(),
            )
            self._plans[plan_id] = stored
            for idx, ev in enumerate(accepted_tuple):
                plan_ev_map[ev.id] = (existing.state_seq + idx + 1, batch_hashes[ev.id], ev)
            return WriteResult(
                plan=stored,
                accepted_event_ids=tuple(ev.id for ev in accepted_tuple),
                replayed_event_ids=tuple(replayed_ids),
            )

    def close(self) -> None:
        return None
