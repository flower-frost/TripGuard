"""Plan repository protocol, canonical snapshot_id hashing, and event application helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from tripguard.contracts import Observation, Trip, Version
from tripguard.protocol import InvalidItineraryError, StaleObservationError

TripValidator = Callable[[Trip], None]


@dataclass(frozen=True)
class StoredPlan:
    """Authoritative persisted plan state."""

    plan_id: str
    revision: int
    state_seq: int
    based_on_state_seq: int | None
    snapshot_id: str
    trip: Trip
    updated_at: datetime

    def to_version(self, *, kappa_override: float | None = None) -> Version:
        """Build a Version DTO bound to the effective (plan_id, revision, state_seq, trip, kappa)."""
        eff_kappa = self.trip.kappa if kappa_override is None else kappa_override
        snap = (
            self.snapshot_id
            if kappa_override is None or kappa_override == self.trip.kappa
            else compute_snapshot_id(
                self.plan_id, self.revision, self.state_seq, self.trip, eff_kappa
            )
        )
        stale = (
            self.based_on_state_seq is not None and self.based_on_state_seq != self.state_seq
        )
        return Version(
            plan_id=self.plan_id,
            revision=self.revision,
            state_seq=self.state_seq,
            based_on_state_seq=self.based_on_state_seq,
            stale=stale,
            snapshot_id=snap,
        )


@dataclass(frozen=True)
class WriteResult:
    """Atomic CAS write outcome."""

    plan: StoredPlan
    accepted_event_ids: tuple[str, ...]
    replayed_event_ids: tuple[str, ...]


def canonical_json(data: Any) -> str:
    """Deterministic UTF-8 canonical JSON serialization (no NaN/Inf, sorted keys)."""
    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def compute_snapshot_id(
    plan_id: str | None,
    revision: int,
    state_seq: int,
    trip: Trip,
    kappa: float | None = None,
) -> str:
    """Deterministic snapshot_id: 'snap_' + sha256(canonical_json(...))[:16]."""
    eff_kappa = trip.kappa if kappa is None else float(kappa)
    payload = {
        "plan_id": plan_id,
        "revision": revision,
        "state_seq": state_seq,
        "trip": trip.model_dump(mode="json"),
        "kappa": round(eff_kappa, 12),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]
    return f"snap_{digest}"


def compute_event_payload_sha256(event: Observation) -> str:
    """Deterministic SHA-256 hash of an Observation payload for idempotency checks."""
    raw = canonical_json(event.model_dump(mode="json")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def apply_events_to_trip(trip: Trip, events: tuple[Observation, ...]) -> Trip:
    """Return a new validated frozen Trip with events appended and trip.now advanced."""
    if not events:
        return trip

    for ev in events:
        if ev.at < trip.origin_at or ev.at > trip.horizon_at:
            raise InvalidItineraryError(
                f"Observation '{ev.id}' timestamp must lie within [origin_at, horizon_at]"
            )
        if ev.at < trip.now:
            raise StaleObservationError(
                f"Observation '{ev.id}' timestamp precedes current trip.now",
                details={"event_id": ev.id},
            )

    new_now = max([trip.now, *(ev.at for ev in events)])
    new_obs = trip.observations + events
    data = trip.model_dump(mode="python")
    data["now"] = new_now
    data["observations"] = new_obs
    try:
        return Trip.model_validate(data)
    except ValidationError as exc:
        raise InvalidItineraryError(str(exc)) from exc


def utc_now() -> datetime:
    """Current UTC timestamp for storage audit columns."""
    return datetime.now(UTC)


@runtime_checkable
class PlanRepository(Protocol):
    """Authoritative versioned plan store interface with atomic CAS & event idempotency."""

    def get(self, plan_id: str) -> StoredPlan | None: ...

    def create_plan(
        self,
        *,
        plan_id: str,
        base_trip: Trip,
        events: tuple[Observation, ...],
        is_replan: bool,
        validator: TripValidator | None = None,
    ) -> WriteResult: ...

    def update_plan(
        self,
        *,
        plan_id: str,
        expected_revision: int,
        expected_state_seq: int,
        events: tuple[Observation, ...],
        is_replan: bool,
        validator: TripValidator | None = None,
    ) -> WriteResult: ...

    def close(self) -> None: ...
