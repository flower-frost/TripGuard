"""SQLite WAL PlanRepository with single-transaction BEGIN IMMEDIATE CAS & idempotency."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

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

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL CHECK (revision >= 0),
    state_seq INTEGER NOT NULL CHECK (state_seq >= 0),
    based_on_state_seq INTEGER,
    snapshot_id TEXT NOT NULL,
    trip_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plan_events (
    plan_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    event_json TEXT NOT NULL,
    PRIMARY KEY (plan_id, event_id),
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
);
"""


class SQLitePlanRepository:
    """Authoritative SQLite WAL store executing all writes inside BEGIN IMMEDIATE CAS."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        self._lock = threading.Lock()
        self._closed = False

        if not self._is_memory:
            parent = Path(self._db_path).parent
            parent.mkdir(parents=True, exist_ok=True)

        # Keep a persistent connection for :memory: (and shared connection pool for file DBs)
        self._conn = self._open_connection()
        self._init_schema(self._conn)

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=5.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with self._lock:
            conn.executescript(SCHEMA_SQL)

    def _row_to_stored_plan(self, row: sqlite3.Row) -> StoredPlan:
        return StoredPlan(
            plan_id=str(row["plan_id"]),
            revision=int(row["revision"]),
            state_seq=int(row["state_seq"]),
            based_on_state_seq=(
                int(row["based_on_state_seq"])
                if row["based_on_state_seq"] is not None
                else None
            ),
            snapshot_id=str(row["snapshot_id"]),
            trip=Trip.model_validate_json(row["trip_json"]),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    def get(self, plan_id: str) -> StoredPlan | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT plan_id, revision, state_seq, based_on_state_seq, "
                "snapshot_id, trip_json, updated_at FROM plans WHERE plan_id = ?",
                (plan_id,),
            )
            row = cur.fetchone()
            return self._row_to_stored_plan(row) if row is not None else None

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
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute(
                    "SELECT revision, state_seq FROM plans WHERE plan_id = ?",
                    (plan_id,),
                )
                existing_row = cur.fetchone()
                if existing_row is not None:
                    raise PlanConflictError(
                        f"Plan '{plan_id}' already exists.",
                        details={
                            "actual_revision": int(existing_row["revision"]),
                            "actual_state_seq": int(existing_row["state_seq"]),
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
                now_ts = utc_now()

                conn.execute(
                    "INSERT INTO plans (plan_id, revision, state_seq, based_on_state_seq, "
                    "snapshot_id, trip_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        plan_id,
                        new_rev,
                        new_seq,
                        based_on,
                        snap_id,
                        new_trip.model_dump_json(),
                        now_ts.isoformat(),
                    ),
                )
                for ev in base_trip.observations:
                    conn.execute(
                        "INSERT INTO plan_events (plan_id, event_id, seq, payload_sha256, "
                        "event_json) VALUES (?, ?, ?, ?, ?)",
                        (
                            plan_id,
                            ev.id,
                            0,
                            base_hashes[ev.id],
                            ev.model_dump_json(),
                        ),
                    )
                for idx, ev in enumerate(accepted_tuple):
                    conn.execute(
                        "INSERT INTO plan_events (plan_id, event_id, seq, payload_sha256, "
                        "event_json) VALUES (?, ?, ?, ?, ?)",
                        (
                            plan_id,
                            ev.id,
                            idx + 1,
                            seen_hashes[ev.id],
                            ev.model_dump_json(),
                        ),
                    )
                conn.execute("COMMIT;")
                stored = StoredPlan(
                    plan_id=plan_id,
                    revision=new_rev,
                    state_seq=new_seq,
                    based_on_state_seq=based_on,
                    snapshot_id=snap_id,
                    trip=new_trip,
                    updated_at=now_ts,
                )
                return WriteResult(
                    plan=stored,
                    accepted_event_ids=tuple(ev.id for ev in accepted_tuple),
                    replayed_event_ids=tuple(replayed_ids),
                )
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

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
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute(
                    "SELECT plan_id, revision, state_seq, based_on_state_seq, "
                    "snapshot_id, trip_json, updated_at FROM plans WHERE plan_id = ?",
                    (plan_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise PlanNotFoundError(
                        f"Plan '{plan_id}' was not found.",
                        details={"plan_id": plan_id},
                    )
                existing = self._row_to_stored_plan(row)

                # Load existing event hashes for incoming event IDs
                batch_hashes: dict[str, str] = {}
                accepted: list[Observation] = []
                replayed_ids: list[str] = []

                for ev in events:
                    sha = compute_event_payload_sha256(ev)
                    ev_cur = conn.execute(
                        "SELECT payload_sha256 FROM plan_events "
                        "WHERE plan_id = ? AND event_id = ?",
                        (plan_id, ev.id),
                    )
                    ev_row = ev_cur.fetchone()
                    if ev_row is not None:
                        if str(ev_row["payload_sha256"]) != sha:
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

                # Pure idempotent disruption retry returns current snapshot without incrementing seq
                if not accepted and not is_replan:
                    conn.execute("COMMIT;")
                    return WriteResult(
                        plan=existing,
                        accepted_event_ids=(),
                        replayed_event_ids=tuple(replayed_ids),
                    )

                # Verify CAS before validating/mutating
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

                rev_delta = 1 if is_replan else 0
                seq_delta = len(accepted_tuple)
                new_rev = existing.revision + rev_delta
                new_seq = existing.state_seq + seq_delta
                based_on = new_seq if is_replan else existing.based_on_state_seq
                snap_id = compute_snapshot_id(plan_id, new_rev, new_seq, new_trip)
                now_ts = utc_now()

                upd = conn.execute(
                    "UPDATE plans SET revision = revision + ?, state_seq = state_seq + ?, "
                    "based_on_state_seq = ?, snapshot_id = ?, trip_json = ?, updated_at = ? "
                    "WHERE plan_id = ? AND revision = ? AND state_seq = ?",
                    (
                        rev_delta,
                        seq_delta,
                        based_on,
                        snap_id,
                        new_trip.model_dump_json(),
                        now_ts.isoformat(),
                        plan_id,
                        expected_revision,
                        expected_state_seq,
                    ),
                )
                if upd.rowcount != 1:
                    raise PlanConflictError(
                        "The plan changed after the supplied snapshot.",
                        details={
                            "actual_revision": existing.revision,
                            "actual_state_seq": existing.state_seq,
                        },
                    )

                for idx, ev in enumerate(accepted_tuple):
                    conn.execute(
                        "INSERT INTO plan_events (plan_id, event_id, seq, payload_sha256, "
                        "event_json) VALUES (?, ?, ?, ?, ?)",
                        (
                            plan_id,
                            ev.id,
                            existing.state_seq + idx + 1,
                            batch_hashes[ev.id],
                            ev.model_dump_json(),
                        ),
                    )
                conn.execute("COMMIT;")
                stored = StoredPlan(
                    plan_id=plan_id,
                    revision=new_rev,
                    state_seq=new_seq,
                    based_on_state_seq=based_on,
                    snapshot_id=snap_id,
                    trip=new_trip,
                    updated_at=now_ts,
                )
                return WriteResult(
                    plan=stored,
                    accepted_event_ids=tuple(ev.id for ev in accepted_tuple),
                    replayed_event_ids=tuple(replayed_ids),
                )
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

    @property
    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
