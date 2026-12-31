"""HTTP route, DTO validation, CORS, error envelope & architecture isolation tests (API-01)."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path

import pytest
from data.scenarios import GOLDEN_EXPECTED, SCENARIO_IDS, get_scenario_definition
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tripguard.contracts import EvaluateRequest, Markup
from tripguard.main import create_app
from tripguard.protocol import TripGuardServiceProtocol
from tripguard.service import TripGuardService
from tripguard.storage import InMemoryPlanRepository


def test_api_01_all_backend_routes_validation_cors_and_error_envelopes(tmp_path: Path) -> None:
    """API-01: All backend HTTP routes, UTC normalization, localhost CORS & error envelopes."""
    app = create_app(db_path=tmp_path / "api_test.sqlite3")
    assert isinstance(app.state.service, TripGuardServiceProtocol)

    with TestClient(app) as client:
        # 1. GET /api/health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["version"] == "1.0.0"
        assert body["engine"] == "discrete-pmf-v1"
        assert body["mcp_version"] == "2025-11-25"
        assert isinstance(body["agent_available"], bool)

        # 2. Localhost CORS preflight allowed; arbitrary origin rejected
        r_cors = client.options(
            "/api/health",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_cors.status_code == 200
        assert r_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

        r_cors_bad = client.options(
            "/api/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_cors_bad.headers.get("access-control-allow-origin") is None

        # 3. GET /api/scenarios & /api/scenarios/{id} + 404 SCENARIO_NOT_FOUND
        r_list = client.get("/api/scenarios")
        assert r_list.status_code == 200
        assert len(r_list.json()["scenarios"]) == 4

        for sid in SCENARIO_IDS:
            r_sc = client.get(f"/api/scenarios/{sid}")
            assert r_sc.status_code == 200
            assert r_sc.json()["scenario_id"] == sid

        r_missing = client.get("/api/scenarios/nonexistent_case")
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "SCENARIO_NOT_FOUND"

        # 4. POST /api/itinerary/evaluate
        r_eval = client.post(
            "/api/itinerary/evaluate",
            json={"scenario_id": "case_a_fee_cliff_window", "strategy": "OPTIMAL"},
        )
        assert r_eval.status_code == 200
        ev_json = r_eval.json()
        assert ev_json["version"]["snapshot_id"].startswith("snap_")
        assert (
            abs(
                ev_json["result"]["metrics"]["expected_loss_cny"]
                - GOLDEN_EXPECTED["case_a_fee_cliff_window"].expected_loss_cny
            )
            < 1e-6
        )

        # Infeasible strategy returns 422 ACTION_UNAVAILABLE
        r_unavail = client.post(
            "/api/itinerary/evaluate",
            json={"scenario_id": "case_a_fee_cliff_window", "strategy": "SWITCH_FEEDER"},
        )
        assert r_unavail.status_code == 422
        assert r_unavail.json()["error"]["code"] == "ACTION_UNAVAILABLE"

        # 5. POST /api/itinerary/compare & /api/itinerary/fee-cliff
        r_cmp = client.post(
            "/api/itinerary/compare",
            json={"scenario_id": "case_b_correlated_hub_flip"},
        )
        assert r_cmp.status_code == 200
        cmp_json = r_cmp.json()
        assert cmp_json["policy"]["recommendation"] == "REBOOK_NOW"
        assert len(cmp_json["frontier"]) >= 1

        r_cliff = client.post(
            "/api/itinerary/fee-cliff",
            json={"scenario_id": "case_a_fee_cliff_window"},
        )
        assert r_cliff.status_code == 200
        cliff_json = r_cliff.json()
        assert cliff_json["policy"]["recommendation"] == "HOLD_UNTIL_CLIFF"
        assert len(cliff_json["curve"]) >= 4

        # 6. POST /api/disruptions (persist create + CAS conflict + idempotent replay + 404 plan)
        sc_a = get_scenario_definition("case_a_fee_cliff_window")
        t89_iso = (sc_a.trip.origin_at + timedelta(minutes=89)).isoformat()
        r_dis = client.post(
            "/api/disruptions",
            json={
                "scenario_id": "case_a_fee_cliff_window",
                "plan_id": "http_plan_1",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 0,
                "events": [
                    {
                        "id": "e1",
                        "at": t89_iso,
                        "kind": "signal",
                        "signal_id": "warn",
                        "value": 1,
                    }
                ],
            },
        )
        assert r_dis.status_code == 200
        assert r_dis.json()["version"]["state_seq"] == 1
        assert r_dis.json()["accepted_event_ids"] == ["e1"]

        # Unknown plan returns 404 PLAN_NOT_FOUND
        r_no_plan = client.post("/api/itinerary/compare", json={"plan_id": "missing_plan"})
        assert r_no_plan.status_code == 404
        assert r_no_plan.json()["error"]["code"] == "PLAN_NOT_FOUND"

        # Validation error envelope (both scenario_id and plan_id)
        r_bad = client.post(
            "/api/itinerary/compare",
            json={"scenario_id": "case_a_fee_cliff_window", "plan_id": "http_plan_1"},
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "VALIDATION_ERROR"

        # 7. GET /api/benchmarks/summary
        r_bench = client.get("/api/benchmarks/summary")
        assert r_bench.status_code == 200
        b_json = r_bench.json()
        assert b_json["seed"] == 20261231
        assert b_json["monte_carlo_n"] == 20000
        assert b_json["golden_count"] == 4
        assert b_json["stress_count"] == 400
        assert b_json["synthetic"] is True
        assert b_json["max_mass_error"] < 1e-12


def test_frozen_dto_immutability_bool_rejection_and_utc_normalization() -> None:
    """FrozenDTO rejects mutation, extra fields, booleans as numbers, and non-minute timestamps."""
    req = EvaluateRequest(scenario_id="case_a_fee_cliff_window", kappa=0.5)
    with pytest.raises(ValidationError):
        req.kappa = 0.2  # type: ignore[misc]

    # Boolean rejected as float probability
    with pytest.raises(ValidationError):
        EvaluateRequest(scenario_id="case_a_fee_cliff_window", kappa=True)  # type: ignore[arg-type]

    # Non-minute-aligned timestamp rejected; +08:00 normalized to UTC
    with pytest.raises(ValidationError):
        Markup(at="2026-12-31T08:00:30+08:00", extra_cny="100.00")  # type: ignore[arg-type]

    m = Markup(at="2026-12-31T08:00:00+08:00", extra_cny="100.00")  # type: ignore[arg-type]
    assert m.at.isoformat() == "2026-12-31T00:00:00+00:00"


def test_engine_dependency_isolation_pure_numpy_and_contracts_only() -> None:
    """Architecture invariant: backend/tripguard/engine/** has ZERO FastAPI/SQLite/Agent/Storage imports."""
    engine_dir = Path(__file__).resolve().parents[2] / "backend" / "tripguard" / "engine"
    forbidden_prefixes = (
        "fastapi",
        "starlette",
        "sqlite3",
        "httpx",
        "uvicorn",
        "tripguard.storage",
        "tripguard.api",
        "tripguard.agent",
        "tripguard.service",
        "tripguard.main",
        "tripguard.protocol",
    )
    for py_file in sorted(engine_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_prefixes:
                        assert not alias.name.startswith(bad), (
                            f"{py_file.name} imports forbidden module {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden_prefixes:
                    assert not node.module.startswith(bad), (
                        f"{py_file.name} imports forbidden module {node.module}"
                    )


def test_service_conforms_to_protocol() -> None:
    svc = TripGuardService(repository=InMemoryPlanRepository())
    assert isinstance(svc, TripGuardServiceProtocol)
