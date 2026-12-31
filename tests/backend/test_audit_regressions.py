"""Executable regression tests for all Phase 3 GPT-6.3-Astra & QA backend audit findings."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from benchmarks.run_benchmarks import (
    _evaluate_cohort,
    evaluate_policy_tree_under_true_model,
    run_all_benchmarks,
)
from data.scenarios import get_scenario_definition
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tripguard.contracts import (
    ChatRequest,
    ClockEvent,
    DelayEvent,
    DisruptionRequest,
    Markup,
    MassPoint,
    PositionEvent,
    ReplanRequest,
    Signal,
    SignalEvent,
    Trip,
)
from tripguard.engine import (
    MASS_ATOL,
    ActionUnavailableEngineError,
    ImpossibleObservationEngineError,
    ModelTooLargeEngineError,
    active_markup_fen,
    compile_observations,
    compute_pareto_frontier,
    evaluate_static_strategy,
    solve_optimal_stopping,
    to_minute,
)
from tripguard.main import app as module_app
from tripguard.main import create_app


def test_p0_01_immediate_commitment_integrates_future_physical_signal() -> None:
    """P0-01: Unresolved future additive physical signals apply to immediate commitments & cliffs."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    data = sc_a.trip.model_dump(mode="python")
    data["signals"] = (
        Signal(
            id="warn",
            at=sc_a.trip.origin_at + timedelta(minutes=89),
            add_to_leg_id="feeder",
            law=(MassPoint(value=100, p=(1.0, 1.0, 1.0, 1.0, 1.0)),),
        ),
    )
    trip = Trip.model_validate(data)
    comp = compile_observations(trip)

    hold = evaluate_static_strategy(trip, comp, "HOLD_FOREVER", kappa=trip.kappa)
    rebook = evaluate_static_strategy(trip, comp, "REBOOK_BACKUP", kappa=trip.kappa)
    sol = solve_optimal_stopping(trip, comp, kappa=trip.kappa)

    assert abs(hold.metrics.expected_loss_cny - 2730.0) < 1e-6
    assert abs(rebook.metrics.expected_loss_cny - 2870.0) < 1e-6
    assert rebook.metrics.on_time_prob == 0.0
    assert abs(rebook.metrics.strand_prob - 1.0) < MASS_ATOL
    assert sol.policy.action == "ABORT_MIN_LOSS"
    assert abs(sol.policy.metrics.expected_loss_cny - 1170.0) < 1e-6
    assert sol.policy.decision_cliff_at is not None
    assert to_minute(sol.policy.decision_cliff_at, trip.origin_at) == 154


def test_p1_03_and_p1_04_scheduled_position_conditioning_and_fallback_supplement() -> None:
    """P1-03 & P1-04: Scheduled PositionEvent binds service, survival at e>=0, no double-count, keeps supplement."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig = sc_a.trip.origin_at

    # 1. Moving at +400 (< scheduled arrival +465): already boarded primary (100% primary, 0% strand)
    d400 = sc_a.trip.model_dump(mode="python")
    d400["now"] = orig + timedelta(minutes=400)
    d400["observations"] = (
        PositionEvent(
            id="p400",
            at=orig + timedelta(minutes=400),
            leg_id="main",
            service_id="a_hsr_primary",
            status="moving",
            started_at=orig + timedelta(minutes=210),
        ),
    )
    t400 = Trip.model_validate(d400)
    r400 = evaluate_static_strategy(t400, compile_observations(t400), "HOLD_FOREVER", kappa=t400.kappa)
    main_svcs = {s.service_id: s.boarded_prob for s in r400.legs[2].services}
    assert abs(main_svcs["a_hsr_primary"] - 1.0) < MASS_ATOL
    assert main_svcs["a_hsr_fallback"] == 0.0
    assert r400.metrics.strand_prob == 0.0

    # 2. Moving at +465 (e_delay == 0): excludes D=0, forces D=85 -> 0% on-time
    d465 = sc_a.trip.model_dump(mode="python")
    d465["now"] = orig + timedelta(minutes=465)
    d465["observations"] = (
        PositionEvent(
            id="p465",
            at=orig + timedelta(minutes=465),
            leg_id="main",
            service_id="a_hsr_primary",
            status="moving",
            started_at=orig + timedelta(minutes=210),
        ),
    )
    t465 = Trip.model_validate(d465)
    r465 = evaluate_static_strategy(t465, compile_observations(t465), "HOLD_FOREVER", kappa=t465.kappa)
    assert r465.metrics.on_time_prob == 0.0

    # 3. Sequential moving at +466 then +467: identical posterior (no double-counting!)
    d466 = sc_a.trip.model_dump(mode="python")
    d466["now"] = orig + timedelta(minutes=466)
    d466["observations"] = (
        PositionEvent(
            id="p466",
            at=orig + timedelta(minutes=466),
            leg_id="main",
            service_id="a_hsr_primary",
            status="moving",
            started_at=orig + timedelta(minutes=210),
        ),
    )
    c466 = compile_observations(Trip.model_validate(d466))
    sev_466 = float(c466.posterior[3] + c466.posterior[4])
    assert abs(sev_466 - 0.629219) < 1e-5

    d467 = sc_a.trip.model_dump(mode="python")
    d467["now"] = orig + timedelta(minutes=467)
    d467["observations"] = d466["observations"] + (
        PositionEvent(
            id="p467",
            at=orig + timedelta(minutes=467),
            leg_id="main",
            service_id="a_hsr_primary",
            status="moving",
            started_at=orig + timedelta(minutes=210),
        ),
    )
    c467 = compile_observations(Trip.model_validate(d467))
    assert np.allclose(c467.posterior, c466.posterior, atol=MASS_ATOL)

    # 4. Finished at +211 (< scheduled arrival +465): IMPOSSIBLE_OBSERVATION
    d211 = sc_a.trip.model_dump(mode="python")
    d211["now"] = orig + timedelta(minutes=211)
    d211["observations"] = (
        PositionEvent(
            id="p211",
            at=orig + timedelta(minutes=211),
            leg_id="main",
            service_id="a_hsr_primary",
            status="finished",
            started_at=orig + timedelta(minutes=210),
        ),
    )
    with pytest.raises(ImpossibleObservationEngineError):
        compile_observations(Trip.model_validate(d211))

    # 5. P1-04: Observed fallback boarding preserves ¥90 supplement (loss = 1050 + 90 = 1140)
    dfall = sc_a.trip.model_dump(mode="python")
    dfall["now"] = orig + timedelta(minutes=550)
    dfall["observations"] = (
        PositionEvent(
            id="pfb",
            at=orig + timedelta(minutes=550),
            leg_id="main",
            service_id="a_hsr_fallback",
            status="finished",
            started_at=orig + timedelta(minutes=260),
        ),
    )
    tfall = Trip.model_validate(dfall)
    rfall = evaluate_static_strategy(
        tfall, compile_observations(tfall), "HOLD_FOREVER", kappa=tfall.kappa
    )
    fb_svcs = {s.service_id: s.boarded_prob for s in rfall.legs[2].services}
    assert abs(fb_svcs["a_hsr_fallback"] - 1.0) < MASS_ATOL
    assert abs(rfall.breakdown.fallback_cny - 90.0) < 1e-9
    assert abs(rfall.metrics.expected_loss_cny - 1140.0) < 1e-6


def test_p1_05_early_and_duplicate_signal_observations() -> None:
    """P1-05: Premature SignalEvent rejected; duplicate physical signal under new event_id deduplicated."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    d_early = sc_a.trip.model_dump(mode="python")
    d_early["observations"] = (
        SignalEvent(id="early_warn", at=sc_a.trip.origin_at, signal_id="warn", value=1),
    )
    with pytest.raises(ValidationError):
        Trip.model_validate(d_early)

    # Duplicate physical realization on Case C with a different event ID must not double-count
    sc_c = get_scenario_definition("case_c_feeder_rescue")
    d_dup = sc_c.trip.model_dump(mode="python")
    d_dup["observations"] = sc_c.trip.observations + (
        SignalEvent(
            id="obs_c_metro18_copy",
            at=sc_c.trip.origin_at,
            signal_id="metro_obs18",
            value=18,
        ),
    )
    t_dup = Trip.model_validate(d_dup)
    r_orig = evaluate_static_strategy(
        sc_c.trip, compile_observations(sc_c.trip), "HOLD_FOREVER", kappa=sc_c.trip.kappa
    )
    r_dup = evaluate_static_strategy(
        t_dup, compile_observations(t_dup), "HOLD_FOREVER", kappa=t_dup.kappa
    )
    assert abs(r_dup.metrics.on_time_prob - r_orig.metrics.on_time_prob) < MASS_ATOL
    assert abs(r_dup.metrics.expected_loss_cny - r_orig.metrics.expected_loss_cny) < 1e-9


def test_p1_06_clock_advancement_anchors_taxi_and_rejects_expired_rebook() -> None:
    """P1-06: Newly ordered taxi cannot start in the past; expired rebook cutoff is rejected."""
    # Reproduction A: Case C with lock_at=+78, now=+60 via ClockEvent
    sc_c = get_scenario_definition("case_c_feeder_rescue")
    orig_c = sc_c.trip.origin_at
    dc = sc_c.trip.model_dump(mode="python")
    dc["lock_at"] = orig_c + timedelta(minutes=78)
    dc["now"] = orig_c + timedelta(minutes=60)
    dc["observations"] = sc_c.trip.observations + (
        ClockEvent(id="clk60", at=orig_c + timedelta(minutes=60)),
    )
    tc = Trip.model_validate(dc)
    r_taxi = evaluate_static_strategy(tc, compile_observations(tc), "SWITCH_FEEDER", kappa=tc.kappa)
    earliest_taxi_arrival = min(to_minute(pt.at, orig_c) for pt in r_taxi.legs[0].arrival_pmf)
    assert earliest_taxi_arrival >= 93  # 60 + 33, NEVER retroactive +34!

    # Reproduction B: Case A with now=+205, lock_at=+210, replacement cutoff=+195 (expired!)
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig_a = sc_a.trip.origin_at
    da = sc_a.trip.model_dump(mode="python")
    da["signals"] = ()
    da["now"] = orig_a + timedelta(minutes=205)
    da["lock_at"] = orig_a + timedelta(minutes=210)
    reb_svcs = list(da["rebook"]["line"]["services"])
    reb_svcs[0] = dict(reb_svcs[0])
    reb_svcs[0]["check_in_cutoff"] = orig_a + timedelta(minutes=195)
    reb_svcs[0]["boarding_close"] = orig_a + timedelta(minutes=200)
    reb_svcs[0]["scheduled_departure"] = orig_a + timedelta(minutes=212)
    reb_svcs[0]["scheduled_arrival"] = orig_a + timedelta(minutes=220)
    da["rebook"]["line"]["services"] = tuple(reb_svcs)
    ta = Trip.model_validate(da)
    with pytest.raises(ActionUnavailableEngineError):
        evaluate_static_strategy(ta, compile_observations(ta), "REBOOK_BACKUP", kappa=ta.kappa)


def test_p1_07_continuous_leg_contradictory_and_pre_start_rejected() -> None:
    """P1-07: Contradictory finished->finished, finished->moving, and pre-start_after rejected."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig = sc_a.trip.origin_at

    # Pre-start_after rejected at Trip validation
    d_pre = sc_a.trip.model_dump(mode="python")
    d_pre["now"] = orig + timedelta(minutes=5)
    d_pre["observations"] = (
        PositionEvent(
            id="pre_start",
            at=orig + timedelta(minutes=5),
            leg_id="feeder",
            status="finished",
            started_at=orig,
        ),
    )
    with pytest.raises(ValidationError):
        Trip.model_validate(d_pre)

    # finished +186 -> finished +190 rejected
    d_ff = sc_a.trip.model_dump(mode="python")
    d_ff["now"] = orig + timedelta(minutes=190)
    d_ff["observations"] = (
        PositionEvent(
            id="f1",
            at=orig + timedelta(minutes=186),
            leg_id="feeder",
            status="finished",
            started_at=orig + timedelta(minutes=181),
        ),
        PositionEvent(
            id="f2",
            at=orig + timedelta(minutes=190),
            leg_id="feeder",
            status="finished",
            started_at=orig + timedelta(minutes=181),
        ),
    )
    with pytest.raises(ImpossibleObservationEngineError):
        compile_observations(Trip.model_validate(d_ff))

    # finished +186 -> moving +188 rejected
    d_fm = sc_a.trip.model_dump(mode="python")
    d_fm["now"] = orig + timedelta(minutes=188)
    d_fm["observations"] = (
        PositionEvent(
            id="f1",
            at=orig + timedelta(minutes=186),
            leg_id="feeder",
            status="finished",
            started_at=orig + timedelta(minutes=181),
        ),
        PositionEvent(
            id="m2",
            at=orig + timedelta(minutes=188),
            leg_id="feeder",
            status="moving",
            started_at=orig + timedelta(minutes=181),
        ),
    )
    with pytest.raises(ImpossibleObservationEngineError):
        compile_observations(Trip.model_validate(d_fm))


def test_p1_08_dynamic_optimal_returns_branch_weighted_leg_diagnostics() -> None:
    """P1-08: Case A OPTIMAL final leg matches overall branch-weighted arrival & strand mass."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    comp = compile_observations(sc_a.trip)
    sol = solve_optimal_stopping(sc_a.trip, comp, kappa=sc_a.trip.kappa)
    opt = sol.optimal_strategy

    final_leg = opt.legs[-1]
    assert abs(final_leg.strand_prob - opt.metrics.strand_prob) < MASS_ATOL
    leg_mass = sum(pt.probability for pt in final_leg.arrival_pmf)
    overall_mass = sum(pt.probability for pt in opt.arrival_pmf)
    assert abs(leg_mass - overall_mass) < MASS_ATOL
    assert abs(leg_mass + final_leg.strand_prob - 1.0) < MASS_ATOL
    # Main slot retains alternate rebooked service identity
    svc_ids = {s.service_id for s in opt.legs[2].services}
    assert {"a_hsr_primary", "a_hsr_fallback", "a_hsr_rebook"}.issubset(svc_ids)


def test_p1_09_replacement_id_collision_rejected() -> None:
    """P1-09: Colliding switch.run.id or rebook.line.id rejected with INVALID_ITINERARY."""
    sc_c = get_scenario_definition("case_c_feeder_rescue")
    dc = sc_c.trip.model_dump(mode="python")
    dc["switch"]["run"]["id"] = "security"
    with pytest.raises(ValidationError, match="INVALID_ITINERARY"):
        Trip.model_validate(dc)


def test_p1_10_and_p2_21_pareto_incremental_pruning_and_deferred_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-10 & P2-21: Incremental pruning avoids 2^m blowup, /fee-cliff skips Pareto, deferred labeled honestly."""
    # 1. Incremental pruning on 16-outcome uninformative signal (2^16 = 65536 without pruning)
    sc_c = get_scenario_definition("case_c_feeder_rescue")
    orig = sc_c.trip.origin_at
    dc = sc_c.trip.model_dump(mode="python")
    dc["lock_at"] = orig + timedelta(minutes=2)
    legs = list(dc["legs"])
    legs[0] = dict(legs[0])
    legs[0]["start_after"] = orig + timedelta(minutes=2)
    dc["legs"] = tuple(legs)
    dc["switch"]["run"]["start_after"] = orig + timedelta(minutes=2)
    dc["signals"] = sc_c.trip.signals + (
        Signal(
            id="uninfo16",
            at=orig + timedelta(minutes=1),
            law=tuple(
                MassPoint(value=i, p=(1 / 16, 1 / 16, 1 / 16, 1 / 16, 1 / 16))
                for i in range(16)
            ),
        ),
    )
    tc = Trip.model_validate(dc)
    comp = compile_observations(tc)
    sol = solve_optimal_stopping(tc, comp, kappa=tc.kappa)
    frontier = compute_pareto_frontier(tc, comp, sol, kappa=tc.kappa)
    assert len(frontier) >= 2

    # 2. /api/itinerary/fee-cliff must NOT invoke compute_pareto_frontier
    import tripguard.service as svc_mod

    def _forbid_pareto(*_args, **_kwargs):
        raise AssertionError("fee_cliff must not build Pareto frontier")

    monkeypatch.setattr(svc_mod, "compute_pareto_frontier", _forbid_pareto)
    app = create_app(db_path=tmp_path / "no_pareto.sqlite3")
    with TestClient(app) as client:
        r = client.post("/api/itinerary/fee-cliff", json={"scenario_id": "case_a_fee_cliff_window"})
        assert r.status_code == 200

    # 3. P2-21: Deferred cheaper rebook is NOT labeled "Rebook Backup Immediately"
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig_a = sc_a.trip.origin_at
    da = sc_a.trip.model_dump(mode="python")
    da["signals"] = ()
    da["rebook"]["markups"] = (
        Markup(at=orig_a, extra_cny=Decimal("400.00")),
        Markup(at=orig_a + timedelta(minutes=30), extra_cny=Decimal("0.00")),
    )
    ta = Trip.model_validate(da)
    ca = compile_observations(ta)
    sa = solve_optimal_stopping(ta, ca, kappa=ta.kappa)
    fa = compute_pareto_frontier(ta, ca, sa, kappa=ta.kappa)
    cheap_pts = [pt for pt in fa if abs(pt.metrics.expected_loss_cny - 220.12) < 0.05]
    assert len(cheap_pts) == 1
    assert "Deferred" in cheap_pts[0].label
    assert "Immediately" not in cheap_pts[0].label


def test_p1_12_strict_bool_for_persist_and_stream() -> None:
    """P1-12: Non-boolean values ('yes', 'true', 1) rejected for persist and stream."""
    for bad_val in ("yes", "true", 1):
        with pytest.raises(ValidationError):
            ReplanRequest.model_validate(
                {
                    "scenario_id": "case_c_feeder_rescue",
                    "plan_id": "q",
                    "expected_revision": 0,
                    "expected_state_seq": 0,
                    "persist": bad_val,
                }
            )
        with pytest.raises(ValidationError):
            DisruptionRequest.model_validate(
                {
                    "scenario_id": "case_c_feeder_rescue",
                    "plan_id": "q",
                    "expected_revision": 0,
                    "expected_state_seq": 0,
                    "persist": bad_val,
                    "events": [
                        {
                            "id": "c1",
                            "at": "2026-12-31T08:00:00+08:00",
                            "kind": "clock",
                        }
                    ],
                }
            )
        with pytest.raises(ValidationError):
            ChatRequest.model_validate(
                {
                    "scenario_id": "case_a_fee_cliff_window",
                    "message": "hello",
                    "stream": bad_val,
                }
            )


def test_p2_17_benchmark_honest_optimal_calibration_and_k0_tree() -> None:
    """P2-17: Case D optimal Brier/ECE are 0; k=0 deferred tree evaluated honestly; noncanonical args rejected."""
    sc_d = get_scenario_definition("case_d_stranding_min_loss")
    rng = np.random.default_rng(20261231)
    rows, *_ = _evaluate_cohort("golden", [sc_d.trip], rng, mc_samples=2000)
    opt_row = next(r for r in rows if r.model == "fee_cliff_optimal_stopping")
    assert opt_row.brier == 0.0
    assert opt_row.ece == 0.0

    # Case A with markups (+0, 400), (+1, 0): k=0 waits and rebooks at +1 -> true loss ~220.12 (not 159.17)
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig_a = sc_a.trip.origin_at
    da = sc_a.trip.model_dump(mode="python")
    da["rebook"]["markups"] = (
        Markup(at=orig_a, extra_cny=Decimal("400.00")),
        Markup(at=orig_a + timedelta(minutes=1), extra_cny=Decimal("0.00")),
    )
    ta = Trip.model_validate(da)
    comp_k0 = compile_observations(ta, kappa_override=0.0)
    sol_k0 = solve_optimal_stopping(ta, comp_k0, kappa=0.0)
    comp_true = compile_observations(ta, kappa_override=ta.kappa)
    true_loss = evaluate_policy_tree_under_true_model(ta, sol_k0, comp_true)
    assert abs(true_loss - 220.12) < 0.05

    with pytest.raises(ValueError, match="Canonical benchmark"):
        run_all_benchmarks(seed=12345, mc_samples=30000, save=False)


def test_p2_18_consistent_4096_leaf_cap_including_rare_positive_branches() -> None:
    """P2-18: 13 binary signals with p=1e-16 rejected on BOTH evaluate and compare."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    da = sc_a.trip.model_dump(mode="python")
    da["signals"] = tuple(
        Signal(
            id=f"rare_{i}",
            at=sc_a.trip.origin_at + timedelta(minutes=89),
            law=(
                MassPoint(value=0, p=(1.0 - 1e-16,) * 5),
                MassPoint(value=1, p=(1e-16,) * 5),
            ),
        )
        for i in range(13)
    )
    t_rare = Trip.model_validate(da)
    comp = compile_observations(t_rare)
    with pytest.raises(ModelTooLargeEngineError):
        evaluate_static_strategy(t_rare, comp, "HOLD_FOREVER", kappa=t_rare.kappa)
    with pytest.raises(ModelTooLargeEngineError):
        solve_optimal_stopping(t_rare, comp, kappa=t_rare.kappa)


def test_p2_19_initial_scenario_observations_seeded_in_event_idempotency(tmp_path: Path) -> None:
    """P2-19: Re-submitting initial scenario observation replays cleanly; conflicting value -> 409 DUPLICATE_EVENT."""
    app = create_app(db_path=tmp_path / "p2_19.sqlite3")
    with TestClient(app) as client:
        # Persist Case C at (rev=1, seq=0) via /api/disruptions or service replan
        sc_c = get_scenario_definition("case_c_feeder_rescue")
        r_init = client.post(
            "/api/disruptions",
            json={
                "scenario_id": "case_c_feeder_rescue",
                "plan_id": "pc",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 0,
                "events": [
                    {
                        "id": "obs_c_metro18",
                        "at": sc_c.trip.origin_at.isoformat(),
                        "kind": "signal",
                        "signal_id": "metro_obs18",
                        "value": 18,
                    }
                ],
            },
        )
        assert r_init.status_code == 200
        assert r_init.json()["version"]["state_seq"] == 0
        assert r_init.json()["accepted_event_ids"] == []
        assert r_init.json()["replayed_event_ids"] == ["obs_c_metro18"]

        # Re-submitting obs_c_metro18 with conflicting value=0 returns 409 DUPLICATE_EVENT
        r_conf = client.post(
            "/api/disruptions",
            json={
                "plan_id": "pc",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 1,
                "events": [
                    {
                        "id": "obs_c_metro18",
                        "at": sc_c.trip.origin_at.isoformat(),
                        "kind": "signal",
                        "signal_id": "metro_obs18",
                        "value": 0,
                    }
                ],
            },
        )
        assert r_conf.status_code == 409
        assert r_conf.json()["error"]["code"] == "DUPLICATE_EVENT"


def test_p2_20_out_of_support_delay_history_tracked_monotonically() -> None:
    """P2-20: Sequential DelayEvents 86 -> 1 rejected consistently just like 85 -> 1."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig = sc_a.trip.origin_at
    da = sc_a.trip.model_dump(mode="python")
    da["now"] = orig + timedelta(minutes=10)
    da["observations"] = (
        DelayEvent(id="d86", at=orig + timedelta(minutes=5), service_id="a_hsr_primary", delay_min=86),
        DelayEvent(id="d1", at=orig + timedelta(minutes=10), service_id="a_hsr_primary", delay_min=1),
    )
    with pytest.raises(ImpossibleObservationEngineError):
        compile_observations(Trip.model_validate(da))


def test_p2_22_pre_origin_markup_active() -> None:
    """P2-22: Markup active before origin_at (-1m) applies at t=0."""
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig = sc_a.trip.origin_at
    mk = (Markup(at=orig - timedelta(minutes=1), extra_cny=Decimal("100.00")),)
    assert active_markup_fen(0, orig, mk) == 10000


def test_p2_23_edge_inputs_no_500_and_numeric_timestamp_rejected(tmp_path: Path) -> None:
    """P2-23: Pre-origin services, 1-9e-13 laws, huge markup, and Unix int timestamps handled cleanly."""
    app = create_app(db_path=tmp_path / "p2_23.sqlite3")
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    orig = sc_a.trip.origin_at

    with TestClient(app) as client:
        # 1. Numeric Unix timestamp rejected with 422
        bad_ts = sc_a.trip.model_dump(mode="json")
        bad_ts["now"] = 1798675200
        r_ts = client.post("/api/itinerary/evaluate", json={"trip": bad_ts})
        assert r_ts.status_code == 422

        # 2. Primary service entirely before origin (-40..-10) does not 500
        pre_svc = sc_a.trip.model_dump(mode="json")
        s0 = pre_svc["legs"][2]["services"][0]
        s0["check_in_cutoff"] = (orig - timedelta(minutes=40)).isoformat()
        s0["boarding_close"] = (orig - timedelta(minutes=30)).isoformat()
        s0["scheduled_departure"] = (orig - timedelta(minutes=20)).isoformat()
        s0["scheduled_arrival"] = (orig - timedelta(minutes=10)).isoformat()
        r_pre = client.post("/api/itinerary/evaluate", json={"trip": pre_svc})
        assert r_pre.status_code == 200

        # 3. Deterministic laws each summing to 1 - 9e-13 do not 500
        eps_trip = sc_a.trip.model_dump(mode="json")
        eps_val = 1.0 - 9e-13
        eps_trip["legs"][0]["duration"] = [{"value": 5, "p": [eps_val] * 5}]
        eps_trip["legs"][1]["duration"] = [{"value": 4, "p": [eps_val] * 5}]
        r_eps = client.post("/api/itinerary/evaluate", json={"trip": eps_trip})
        assert r_eps.status_code == 200

        # 4. Derived fare delta + markup exceeding 10,000,000 rejected cleanly with 422
        huge_mk = sc_a.trip.model_dump(mode="json")
        huge_mk["rebook"]["line"]["services"][0]["fare_cny"] = "10000000.00"
        huge_mk["rebook"]["markups"] = [{"at": orig.isoformat(), "extra_cny": "10000000.00"}]
        r_huge = client.post("/api/itinerary/fee-cliff", json={"trip": huge_mk})
        assert r_huge.status_code == 422


def test_p2_27a_second_lifespan_and_module_app_export(tmp_path: Path) -> None:
    """P2-27a & #56 P2-1: Second lifespan reopens owned SQLite cleanly; module-level app works."""
    app = create_app(db_path=tmp_path / "reopen.sqlite3")
    sc_a = get_scenario_definition("case_a_fee_cliff_window")
    t89 = (sc_a.trip.origin_at + timedelta(minutes=89)).isoformat()

    with TestClient(app) as c1:
        r_create = c1.post(
            "/api/disruptions",
            json={
                "scenario_id": "case_a_fee_cliff_window",
                "plan_id": "lifespan_plan",
                "persist": True,
                "expected_revision": 0,
                "expected_state_seq": 0,
                "events": [
                    {"id": "e1", "at": t89, "kind": "signal", "signal_id": "warn", "value": 1}
                ],
            },
        )
        assert r_create.status_code == 200

    # Enter a SECOND lifespan on the SAME app instance and read the persisted plan
    with TestClient(app) as c2:
        r_read = c2.post("/api/itinerary/compare", json={"plan_id": "lifespan_plan"})
        assert r_read.status_code == 200
        assert r_read.json()["version"]["state_seq"] == 1

    # Module-level app export (`uvicorn tripguard.main:app`) is a valid FastAPI instance
    assert module_app.title == "TripGuard (行程防崩盾)"
