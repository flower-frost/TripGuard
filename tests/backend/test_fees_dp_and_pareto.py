"""Fee schedules, optimal stopping DP, 400-stress verification & Pareto tests (DP-01..DP-04)."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest
from benchmarks.run_benchmarks import generate_stress_trips
from data.scenarios import GOLDEN_EXPECTED, SCENARIO_IDS, get_scenario_definition

from tripguard.contracts import Markup, MassPoint, Signal, Trip
from tripguard.engine import (
    ModelTooLargeEngineError,
    air_demo_v1_fee_fen,
    build_variant_caches,
    compile_observations,
    compute_pareto_frontier,
    evaluate_static_action,
    hotel_cancel_fee_fen,
    hsr_12306_change_fee_fen,
    hsr_12306_refund_fee_fen,
    is_static_action_feasible,
    solve_optimal_stopping,
    to_minute,
)


def test_dp_01_fee_schedules_boundary_minutes_and_fen_rounding() -> None:
    """DP-01: 12306 HSR refund/change, AIR_DEMO_V1, and exclusive hotel cliff boundaries."""
    # 12306 HSR refund tiers on ¥525.00 (52500 fen)
    assert hsr_12306_refund_fee_fen(52500, 11520) == 0
    assert hsr_12306_refund_fee_fen(52500, 11519) == 2600  # 5% = 2625 -> floor 50 fen = 2600
    assert hsr_12306_refund_fee_fen(52500, 2880) == 2600
    assert hsr_12306_refund_fee_fen(52500, 2879) == 5250  # 10% = 5250
    assert hsr_12306_refund_fee_fen(52500, 1440) == 5250
    assert hsr_12306_refund_fee_fen(52500, 1439) == 10500  # 20% = 10500 (¥105.00)
    assert hsr_12306_refund_fee_fen(52500, 1) == 10500
    assert hsr_12306_refund_fee_fen(52500, 0) is None

    # ¥2 minimum and fare cap on tiny fares
    assert hsr_12306_refund_fee_fen(1000, 60) == 200  # 20% of ¥10 = ¥2.00
    assert hsr_12306_refund_fee_fen(500, 2000) == 200  # 10% of ¥5 = ¥0.50 -> min ¥2.00
    assert hsr_12306_refund_fee_fen(150, 60) == 150  # capped at fare ¥1.50

    # 12306 HSR change: same-day free pre-departure, later-day 5% / 15%, post-departure 0% / 40%
    assert hsr_12306_change_fee_fen(60000, 74000, 60, same_or_earlier_date=True) == 0
    assert hsr_12306_change_fee_fen(60000, 74000, 2880, same_or_earlier_date=False) == 0
    assert hsr_12306_change_fee_fen(60000, 74000, 2000, same_or_earlier_date=False) == 3000
    assert hsr_12306_change_fee_fen(60000, 74000, 120, same_or_earlier_date=False) == 9000
    # Downgrade fare difference incurs refund fee on (old - new)
    assert hsr_12306_change_fee_fen(60000, 50000, 60, same_or_earlier_date=True) == 2000
    assert hsr_12306_change_fee_fen(60000, 60000, 0, same_or_earlier_date=True) is None
    assert (
        hsr_12306_change_fee_fen(
            60000, 60000, 0, same_or_earlier_date=True, allow_post_departure=True
        )
        == 0
    )
    assert (
        hsr_12306_change_fee_fen(
            60000, 60000, 0, same_or_earlier_date=False, allow_post_departure=True
        )
        == 24000
    )

    # AIR_DEMO_V1 boundaries on ¥800.00 (80000 fen) + half-up 1-fen rounding
    assert air_demo_v1_fee_fen(80000, 4321) == 4000  # 5%
    assert air_demo_v1_fee_fen(80000, 4320) == 12000  # 15%
    assert air_demo_v1_fee_fen(80000, 1441) == 12000  # 15%
    assert air_demo_v1_fee_fen(80000, 1440) == 24000  # 30%
    assert air_demo_v1_fee_fen(80000, 241) == 24000  # 30%
    assert air_demo_v1_fee_fen(80000, 240) == 40000  # 50%
    assert air_demo_v1_fee_fen(80000, 121) == 40000  # 50%
    assert air_demo_v1_fee_fen(80000, 120) == 64000  # 80%
    assert air_demo_v1_fee_fen(80000, 1) == 64000
    assert air_demo_v1_fee_fen(80000, 0) is None
    assert air_demo_v1_fee_fen(101, 4321) == 5  # 101*500 = 50500 -> +5000 = 55500 // 10000 = 5
    assert air_demo_v1_fee_fen(110, 4321) == 6  # 110*500 = 55000 -> +5000 = 60000 // 10000 = 6

    # Exclusive hotel free-cancel cliff: t < T_hotel free, t >= T_hotel full penalty
    assert hotel_cancel_fee_fen(9, 10, 68000) == 0
    assert hotel_cancel_fee_fen(10, 10, 68000) == 68000
    assert hotel_cancel_fee_fen(11, 10, 68000) == 68000


def test_dp_02_case_a_optimal_stopping_matches_exhaustive_and_golden() -> None:
    """DP-02: Case A optimal stopping (¥159.174138) strictly beats Hold & Panic and matches tree."""
    trip = get_scenario_definition("case_a_fee_cliff_window").trip
    compiled = compile_observations(trip)
    sol = solve_optimal_stopping(trip, compiled, kappa=trip.kappa)
    pol = sol.policy

    exp = GOLDEN_EXPECTED["case_a_fee_cliff_window"]
    assert pol.recommendation == exp.recommendation
    assert pol.decision_cliff_at is not None
    assert to_minute(pol.decision_cliff_at, trip.origin_at) == exp.decision_cliff_offset
    assert abs(pol.metrics.expected_loss_cny - exp.expected_loss_cny) < 1e-6
    assert abs(pol.metrics.on_time_prob - exp.on_time_prob) < 1e-8
    assert abs(pol.metrics.strand_prob - exp.strand_prob) < 1e-8
    assert pol.savings_vs_hold_cny > 67.8
    assert pol.savings_vs_panic_cny is not None and pol.savings_vs_panic_cny > 60.9
    assert len(pol.branches) == 2
    by_val = {b.value: b for b in pol.branches}
    assert by_val[0].action == "HOLD_FOREVER"
    assert by_val[1].action == "REBOOK_BACKUP"
    # Independent exhaustive enumeration over all Case A deterministic policies (not DP's own branches)
    from tripguard.engine import bayes_update, coupled_law_sparse, evaluate_static_action

    sig = trip.signals[0]
    vals, coupled = coupled_law_sparse(sig.law, compiled.base_prior, trip.kappa)
    pred = compiled.posterior @ coupled
    base_c, rebook_c, _ = build_variant_caches(
        trip, compiled, additive_delays={}, kappa=trip.kappa, activation_min=89
    )
    branch_best_losses = []
    for m_idx in range(len(vals)):
        p_y = float(pred[m_idx])
        c_post = bayes_update(compiled.posterior, [coupled[:, m_idx]])
        best_y = min(
            evaluate_static_action(
                trip, act, 89, c_post, base_cache=base_c, rebook_cache=rebook_c, feeder_cache=None
            ).metrics.expected_loss_cny
            for act in ("HOLD_FOREVER", "REBOOK_BACKUP", "CANCEL_DOWNSTREAM", "ABORT_MIN_LOSS")
        )
        branch_best_losses.append(p_y * best_y)
    exhaustive_opt = sum(branch_best_losses)
    assert abs(exhaustive_opt - pol.metrics.expected_loss_cny) < 1e-9


def test_dp_03_stress_400_optimal_never_worse_than_best_baseline() -> None:
    """DP-03: Across 400 stress scenarios (seed=20261231), optimal DP is worse 0/400 times."""
    stress_trips = generate_stress_trips(seed=20261231, count=400)
    worse_count = 0
    for trip in stress_trips:
        compiled = compile_observations(trip)
        sol = solve_optimal_stopping(trip, compiled, kappa=trip.kappa)
        now_min = to_minute(trip.now, trip.origin_at)
        base_c, rebook_c, feeder_c = build_variant_caches(
            trip, compiled, additive_delays=compiled.leg_additive_delays, kappa=trip.kappa
        )
        best_static = evaluate_static_action(
            trip,
            "HOLD_FOREVER",
            now_min,
            compiled.posterior,
            base_cache=base_c,
            rebook_cache=rebook_c,
            feeder_cache=feeder_c,
        ).metrics.expected_loss_cny
        for act in ("REBOOK_BACKUP", "SWITCH_FEEDER", "CANCEL_DOWNSTREAM", "ABORT_MIN_LOSS"):
            if is_static_action_feasible(trip, compiled, act, now_min):
                val = evaluate_static_action(
                    trip,
                    act,
                    now_min,
                    compiled.posterior,
                    base_cache=base_c,
                    rebook_cache=rebook_c,
                    feeder_cache=feeder_c,
                ).metrics.expected_loss_cny
                best_static = min(best_static, val)
        if sol.policy.metrics.expected_loss_cny > best_static + 1e-9:
            worse_count += 1
    assert worse_count == 0


def test_dp_04_pareto_golden_cases_zero_voi_and_model_too_large() -> None:
    """DP-04: All 4 Golden Cases, Pareto non-dominance, zero-VOI counterexample & 4,096 leaf cap."""
    for sid in SCENARIO_IDS:
        trip = get_scenario_definition(sid).trip
        comp = compile_observations(trip)
        sol = solve_optimal_stopping(trip, comp, kappa=trip.kappa)
        frontier = compute_pareto_frontier(trip, comp, sol, kappa=trip.kappa)
        exp = GOLDEN_EXPECTED[sid]

        assert sol.policy.recommendation == exp.recommendation
        assert sol.policy.decision_cliff_at is not None
        assert to_minute(sol.policy.decision_cliff_at, trip.origin_at) == exp.decision_cliff_offset
        assert abs(sol.policy.metrics.expected_loss_cny - exp.expected_loss_cny) < 1e-6
        assert abs(sol.policy.metrics.on_time_prob - exp.on_time_prob) < 1e-8
        assert abs(sol.policy.metrics.strand_prob - exp.strand_prob) < 1e-8
        assert abs(sol.policy.metrics.abort_prob - exp.abort_prob) < 1e-8

        # Frontier is non-empty and pairwise non-dominated
        assert len(frontier) >= 1
        assert abs(frontier[0].metrics.expected_loss_cny - sol.policy.metrics.expected_loss_cny) < 1e-8
        for i, a in enumerate(frontier):
            for j, b in enumerate(frontier):
                if i == j:
                    continue
                ua = (a.metrics.expected_loss_cny, -a.metrics.on_time_prob, a.metrics.strand_prob)
                ub = (b.metrics.expected_loss_cny, -b.metrics.on_time_prob, b.metrics.strand_prob)
                assert not (
                    all(ua[k] <= ub[k] + 1e-9 for k in range(3))
                    and any(ua[k] < ub[k] - 1e-9 for k in range(3))
                )

    # Zero-VOI counterexample (math_model.md §6.2): raising Case A backup fare delta to +¥1,200
    case_a = get_scenario_definition("case_a_fee_cliff_window").trip
    data = case_a.model_dump(mode="python")
    svcs = list(data["rebook"]["line"]["services"])
    svcs[0] = dict(svcs[0])
    svcs[0]["fare_cny"] = Decimal("1800.00")  # +1200 over 600
    data["rebook"]["line"]["services"] = tuple(svcs)
    data["rebook"]["markups"] = (
        Markup(at=case_a.origin_at + timedelta(minutes=90), extra_cny=Decimal("200.00")),
    )
    trip_zero_voi = Trip.model_validate(data)
    comp_zv = compile_observations(trip_zero_voi)
    sol_zv = solve_optimal_stopping(trip_zero_voi, comp_zv, kappa=trip_zero_voi.kappa)
    assert abs(sol_zv.policy.savings_vs_hold_cny) < 1e-9

    # 13 binary future signals => 2^13 = 8,192 > 4,096 positive leaves -> MODEL_TOO_LARGE
    big = case_a.model_dump(mode="python")
    big["signals"] = tuple(
        Signal(
            id=f"sig_{i}",
            at=case_a.origin_at + timedelta(minutes=10 + i),
            law=(
                MassPoint(value=0, p=(0.5, 0.5, 0.5, 0.5, 0.5)),
                MassPoint(value=1, p=(0.5, 0.5, 0.5, 0.5, 0.5)),
            ),
        )
        for i in range(13)
    )
    big_trip = Trip.model_validate(big)
    comp_big = compile_observations(big_trip)
    with pytest.raises(ModelTooLargeEngineError):
        solve_optimal_stopping(big_trip, comp_big, kappa=big_trip.kappa)
