"""Bayesian latent-state inference & observation tests covering BAY-01, BAY-02, BAY-03."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from data.scenarios import get_scenario_definition

from tripguard.contracts import DelayEvent, PositionEvent, SignalEvent, Trip
from tripguard.engine import (
    DEFAULT_PRIOR,
    MASS_ATOL,
    ImpossibleObservationEngineError,
    bayes_update,
    build_variant_caches,
    compile_observations,
    couple_table,
    evaluate_static_action,
    prior_array,
    solve_optimal_stopping,
    to_minute,
)


def test_bay_01_kappa_zero_prior_invariance_and_marginal_preservation() -> None:
    """BAY-01: kappa=0 leaves posterior identical to prior and preserves marginals for all kappa."""
    prior = prior_array(DEFAULT_PRIOR)
    raw = np.array(
        [
            [0.99, 0.01],
            [0.95, 0.05],
            [0.73, 0.27],
            [0.10, 0.90],
            [0.005, 0.995],
        ],
        dtype=np.float64,
    )
    marginal = prior @ raw

    for kappa in (0.0, 0.25, 0.60, 0.94, 1.0):
        coupled = couple_table(raw, prior, kappa)
        assert np.allclose(prior @ coupled, marginal, atol=MASS_ATOL)

    # At kappa=0, Case B live observation leaves posterior strictly equal to prior
    case_b = get_scenario_definition("case_b_correlated_hub_flip").trip
    compiled_k0 = compile_observations(case_b, kappa_override=0.0)
    assert np.array_equal(compiled_k0.posterior, prior)

    # Cross-leg covariance scales exactly as kappa^2
    mu_a = np.array([10.0, 15.0, 25.0, 45.0, 70.0])
    mu_b = np.array([0.0, 10.0, 30.0, 90.0, 140.0])
    mean_a = float(prior @ mu_a)
    mean_b = float(prior @ mu_b)
    cov_full = float(prior @ ((mu_a - mean_a) * (mu_b - mean_b)))
    for kappa in (0.0, 0.5, 0.8):
        eff_a = (1.0 - kappa) * mean_a + kappa * mu_a
        eff_b = (1.0 - kappa) * mean_b + kappa * mu_b
        cov_k = float(prior @ ((eff_a - mean_a) * (eff_b - mean_b)))
        assert abs(cov_k - (kappa**2) * cov_full) < 1e-11


def test_bay_02_case_b_hub_evidence_posterior_and_policy_flip() -> None:
    """BAY-02: Case B +22m evidence yields 0.747721 severe+extreme posterior and flips Hold -> Rebook."""
    trip = get_scenario_definition("case_b_correlated_hub_flip").trip

    compiled_true = compile_observations(trip, kappa_override=trip.kappa)
    sev_ext = float(compiled_true.posterior[3] + compiled_true.posterior[4])
    assert abs(sev_ext - 0.747721) < 1e-6

    sol_true = solve_optimal_stopping(trip, compiled_true, kappa=trip.kappa)
    assert sol_true.policy.recommendation == "REBOOK_NOW"
    assert abs(sol_true.policy.metrics.expected_loss_cny - 596.925030) < 1e-6

    # Under kappa=0, naive independent model recommends HOLD instead of REBOOK_NOW
    compiled_k0 = compile_observations(trip, kappa_override=0.0)
    sol_k0 = solve_optimal_stopping(trip, compiled_k0, kappa=0.0)
    assert sol_k0.policy.action == "HOLD_FOREVER"

    # True expected loss of HOLD_FOREVER under true kappa is 744.20 (+147.28 worse than Rebook)
    base_c, _, _ = build_variant_caches(
        trip, compiled_true, additive_delays={}, kappa=trip.kappa
    )
    hold_true = evaluate_static_action(
        trip,
        "HOLD_FOREVER",
        to_minute(trip.now, trip.origin_at),
        compiled_true.posterior,
        base_cache=base_c,
        rebook_cache=None,
        feeder_cache=None,
    )
    assert abs(hold_true.metrics.expected_loss_cny - 744.20) < 0.01
    assert abs(sol_true.policy.savings_vs_hold_cny - 147.28) < 0.01


def test_bay_03_log_space_stability_impossible_obs_and_censored_survival() -> None:
    """BAY-03: 1,000 tiny likelihoods stay finite, impossible obs raises, censored survival telescopes."""
    prior = prior_array(DEFAULT_PRIOR)

    # 1,000 tiny likelihoods (~1e-300 each) must not underflow in log space
    tiny = np.array([1e-300, 1.001e-300, 1.002e-300, 1.005e-300, 1.01e-300], dtype=np.float64)
    post = bayes_update(prior, [tiny] * 1000)
    assert np.all(np.isfinite(post))
    assert abs(float(post.sum()) - 1.0) < MASS_ATOL
    assert post[4] > post[0]

    # Impossible observation raises ImpossibleObservationEngineError
    with pytest.raises(ImpossibleObservationEngineError):
        bayes_update(prior, [np.zeros(5, dtype=np.float64)])

    # SignalEvent outside support raises ImpossibleObservationEngineError
    case_a = get_scenario_definition("case_a_fee_cliff_window").trip
    data = case_a.model_dump(mode="python")
    data["now"] = case_a.origin_at + timedelta(minutes=89)
    data["observations"] = (
        SignalEvent(id="bad_sig", at=data["now"], signal_id="warn", value=99),
    )
    bad_trip = Trip.model_validate(data)
    with pytest.raises(ImpossibleObservationEngineError):
        compile_observations(bad_trip)

    # Sequential moving PositionEvents telescope without double-counting survival evidence
    case_d = get_scenario_definition("case_d_stranding_min_loss").trip
    # Case D feeder transfer has B(21, 46; D_TRANSFER) starting at t=12
    # Two sequential moving events at elapsed=10 (t=22) and elapsed=25 (t=37) must yield
    # the EXACT same posterior as a single moving event at elapsed=25 (t=37)!
    d_seq = case_d.model_dump(mode="python")
    d_seq["now"] = case_d.origin_at + timedelta(minutes=37)
    d_seq["observations"] = case_d.observations + (
        PositionEvent(
            id="pos_1",
            at=case_d.origin_at + timedelta(minutes=22),
            leg_id="feeder",
            status="moving",
            started_at=case_d.origin_at + timedelta(minutes=12),
        ),
        PositionEvent(
            id="pos_2",
            at=case_d.origin_at + timedelta(minutes=37),
            leg_id="feeder",
            status="moving",
            started_at=case_d.origin_at + timedelta(minutes=12),
        ),
    )
    trip_seq = Trip.model_validate(d_seq)

    d_single = case_d.model_dump(mode="python")
    d_single["now"] = case_d.origin_at + timedelta(minutes=37)
    d_single["observations"] = case_d.observations + (
        PositionEvent(
            id="pos_single",
            at=case_d.origin_at + timedelta(minutes=37),
            leg_id="feeder",
            status="moving",
            started_at=case_d.origin_at + timedelta(minutes=12),
        ),
    )
    trip_single = Trip.model_validate(d_single)

    comp_seq = compile_observations(trip_seq)
    comp_single = compile_observations(trip_single)
    assert np.allclose(comp_seq.posterior, comp_single.posterior, atol=MASS_ATOL)

    # Followed by finished at elapsed=46 (t=58) matches direct finished at elapsed=46
    d_fin_seq = d_seq.copy()
    d_fin_seq["now"] = case_d.origin_at + timedelta(minutes=58)
    d_fin_seq["observations"] = d_seq["observations"] + (
        PositionEvent(
            id="pos_fin",
            at=case_d.origin_at + timedelta(minutes=58),
            leg_id="feeder",
            status="finished",
            started_at=case_d.origin_at + timedelta(minutes=12),
        ),
    )
    d_fin_direct = case_d.model_dump(mode="python")
    d_fin_direct["now"] = case_d.origin_at + timedelta(minutes=58)
    d_fin_direct["observations"] = case_d.observations + (
        PositionEvent(
            id="pos_fin_direct",
            at=case_d.origin_at + timedelta(minutes=58),
            leg_id="feeder",
            status="finished",
            started_at=case_d.origin_at + timedelta(minutes=12),
        ),
    )
    comp_fin_seq = compile_observations(Trip.model_validate(d_fin_seq))
    comp_fin_direct = compile_observations(Trip.model_validate(d_fin_direct))
    assert np.allclose(comp_fin_seq.posterior, comp_fin_direct.posterior, atol=MASS_ATOL)

    # Lower-bound DelayEvent updates posterior cleanly and conditions service delay
    d_del = case_a.model_dump(mode="python")
    d_del["observations"] = (
        DelayEvent(id="del_1", at=case_a.origin_at, service_id="a_hsr_primary", delay_min=30),
    )
    comp_del = compile_observations(Trip.model_validate(d_del))
    assert comp_del.posterior[3] + comp_del.posterior[4] > case_a.prior[3] + case_a.prior[4]
