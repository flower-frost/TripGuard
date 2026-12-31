"""Exact continuous and discrete-timetable scheduled cascade propagation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from tripguard.contracts import (
    ContinuousLeg,
    Leg,
    LegOutcome,
    ScheduledLeg,
    ServiceOutcome,
    Trip,
)
from tripguard.engine.bayes import NUM_REGIMES, couple_table, coupled_law_sparse, prior_array
from tripguard.engine.pmf import (
    MASS_ATOL,
    apply_start_after,
    assert_mass_conserved,
    clamp_prob,
    convolve_with_horizon,
    law_to_sparse,
    pmf_to_arrival_points,
    sparse_to_dense,
    to_minute,
)


@dataclass(frozen=True)
class PreparedService:
    """Single scheduled service compiled to minute offsets and a regime-specific delay PMF."""

    service_id: str
    cutoff: int
    arrival: int
    seat_probability: float
    supplement: float
    delay_pmf: np.ndarray


@dataclass(frozen=True)
class CascadeResult:
    """Full multi-leg mixture cascade output across all 5 regimes."""

    arrival_pmf: np.ndarray
    stranded: float
    horizon_overflow: float
    expected_supplement: float
    max_mass_error: float
    legs: tuple[LegOutcome, ...]
    regime_pmfs: np.ndarray  # shape (5, horizon + 1)
    regime_stranded: np.ndarray  # shape (5,)
    regime_overflow: np.ndarray  # shape (5,)
    regime_supplements: np.ndarray  # shape (5,)
    # Per-leg 5-regime distributions for exact branch-weighted OPTIMAL diagnostics
    leg_ids: tuple[str, ...]
    leg_regime_pmfs: tuple[np.ndarray, ...]
    leg_regime_stranded: tuple[np.ndarray, ...]
    leg_regime_overflow: tuple[np.ndarray, ...]
    leg_svc_ids: tuple[tuple[str, ...], ...]
    leg_svc_supps: tuple[tuple[float, ...], ...]
    leg_regime_svc_masses: tuple[tuple[np.ndarray, ...], ...]


@dataclass(frozen=True)
class ObservedLegOverride:
    """Physical override on a leg derived from live observations."""

    mode: str  # "moving" | "finished"
    at_min: int
    anchor_min: int = 0
    # For "moving": shape (5, max_offset + 1), arrival time is anchor_min + offset
    remaining_pmf: np.ndarray | None = None
    # For scheduled legs: realized boarded service and its financial supplement
    service_id: str | None = None
    incurred_supplement: float = 0.0


def _place_shifted_pmf(
    anchor_min: int,
    offset_pmf: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, float, float]:
    """Place a single-regime offset PMF anchored at anchor_min onto [0..horizon] + overflow."""
    out = np.zeros(horizon + 1, dtype=np.float64)
    if anchor_min > horizon:
        ov = float(offset_pmf.sum())
        assert_mass_conserved(out, ov, atol=MASS_ATOL)
        return out, ov, ov

    start_d = max(0, -anchor_min)
    end_d = horizon + 1 - anchor_min
    if start_d < len(offset_pmf) and end_d > start_d:
        visible = offset_pmf[start_d : min(end_d, len(offset_pmf))]
        out_start = anchor_min + start_d
        out[out_start : out_start + len(visible)] += visible
    ov = float(offset_pmf[max(0, end_d) :].sum()) if end_d < len(offset_pmf) else 0.0
    assert_mass_conserved(out, ov, atol=MASS_ATOL)
    return out, ov, ov


def propagate_scheduled(
    p: np.ndarray,
    stranded: float,
    services: list[PreparedService],
    horizon: int,
    *,
    min_arrival: int | None = None,
) -> tuple[np.ndarray, float, float, float, list[float]]:
    """Exact O(G * M) discontinuous cutoff and fallback propagation (math_model.md §3.2)."""
    if min_arrival is not None and min_arrival > 0:
        residual, shift_ov = apply_start_after(p, min_arrival, horizon)
        stranded = float(stranded) + shift_ov
        horizon_overflow = shift_ov
    else:
        residual = p.copy()
        horizon_overflow = 0.0

    out = np.zeros(horizon + 1, dtype=np.float64)
    expected_supplement = 0.0
    service_masses: list[float] = []

    for svc in services:
        c = svc.cutoff
        a = svc.arrival
        q = svc.seat_probability
        upper = max(0, min(c + 1, horizon + 1))
        if upper <= 0:
            service_masses.append(0.0)
            continue

        eligible = residual[:upper]
        boarded = float(q * eligible.sum())
        if boarded == 0.0:
            service_masses.append(0.0)
            continue
        eligible *= 1.0 - q

        delay = svc.delay_pmf
        if a > horizon:
            ov = float(boarded * delay.sum())
        else:
            start_d = max(0, -a)
            end_d = horizon + 1 - a
            if start_d < len(delay) and end_d > start_d:
                visible = delay[start_d : min(end_d, len(delay))]
                out_start = a + start_d
                out[out_start : out_start + len(visible)] += boarded * visible
            ov = float(boarded * delay[max(0, end_d) :].sum()) if end_d < len(delay) else 0.0
        stranded += ov
        horizon_overflow += ov
        expected_supplement += boarded * svc.supplement
        service_masses.append(boarded)

    stranded += float(residual.sum())
    assert_mass_conserved(out, stranded, atol=MASS_ATOL)
    return out, stranded, expected_supplement, horizon_overflow, service_masses


def build_continuous_dense_pmf(
    leg: ContinuousLeg,
    base_prior: np.ndarray,
    kappa: float,
    additive_delay: int = 0,
) -> np.ndarray:
    """Build dense coupled duration PMF of shape (5, max_d + additive_delay + 1)."""
    values, coupled = coupled_law_sparse(leg.duration, base_prior, kappa)
    return sparse_to_dense(values, coupled, shift=additive_delay)


def build_service_dense_delay(
    delay_law: tuple,
    base_prior: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Build dense coupled delay PMF of shape (5, max_d + 1) for a scheduled service."""
    values, raw = law_to_sparse(delay_law)
    coupled = couple_table(raw, base_prior, kappa)
    return sparse_to_dense(values, coupled)


def propagate_itinerary(
    *,
    legs: tuple[Leg, ...],
    origin_at: datetime,
    horizon: int,
    base_prior: np.ndarray,
    posterior: np.ndarray,
    kappa: float,
    start_min: int = 0,
    leg_additive_delays: dict[str, int] | None = None,
    leg_overrides: dict[str, ObservedLegOverride] | None = None,
    service_delay_overrides: dict[str, np.ndarray] | None = None,
    leg_min_starts: dict[int, int] | None = None,
) -> CascadeResult:
    """Propagate all legs inside each regime k separately, then mix by posterior."""
    add_delays = leg_additive_delays or {}
    overrides = leg_overrides or {}
    svc_overrides = service_delay_overrides or {}
    min_starts = leg_min_starts or {}

    # Index compiled leg specs strictly by position (never by id) to prevent ID collision aliasing
    compiled_continuous: dict[int, tuple[int | None, np.ndarray]] = {}
    compiled_scheduled: dict[int, list[tuple[str, int, int, float, float, np.ndarray]]] = {}

    for idx, leg in enumerate(legs):
        if isinstance(leg, ContinuousLeg):
            sa = to_minute(leg.start_after, origin_at) if leg.start_after is not None else None
            if idx in min_starts:
                sa = min_starts[idx] if sa is None else max(sa, min_starts[idx])
            dense = build_continuous_dense_pmf(
                leg, base_prior, kappa, additive_delay=add_delays.get(leg.id, 0)
            )
            compiled_continuous[idx] = (sa, dense)
        else:
            svcs_spec: list[tuple[str, int, int, float, float, np.ndarray]] = []
            for svc in leg.services:
                cutoff = min(
                    to_minute(svc.check_in_cutoff, origin_at),
                    to_minute(svc.boarding_close, origin_at),
                )
                arr = to_minute(svc.scheduled_arrival, origin_at)
                if svc.id in svc_overrides:
                    delay_dense = svc_overrides[svc.id]
                else:
                    delay_dense = build_service_dense_delay(svc.delay, base_prior, kappa)
                svcs_spec.append(
                    (
                        svc.id,
                        cutoff,
                        arr,
                        float(svc.seat_available_prob),
                        float(svc.supplement_cny),
                        delay_dense,
                    )
                )
            compiled_scheduled[idx] = svcs_spec

    last_override_idx = -1
    for idx, leg in enumerate(legs):
        if leg.id in overrides:
            last_override_idx = idx

    regime_final_pmfs = np.zeros((NUM_REGIMES, horizon + 1), dtype=np.float64)
    regime_final_stranded = np.zeros(NUM_REGIMES, dtype=np.float64)
    regime_final_overflow = np.zeros(NUM_REGIMES, dtype=np.float64)
    regime_final_supp = np.zeros(NUM_REGIMES, dtype=np.float64)

    num_legs = len(legs)
    leg_pmfs = [np.zeros((NUM_REGIMES, horizon + 1), dtype=np.float64) for _ in range(num_legs)]
    leg_stranded = [np.zeros(NUM_REGIMES, dtype=np.float64) for _ in range(num_legs)]
    leg_overflow = [np.zeros(NUM_REGIMES, dtype=np.float64) for _ in range(num_legs)]
    leg_svc_masses: list[list[np.ndarray]] = [
        [np.zeros(NUM_REGIMES, dtype=np.float64) for _ in leg.services]
        if isinstance(leg, ScheduledLeg)
        else []
        for leg in legs
    ]
    leg_svc_supps: list[tuple[float, ...]] = [
        tuple(float(svc.supplement_cny) for svc in leg.services)
        if isinstance(leg, ScheduledLeg)
        else ()
        for leg in legs
    ]
    leg_svc_ids: list[tuple[str, ...]] = [
        tuple(svc.id for svc in leg.services) if isinstance(leg, ScheduledLeg) else ()
        for leg in legs
    ]

    max_err = 0.0

    for k in range(NUM_REGIMES):
        p = np.zeros(horizon + 1, dtype=np.float64)
        stranded = 0.0
        if 0 <= start_min <= horizon:
            p[start_min] = 1.0
        else:
            stranded = 1.0
        cum_overflow = 0.0 if stranded == 0.0 else 1.0
        cum_supp = 0.0
        realized_supp = 0.0

        for idx, leg in enumerate(legs):
            if leg.id in overrides:
                ov = overrides[leg.id]
                if ov.mode == "finished":
                    p = np.zeros(horizon + 1, dtype=np.float64)
                    if 0 <= ov.at_min <= horizon:
                        p[ov.at_min] = 1.0
                        stranded = 0.0
                        leg_ov_k = 0.0
                    else:
                        stranded = 1.0
                        leg_ov_k = 1.0
                else:
                    assert ov.remaining_pmf is not None
                    p, stranded, leg_ov_k = _place_shifted_pmf(
                        ov.anchor_min, ov.remaining_pmf[k], horizon
                    )
                cum_overflow = leg_ov_k
                if isinstance(leg, ScheduledLeg) and ov.service_id is not None:
                    for j, s_id in enumerate(leg_svc_ids[idx]):
                        leg_svc_masses[idx][j][k] = 1.0 if s_id == ov.service_id else 0.0
                    realized_supp += ov.incurred_supplement
                if idx == last_override_idx:
                    cum_supp = realized_supp
                max_err = max(max_err, assert_mass_conserved(p, stranded))
                leg_pmfs[idx][k] = p
                leg_stranded[idx][k] = stranded
                leg_overflow[idx][k] = cum_overflow
                continue

            if isinstance(leg, ContinuousLeg):
                sa, dense = compiled_continuous[idx]
                shifted, shift_ov = apply_start_after(p, sa, horizon)
                p, stranded, conv_ov = convolve_with_horizon(
                    shifted, dense[k], stranded + shift_ov, horizon
                )
                cum_overflow += shift_ov + conv_ov
                max_err = max(max_err, assert_mass_conserved(p, stranded))
            else:
                svcs = [
                    PreparedService(
                        service_id=s_id,
                        cutoff=c,
                        arrival=a,
                        seat_probability=q,
                        supplement=supp,
                        delay_pmf=d_dense[k],
                    )
                    for s_id, c, a, q, supp, d_dense in compiled_scheduled[idx]
                ]
                p, stranded, exp_supp, sched_ov, s_masses = propagate_scheduled(
                    p,
                    stranded,
                    svcs,
                    horizon,
                    min_arrival=min_starts.get(idx),
                )
                cum_overflow += sched_ov
                cum_supp += exp_supp
                for j, m_val in enumerate(s_masses):
                    leg_svc_masses[idx][j][k] = m_val
                max_err = max(max_err, assert_mass_conserved(p, stranded))

            leg_pmfs[idx][k] = p
            leg_stranded[idx][k] = stranded
            leg_overflow[idx][k] = cum_overflow

        regime_final_pmfs[k] = p
        regime_final_stranded[k] = stranded
        regime_final_overflow[k] = cum_overflow
        regime_final_supp[k] = cum_supp

    mixed_pmf = posterior @ regime_final_pmfs
    mixed_stranded = float(posterior @ regime_final_stranded)
    mixed_overflow = float(posterior @ regime_final_overflow)
    mixed_supp = float(posterior @ regime_final_supp)
    max_err = max(max_err, assert_mass_conserved(mixed_pmf, mixed_stranded))

    leg_outcomes: list[LegOutcome] = []
    for idx, leg in enumerate(legs):
        l_pmf = posterior @ leg_pmfs[idx]
        l_strand = float(posterior @ leg_stranded[idx])
        l_ov = float(posterior @ leg_overflow[idx])
        max_err = max(max_err, assert_mass_conserved(l_pmf, l_strand))
        svc_outcomes: list[ServiceOutcome] = []
        if isinstance(leg, ScheduledLeg):
            for j, s_id in enumerate(leg_svc_ids[idx]):
                b_prob = float(posterior @ leg_svc_masses[idx][j])
                svc_outcomes.append(
                    ServiceOutcome(
                        service_id=s_id,
                        boarded_prob=clamp_prob(b_prob),
                        supplement_cny=float(b_prob * leg_svc_supps[idx][j]),
                    )
                )
        leg_outcomes.append(
            LegOutcome(
                leg_id=leg.id,
                arrival_pmf=pmf_to_arrival_points(l_pmf, origin_at),
                strand_prob=clamp_prob(l_strand),
                horizon_overflow_prob=clamp_prob(l_ov),
                services=tuple(svc_outcomes),
            )
        )

    return CascadeResult(
        arrival_pmf=mixed_pmf,
        stranded=clamp_prob(mixed_stranded),
        horizon_overflow=clamp_prob(mixed_overflow),
        expected_supplement=float(mixed_supp),
        max_mass_error=max_err,
        legs=tuple(leg_outcomes),
        regime_pmfs=regime_final_pmfs,
        regime_stranded=regime_final_stranded,
        regime_overflow=regime_final_overflow,
        regime_supplements=regime_final_supp,
        leg_ids=tuple(leg.id for leg in legs),
        leg_regime_pmfs=tuple(leg_pmfs),
        leg_regime_stranded=tuple(leg_stranded),
        leg_regime_overflow=tuple(leg_overflow),
        leg_svc_ids=tuple(leg_svc_ids),
        leg_svc_supps=tuple(leg_svc_supps),
        leg_regime_svc_masses=tuple(tuple(m) for m in leg_svc_masses),
    )


def propagate_naive_linear(
    trip: Trip,
    posterior: np.ndarray,
    leg_additive_delays: dict[str, int] | None = None,
) -> tuple[np.ndarray, float]:
    """Naive baseline: replace each scheduled leg with continuous (b_0 - c_0) + D_0."""
    base_prior = prior_array(trip.prior)
    horizon = to_minute(trip.horizon_at, trip.origin_at)
    add_delays = leg_additive_delays or {}

    regime_pmfs = np.zeros((NUM_REGIMES, horizon + 1), dtype=np.float64)
    regime_stranded = np.zeros(NUM_REGIMES, dtype=np.float64)

    for k in range(NUM_REGIMES):
        p = np.zeros(horizon + 1, dtype=np.float64)
        p[0] = 1.0
        stranded = 0.0
        for leg in trip.legs:
            if isinstance(leg, ContinuousLeg):
                sa = (
                    to_minute(leg.start_after, trip.origin_at)
                    if leg.start_after is not None
                    else None
                )
                dense = build_continuous_dense_pmf(
                    leg, base_prior, trip.kappa, additive_delay=add_delays.get(leg.id, 0)
                )
                shifted, shift_ov = apply_start_after(p, sa, horizon)
                p, stranded, _ = convolve_with_horizon(
                    shifted, dense[k], stranded + shift_ov, horizon
                )
            else:
                primary = leg.services[0]
                c0 = min(
                    to_minute(primary.check_in_cutoff, trip.origin_at),
                    to_minute(primary.boarding_close, trip.origin_at),
                )
                b0 = to_minute(primary.scheduled_arrival, trip.origin_at)
                base_dur = max(0, b0 - c0)
                delay_dense = build_service_dense_delay(primary.delay, base_prior, trip.kappa)
                kernel = np.zeros(base_dur + delay_dense.shape[1], dtype=np.float64)
                kernel[base_dur:] = delay_dense[k]
                p, stranded, _ = convolve_with_horizon(p, kernel, stranded, horizon)
        regime_pmfs[k] = p
        regime_stranded[k] = stranded

    mixed_pmf = posterior @ regime_pmfs
    mixed_stranded = float(posterior @ regime_stranded)
    assert_mass_conserved(mixed_pmf, mixed_stranded)
    return mixed_pmf, clamp_prob(mixed_stranded)
