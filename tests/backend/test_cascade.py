"""Cascade propagation tests covering CAS-01, CAS-02, CAS-03, and CAS-04."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from tripguard.contracts import ContinuousLeg, MassPoint, ScheduledLeg, Service
from tripguard.engine import (
    DEFAULT_PRIOR,
    MASS_ATOL,
    PreparedService,
    convolve_with_horizon,
    propagate_itinerary,
    propagate_scheduled,
)


def _uniform_law(dist: dict[int, float]) -> tuple[MassPoint, ...]:
    return tuple(
        MassPoint(value=k, p=(v, v, v, v, v)) for k, v in sorted(dist.items(), key=lambda kv: kv[0])
    )


def test_cas_01_continuous_convolution_mass_conservation_and_horizon_overflow() -> None:
    """CAS-01: Continuous convolution conserves mass < 1e-12 and tracks horizon overflow."""
    horizon = 20
    p = np.zeros(horizon + 1, dtype=np.float64)
    p[10] = 0.4
    p[15] = 0.6

    kernel = np.zeros(12, dtype=np.float64)
    kernel[3] = 0.25
    kernel[8] = 0.50
    kernel[11] = 0.25

    out, stranded, overflow = convolve_with_horizon(p, kernel, 0.0, horizon)
    assert abs(float(out.sum()) + stranded - 1.0) < MASS_ATOL
    # Overflow pairs: (10+11=21: 0.10), (15+8=23: 0.30), (15+11=26: 0.15) => 0.55
    assert abs(overflow - 0.55) < MASS_ATOL
    assert abs(stranded - 0.55) < MASS_ATOL
    assert abs(out[13] - 0.10) < MASS_ATOL
    assert abs(out[18] - 0.35) < MASS_ATOL


@given(
    start_a=st.integers(min_value=0, max_value=25),
    start_b=st.integers(min_value=0, max_value=25),
    d1=st.integers(min_value=0, max_value=20),
    d2=st.integers(min_value=0, max_value=20),
    w=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_cas_01_property_convolution_conservation(
    start_a: int, start_b: int, d1: int, d2: int, w: float
) -> None:
    """CAS-01 property test: arbitrary PMFs conserve total mass strictly < 1e-12."""
    horizon = 30
    p = np.zeros(horizon + 1, dtype=np.float64)
    p[start_a] += w
    p[start_b] += 1.0 - w
    kernel = np.zeros(max(d1, d2) + 1, dtype=np.float64)
    kernel[d1] += 0.35
    kernel[d2] += 0.65
    out, stranded, overflow = convolve_with_horizon(p, kernel, 0.0, horizon)
    assert abs(float(out.sum()) + stranded - 1.0) < MASS_ATOL
    assert abs(stranded - overflow) < MASS_ATOL
    assert float(np.min(out)) >= 0.0


def test_cas_02_cutoff_equality_miss_and_sold_out_fallback() -> None:
    """CAS-02: Inclusive cutoff (a == c), 1-min miss (a == c+1), and partial-seat fallback."""
    horizon = 100
    # Mass 0.5 at exact cutoff 20, mass 0.5 at 21 (1 minute past cutoff 20)
    p = np.zeros(horizon + 1, dtype=np.float64)
    p[20] = 0.5
    p[21] = 0.5

    d0 = np.array([0.8, 0.0, 0.2], dtype=np.float64)  # delay 0 or 2
    d1 = np.array([1.0], dtype=np.float64)  # delay 0

    svcs = [
        PreparedService("s0", cutoff=20, arrival=40, seat_probability=1.0, supplement=0.0, delay_pmf=d0),
        PreparedService("s1", cutoff=25, arrival=60, seat_probability=0.6, supplement=100.0, delay_pmf=d1),
    ]
    out, stranded, supp, overflow, masses = propagate_scheduled(p, 0.0, svcs, horizon)
    assert abs(float(out.sum()) + stranded - 1.0) < MASS_ATOL
    # s0 boards exact 0.5 (a == 20); a == 21 misses s0 and enters s1 with q=0.6 => 0.3 boards, 0.2 stranded
    assert abs(masses[0] - 0.5) < MASS_ATOL
    assert abs(masses[1] - 0.3) < MASS_ATOL
    assert abs(stranded - 0.2) < MASS_ATOL
    assert abs(overflow - 0.0) < MASS_ATOL
    assert abs(supp - 30.0) < MASS_ATOL
    assert abs(out[40] - 0.4) < MASS_ATOL
    assert abs(out[42] - 0.1) < MASS_ATOL
    assert abs(out[60] - 0.3) < MASS_ATOL


def test_cas_03_multi_timetable_cascade_matches_exhaustive_path_enumeration() -> None:
    """CAS-03: Two-timetable cascade with stochastic transfer matches exhaustive enumeration (< 1e-12)."""
    rng = np.random.default_rng(20261231)
    horizon = 120
    max_pmf_err = 0.0

    for _ in range(60):
        # Initial arrival PMF over 2 points
        a_vals = sorted(rng.choice(range(5, 20), size=2, replace=False).tolist())
        a_probs = [0.6, 0.4]
        p0 = np.zeros(horizon + 1, dtype=np.float64)
        for v, pr in zip(a_vals, a_probs, strict=True):
            p0[v] = pr

        # Timetable 1: 2 services
        c10 = int(rng.integers(8, 18))
        c11 = int(rng.integers(c10 + 3, c10 + 12))
        arr10 = c10 + 20
        arr11 = c11 + 20
        q11 = float(rng.uniform(0.3, 0.95))
        d10_val = int(rng.integers(2, 10))
        d11_val = int(rng.integers(2, 10))
        r10 = float(rng.uniform(0.1, 0.6))
        r11 = float(rng.uniform(0.1, 0.6))

        # Stochastic transfer
        tr_vals = [5, 12]
        tr_probs = [0.7, 0.3]

        # Timetable 2: 2 services
        c20 = arr10 + 8
        c21 = arr11 + 15
        arr20 = c20 + 25
        arr21 = c21 + 25
        q21 = float(rng.uniform(0.4, 0.95))
        d20_val = int(rng.integers(2, 12))
        d21_val = int(rng.integers(2, 12))
        r20 = float(rng.uniform(0.1, 0.5))
        r21 = float(rng.uniform(0.1, 0.5))

        def _delay_vec(d_val: int, r: float) -> np.ndarray:
            arr = np.zeros(d_val + 1, dtype=np.float64)
            arr[0] = 1.0 - r
            arr[d_val] = r
            return arr

        svcs1 = [
            PreparedService("1a", c10, arr10, 1.0, 0.0, _delay_vec(d10_val, r10)),
            PreparedService("1b", c11, arr11, q11, 50.0, _delay_vec(d11_val, r11)),
        ]
        svcs2 = [
            PreparedService("2a", c20, arr20, 1.0, 0.0, _delay_vec(d20_val, r20)),
            PreparedService("2b", c21, arr21, q21, 80.0, _delay_vec(d21_val, r21)),
        ]
        tr_kernel = np.zeros(13, dtype=np.float64)
        tr_kernel[5] = 0.7
        tr_kernel[12] = 0.3

        p1, s1, _, _, _ = propagate_scheduled(p0, 0.0, svcs1, horizon)
        p_tr, s_tr, _ = convolve_with_horizon(p1, tr_kernel, s1, horizon)
        p2, s2, _, _, _ = propagate_scheduled(p_tr, s_tr, svcs2, horizon)

        # Brute-force exhaustive enumeration over all paths
        enum_pmf = np.zeros(horizon + 1, dtype=np.float64)
        enum_strand = 0.0
        for a, pa in zip(a_vals, a_probs, strict=True):
            # Leg 1 options
            l1_outcomes: list[tuple[float, int | None]] = []
            rem = 1.0
            if a <= c10:
                l1_outcomes.append((rem * (1.0 - r10), arr10))
                l1_outcomes.append((rem * r10, arr10 + d10_val))
                rem = 0.0
            if rem > 0.0 and a <= c11:
                take = rem * q11
                l1_outcomes.append((take * (1.0 - r11), arr11))
                l1_outcomes.append((take * r11, arr11 + d11_val))
                rem *= 1.0 - q11
            if rem > 0.0:
                l1_outcomes.append((rem, None))

            for p_l1, t1 in l1_outcomes:
                w1 = pa * p_l1
                if t1 is None or t1 > horizon:
                    enum_strand += w1
                    continue
                for tr, ptr in zip(tr_vals, tr_probs, strict=True):
                    w_tr = w1 * ptr
                    t_tr = t1 + tr
                    if t_tr > horizon:
                        enum_strand += w_tr
                        continue
                    rem2 = 1.0
                    if t_tr <= c20:
                        for p_d, t2 in ((1.0 - r20, arr20), (r20, arr20 + d20_val)):
                            if t2 > horizon:
                                enum_strand += w_tr * rem2 * p_d
                            else:
                                enum_pmf[t2] += w_tr * rem2 * p_d
                        rem2 = 0.0
                    if rem2 > 0.0 and t_tr <= c21:
                        take2 = rem2 * q21
                        for p_d, t2 in ((1.0 - r21, arr21), (r21, arr21 + d21_val)):
                            if t2 > horizon:
                                enum_strand += w_tr * take2 * p_d
                            else:
                                enum_pmf[t2] += w_tr * take2 * p_d
                        rem2 *= 1.0 - q21
                    if rem2 > 0.0:
                        enum_strand += w_tr * rem2

        err = max(float(np.max(np.abs(p2 - enum_pmf))), abs(s2 - enum_strand))
        max_pmf_err = max(max_pmf_err, err)

    assert max_pmf_err < MASS_ATOL


def test_cas_04_ordered_monotonicity_and_overtaking_express_counterexample() -> None:
    """CAS-04: Ordered timetable preserves monotonicity; overtaking express legitimately raises p_on."""
    origin = datetime(2026, 12, 31, 0, 0, tzinfo=UTC)
    horizon = 120
    prior = np.asarray(DEFAULT_PRIOR, dtype=np.float64)

    def _svc(sid: str, cutoff: int, arr: int) -> Service:
        return Service(
            id=sid,
            check_in_cutoff=origin + timedelta(minutes=cutoff),
            boarding_close=origin + timedelta(minutes=cutoff + 5),
            scheduled_departure=origin + timedelta(minutes=cutoff + 10),
            scheduled_arrival=origin + timedelta(minutes=arr),
            seat_available_prob=1.0,
            fare_cny=Decimal("100.00"),
            supplement_cny=Decimal("0.00"),
            delay=_uniform_law({0: 1.0}),
        )

    # Part 1: Well-ordered timetable (arr1=50 < arr2=80), deadline=60
    ordered_leg = ScheduledLeg(id="m", mode="hsr", services=(_svc("s1", 20, 50), _svc("s2", 40, 80)))
    early_feed = ContinuousLeg(id="f", mode="metro", duration=_uniform_law({15: 1.0}))
    late_feed = ContinuousLeg(id="f", mode="metro", duration=_uniform_law({25: 1.0}))

    res_early = propagate_itinerary(
        legs=(early_feed, ordered_leg),
        origin_at=origin,
        horizon=horizon,
        base_prior=prior,
        posterior=prior,
        kappa=0.5,
    )
    res_late = propagate_itinerary(
        legs=(late_feed, ordered_leg),
        origin_at=origin,
        horizon=horizon,
        base_prior=prior,
        posterior=prior,
        kappa=0.5,
    )
    assert float(res_early.arrival_pmf[:61].sum()) == 1.0
    assert float(res_late.arrival_pmf[:61].sum()) == 0.0

    # Part 2: Overtaking express counterexample (slow arrives 66, later express arrives 49, deadline 50)
    overtake_leg = ScheduledLeg(
        id="m", mode="hsr", services=(_svc("slow", 10, 66), _svc("express", 20, 49))
    )
    catch_slow = ContinuousLeg(id="f", mode="metro", duration=_uniform_law({10: 1.0}))
    miss_slow = ContinuousLeg(id="f", mode="metro", duration=_uniform_law({15: 1.0}))

    res_slow = propagate_itinerary(
        legs=(catch_slow, overtake_leg),
        origin_at=origin,
        horizon=horizon,
        base_prior=prior,
        posterior=prior,
        kappa=0.5,
    )
    res_express = propagate_itinerary(
        legs=(miss_slow, overtake_leg),
        origin_at=origin,
        horizon=horizon,
        base_prior=prior,
        posterior=prior,
        kappa=0.5,
    )
    assert float(res_slow.arrival_pmf[:51].sum()) == 0.0
    assert float(res_express.arrival_pmf[:51].sum()) == 1.0
