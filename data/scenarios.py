"""Four canonical Golden Demo Cases (immutable builders locked to docs/math_model.md §7)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from tripguard.contracts import (
    ContinuousLeg,
    FeederOption,
    Law,
    Markup,
    MassPoint,
    RebookOption,
    RegimeVector,
    ScenarioId,
    ScenarioResponse,
    ScenarioSummary,
    ScheduledLeg,
    ScheduledMode,
    Service,
    Signal,
    SignalEvent,
    Terms,
    Trip,
)

SHANGHAI_TZ = "Asia/Shanghai"
DEFAULT_PRIOR: RegimeVector = (0.50, 0.25, 0.13, 0.08, 0.04)
HORIZON_MINUTES = 720

# Full-strength conditional event probability tables B(a, b; r) from docs/math_model.md §7.2
PROB_TABLES: dict[str, RegimeVector] = {
    "RAIL": (0.008, 0.015, 0.025, 0.060, 0.110),
    "TAXI": (0.020, 0.040, 0.080, 0.180, 0.350),
    "AIR": (0.010, 0.050, 0.270, 0.900, 0.995),
    "DISRUPTED": (0.005, 0.040, 0.360, 0.950, 1.000),
    "A_SIGNAL": (0.003, 0.025, 0.420, 0.970, 0.990),
    "B_OBS22": (0.002, 0.008, 0.040, 0.780, 0.960),
    "C_OBS18": (0.130, 0.200, 0.300, 0.400, 0.500),
    "D_OBS55": (0.001, 0.005, 0.020, 0.550, 0.920),
    "D_TRANSFER": (0.480, 0.690, 0.800, 0.980, 0.995),
}

SCENARIO_IDS: tuple[ScenarioId, ...] = (
    "case_a_fee_cliff_window",
    "case_b_correlated_hub_flip",
    "case_c_feeder_rescue",
    "case_d_stranding_min_loss",
)


@dataclass(frozen=True)
class GoldenExpected:
    recommendation: str
    decision_cliff_offset: int
    expected_loss_cny: float
    on_time_prob: float
    strand_prob: float
    abort_prob: float


GOLDEN_EXPECTED: dict[ScenarioId, GoldenExpected] = {
    "case_a_fee_cliff_window": GoldenExpected(
        recommendation="HOLD_UNTIL_CLIFF",
        decision_cliff_offset=89,
        expected_loss_cny=159.174138,
        on_time_prob=0.88563687,
        strand_prob=0.00738405,
        abort_prob=0.0,
    ),
    "case_b_correlated_hub_flip": GoldenExpected(
        recommendation="REBOOK_NOW",
        decision_cliff_offset=14,
        expected_loss_cny=596.925030,
        on_time_prob=0.79422914,
        strand_prob=0.0,
        abort_prob=0.0,
    ),
    "case_c_feeder_rescue": GoldenExpected(
        recommendation="SWITCH_FEEDER",
        decision_cliff_offset=0,
        expected_loss_cny=173.244017,
        on_time_prob=0.92661915,
        strand_prob=0.02490266,
        abort_prob=0.0,
    ),
    "case_d_stranding_min_loss": GoldenExpected(
        recommendation="ABORT_MIN_LOSS",
        decision_cliff_offset=9,
        expected_loss_cny=1005.000000,
        on_time_prob=0.0,
        strand_prob=0.0,
        abort_prob=1.0,
    ),
}


def _shanghai_origin(hour: int, minute: int = 0) -> datetime:
    local = datetime(2026, 12, 31, hour, minute, 0, tzinfo=ZoneInfo(SHANGHAI_TZ))
    return local.astimezone(UTC)


def _at(origin: datetime, minutes: int) -> datetime:
    return origin + timedelta(minutes=minutes)


def _bernoulli_law(low: int, high: int, table_id: str) -> Law:
    r = PROB_TABLES[table_id]
    p_low: RegimeVector = (1.0 - r[0], 1.0 - r[1], 1.0 - r[2], 1.0 - r[3], 1.0 - r[4])
    return (MassPoint(value=low, p=p_low), MassPoint(value=high, p=r))


def _fixed_law(value: int) -> Law:
    return (MassPoint(value=value, p=(1.0, 1.0, 1.0, 1.0, 1.0)),)


def _independent_law(dist: dict[int, float]) -> Law:
    return tuple(
        MassPoint(value=k, p=(v, v, v, v, v)) for k, v in sorted(dist.items(), key=lambda kv: kv[0])
    )


def _make_service(
    *,
    service_id: str,
    mode: ScheduledMode,
    origin: datetime,
    cutoff_min: int,
    arrival_min: int,
    seat_prob: float,
    fare_cny: int,
    supplement_cny: int,
    delay: Law,
) -> Service:
    dep_offset = 15 if mode == "hsr" else 40
    dep_min = cutoff_min + dep_offset
    return Service(
        id=service_id,
        check_in_cutoff=_at(origin, cutoff_min),
        boarding_close=_at(origin, dep_min - 5),
        scheduled_departure=_at(origin, dep_min),
        scheduled_arrival=_at(origin, arrival_min),
        seat_available_prob=seat_prob,
        fare_cny=Decimal(f"{fare_cny}.00"),
        supplement_cny=Decimal(f"{supplement_cny}.00"),
        delay=delay,
    )


def build_case_a() -> ScenarioResponse:
    """Case A: Fee-Cliff Optimal Waiting Window (HOLD_UNTIL_CLIFF at 07:29)."""
    origin = _shanghai_origin(6, 0)
    trip = Trip(
        timezone=SHANGHAI_TZ,
        origin_at=origin,
        now=origin,
        horizon_at=_at(origin, HORIZON_MINUTES),
        kappa=0.94,
        prior=DEFAULT_PRIOR,
        legs=(
            ContinuousLeg(
                id="feeder",
                mode="metro",
                duration=_independent_law({5: 0.80, 9: 0.17, 14: 0.03}),
                start_after=_at(origin, 181),
            ),
            ContinuousLeg(
                id="security",
                mode="security",
                duration=_fixed_law(4),
            ),
            ScheduledLeg(
                id="main",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="a_hsr_primary",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=195,
                        arrival_min=465,
                        seat_prob=1.0,
                        fare_cny=600,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 85, "DISRUPTED"),
                    ),
                    _make_service(
                        service_id="a_hsr_fallback",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=245,
                        arrival_min=550,
                        seat_prob=0.70,
                        fare_cny=690,
                        supplement_cny=90,
                        delay=_bernoulli_law(0, 30, "RAIL"),
                    ),
                ),
            ),
            ContinuousLeg(
                id="connector",
                mode="taxi",
                duration=_bernoulli_law(20, 38, "TAXI"),
            ),
        ),
        ticket_leg_id="main",
        lock_at=_at(origin, 181),
        terms=Terms(
            hard_meeting_deadline=_at(origin, 525),
            hotel_free_cancel_deadline=_at(origin, 155),
            late_cny=Decimal("1050.00"),
            strand_meeting_cny=Decimal("1050.00"),
            overnight_cny=Decimal("600.00"),
            hotel_penalty_cny=Decimal("480.00"),
            replacement_cny=Decimal("330.00"),
            abort_meeting_cny=Decimal("1050.00"),
        ),
        signals=(
            Signal(
                id="warn",
                at=_at(origin, 89),
                law=_bernoulli_law(0, 1, "A_SIGNAL"),
            ),
        ),
        observations=(),
        rebook=RebookOption(
            line=ScheduledLeg(
                id="main_rebook",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="a_hsr_rebook",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=225,
                        arrival_min=490,
                        seat_prob=1.0,
                        fare_cny=740,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 48, "RAIL"),
                    ),
                ),
            ),
            markups=(
                Markup(at=_at(origin, 90), extra_cny=Decimal("200.00")),
                Markup(at=_at(origin, 180), extra_cny=Decimal("380.00")),
            ),
        ),
        switch=None,
    )
    return ScenarioResponse(
        scenario_id="case_a_fee_cliff_window",
        title="Case A · Fee-Cliff Optimal Waiting Window",
        description=(
            "Wait until 07:29 (+89m) for the upstream rail weather warning right before the "
            "07:30 (+90m) +¥200 backup fare cliff; strictly beats both static Hold and Panic Rebook."
        ),
        trip=trip,
    )


def build_case_b() -> ScenarioResponse:
    """Case B: Correlated Hub Spillover Flip (REBOOK_NOW before 09:15 80% airline cliff)."""
    origin = _shanghai_origin(9, 0)
    trip = Trip(
        timezone=SHANGHAI_TZ,
        origin_at=origin,
        now=origin,
        horizon_at=_at(origin, HORIZON_MINUTES),
        kappa=0.78,
        prior=DEFAULT_PRIOR,
        legs=(
            ContinuousLeg(
                id="feeder",
                mode="metro",
                duration=_independent_law({30: 0.78, 54: 0.20, 69: 0.02}),
                start_after=_at(origin, 20),
            ),
            ContinuousLeg(
                id="security",
                mode="security",
                duration=_fixed_law(12),
            ),
            ScheduledLeg(
                id="main",
                mode="flight",
                services=(
                    _make_service(
                        service_id="b_flt_primary",
                        mode="flight",
                        origin=origin,
                        cutoff_min=95,
                        arrival_min=235,
                        seat_prob=1.0,
                        fare_cny=800,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 150, "AIR"),
                    ),
                    _make_service(
                        service_id="b_flt_fallback",
                        mode="flight",
                        origin=origin,
                        cutoff_min=145,
                        arrival_min=390,
                        seat_prob=0.62,
                        fare_cny=910,
                        supplement_cny=110,
                        delay=_bernoulli_law(0, 120, "AIR"),
                    ),
                ),
            ),
            ContinuousLeg(
                id="connector",
                mode="taxi",
                duration=_bernoulli_law(20, 45, "TAXI"),
            ),
        ),
        ticket_leg_id="main",
        lock_at=_at(origin, 20),
        terms=Terms(
            hard_meeting_deadline=_at(origin, 370),
            hotel_free_cancel_deadline=_at(origin, 18),
            late_cny=Decimal("1200.00"),
            strand_meeting_cny=Decimal("1200.00"),
            overnight_cny=Decimal("650.00"),
            hotel_penalty_cny=Decimal("360.00"),
            replacement_cny=Decimal("310.00"),
            abort_meeting_cny=Decimal("1200.00"),
        ),
        signals=(
            Signal(
                id="hub_obs22",
                at=origin,
                law=_bernoulli_law(0, 1, "B_OBS22"),
            ),
        ),
        observations=(
            SignalEvent(
                id="obs_b_hub22",
                at=origin,
                signal_id="hub_obs22",
                value=1,
            ),
        ),
        rebook=RebookOption(
            line=ScheduledLeg(
                id="main_rebook",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="b_hsr_rebook",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=130,
                        arrival_min=330,
                        seat_prob=1.0,
                        fare_cny=750,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 50, "RAIL"),
                    ),
                ),
            ),
            markups=(),
        ),
        switch=None,
    )
    return ScenarioResponse(
        scenario_id="case_b_correlated_hub_flip",
        title="Case B · Correlated Hub Spillover Flip",
        description=(
            "A +22m hub airspace congestion signal spikes severe+extreme posterior from 12.0% to "
            "74.77%, flipping an independent Hold into an urgent Flight→HSR Rebook before 09:14."
        ),
        trip=trip,
    )


def build_case_c() -> ScenarioResponse:
    """Case C: Feeder Mode Rescue (SWITCH_FEEDER taxi rescue beats metro Hold & HSR Rebook)."""
    origin = _shanghai_origin(8, 0)
    trip = Trip(
        timezone=SHANGHAI_TZ,
        origin_at=origin,
        now=origin,
        horizon_at=_at(origin, HORIZON_MINUTES),
        kappa=0.60,
        prior=DEFAULT_PRIOR,
        legs=(
            ContinuousLeg(
                id="feeder",
                mode="metro",
                duration=_independent_law({32: 0.22, 40: 0.60, 63: 0.18}),
                start_after=_at(origin, 1),
            ),
            ContinuousLeg(
                id="security",
                mode="security",
                duration=_fixed_law(10),
            ),
            ScheduledLeg(
                id="main",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="c_hsr_primary",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=65,
                        arrival_min=195,
                        seat_prob=1.0,
                        fare_cny=600,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 36, "RAIL"),
                    ),
                    _make_service(
                        service_id="c_hsr_fallback",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=115,
                        arrival_min=275,
                        seat_prob=0.65,
                        fare_cny=700,
                        supplement_cny=100,
                        delay=_bernoulli_law(0, 30, "RAIL"),
                    ),
                ),
            ),
            ContinuousLeg(
                id="connector",
                mode="taxi",
                duration=_bernoulli_law(18, 31, "TAXI"),
            ),
        ),
        ticket_leg_id="main",
        lock_at=_at(origin, 1),
        terms=Terms(
            hard_meeting_deadline=_at(origin, 258),
            hotel_free_cancel_deadline=_at(origin, 45),
            late_cny=Decimal("920.00"),
            strand_meeting_cny=Decimal("920.00"),
            overnight_cny=Decimal("500.00"),
            hotel_penalty_cny=Decimal("350.00"),
            replacement_cny=Decimal("270.00"),
            abort_meeting_cny=Decimal("920.00"),
        ),
        signals=(
            Signal(
                id="metro_obs18",
                at=origin,
                law=_bernoulli_law(0, 18, "C_OBS18"),
                add_to_leg_id="feeder",
            ),
        ),
        observations=(
            SignalEvent(
                id="obs_c_metro18",
                at=origin,
                signal_id="metro_obs18",
                value=18,
            ),
        ),
        rebook=RebookOption(
            line=ScheduledLeg(
                id="main_rebook",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="c_hsr_rebook",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=95,
                        arrival_min=225,
                        seat_prob=1.0,
                        fare_cny=840,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 36, "RAIL"),
                    ),
                ),
            ),
            markups=(),
        ),
        switch=FeederOption(
            leg_id="feeder",
            run=ContinuousLeg(
                id="feeder_taxi",
                mode="taxi",
                duration=_bernoulli_law(33, 61, "TAXI"),
                start_after=_at(origin, 1),
            ),
            extra_cny=Decimal("65.00"),
        ),
    )
    return ScenarioResponse(
        scenario_id="case_c_feeder_rescue",
        title="Case C · Feeder Mode Rescue (Taxi vs Metro)",
        description=(
            "A +18m metro fault puts the primary HSR cutoff in jeopardy; a ¥65 taxi switch lifts "
            "on-time probability by +70.72 pp (21.94% → 92.66%) before the 08:00 lock cliff."
        ),
        trip=trip,
    )


def build_case_d() -> ScenarioResponse:
    """Case D: Late-Night Stranding Min-Loss Abort (ABORT_MIN_LOSS before 21:09 hotel cliff)."""
    origin = _shanghai_origin(21, 0)
    trip = Trip(
        timezone=SHANGHAI_TZ,
        origin_at=origin,
        now=origin,
        horizon_at=_at(origin, HORIZON_MINUTES),
        kappa=0.95,
        prior=DEFAULT_PRIOR,
        legs=(
            ContinuousLeg(
                id="feeder",
                mode="transfer",
                duration=_bernoulli_law(21, 46, "D_TRANSFER"),
                start_after=_at(origin, 12),
            ),
            ContinuousLeg(
                id="security",
                mode="security",
                duration=_fixed_law(6),
            ),
            ScheduledLeg(
                id="main",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="d_hsr_primary",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=40,
                        arrival_min=178,
                        seat_prob=1.0,
                        fare_cny=525,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 70, "DISRUPTED"),
                    ),
                    _make_service(
                        service_id="d_hsr_fallback",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=52,
                        arrival_min=202,
                        seat_prob=0.45,
                        fare_cny=585,
                        supplement_cny=60,
                        delay=_bernoulli_law(0, 60, "DISRUPTED"),
                    ),
                ),
            ),
            ContinuousLeg(
                id="connector",
                mode="taxi",
                duration=_bernoulli_law(14, 36, "TAXI"),
            ),
        ),
        ticket_leg_id="main",
        lock_at=_at(origin, 12),
        terms=Terms(
            hard_meeting_deadline=_at(origin, 204),
            hotel_free_cancel_deadline=_at(origin, 10),
            late_cny=Decimal("900.00"),
            strand_meeting_cny=Decimal("900.00"),
            overnight_cny=Decimal("600.00"),
            hotel_penalty_cny=Decimal("680.00"),
            replacement_cny=Decimal("300.00"),
            abort_meeting_cny=Decimal("900.00"),
        ),
        signals=(
            Signal(
                id="storm_obs55",
                at=origin,
                law=_bernoulli_law(0, 1, "D_OBS55"),
            ),
        ),
        observations=(
            SignalEvent(
                id="obs_d_storm55",
                at=origin,
                signal_id="storm_obs55",
                value=1,
            ),
        ),
        rebook=RebookOption(
            line=ScheduledLeg(
                id="main_rebook",
                mode="hsr",
                services=(
                    _make_service(
                        service_id="d_hsr_rebook",
                        mode="hsr",
                        origin=origin,
                        cutoff_min=55,
                        arrival_min=207,
                        seat_prob=1.0,
                        fare_cny=615,
                        supplement_cny=0,
                        delay=_bernoulli_law(0, 40, "DISRUPTED"),
                    ),
                ),
            ),
            markups=(),
        ),
        switch=None,
    )
    return ScenarioResponse(
        scenario_id="case_d_stranding_min_loss",
        title="Case D · Late-Night Stranding Min-Loss Abort",
        description=(
            "Severe storm makes the last HSR connection nearly hopeless; intentional abort before "
            "21:09 salvages ¥680 hotel + ¥420 HSR refund (¥1,100), cutting expected loss by ¥1,567."
        ),
        trip=trip,
    )


_BUILDERS = {
    "case_a_fee_cliff_window": build_case_a,
    "case_b_correlated_hub_flip": build_case_b,
    "case_c_feeder_rescue": build_case_c,
    "case_d_stranding_min_loss": build_case_d,
}

_SUBTITLES: dict[ScenarioId, str] = {
    "case_a_fee_cliff_window": "HOLD_UNTIL_CLIFF · 07:29 (+89m) · Save ¥67.88 vs Hold",
    "case_b_correlated_hub_flip": "REBOOK_NOW · Flight→HSR before 09:14 · Severe+Extreme 74.77%",
    "case_c_feeder_rescue": "SWITCH_FEEDER · ¥65 Taxi Rescue · +70.72 pp On-Time Lift",
    "case_d_stranding_min_loss": "ABORT_MIN_LOSS · Salvage ¥1,100 before 21:09 Hotel Cliff",
}


def build_all_scenarios() -> dict[ScenarioId, ScenarioResponse]:
    """Build fresh immutable ScenarioResponse objects for all 4 Golden Cases."""
    return {sid: builder() for sid, builder in _BUILDERS.items()}


def get_scenario_definition(scenario_id: ScenarioId) -> ScenarioResponse:
    """Build a fresh immutable ScenarioResponse for one canonical Golden Case."""
    return _BUILDERS[scenario_id]()


def list_scenario_summaries() -> tuple[ScenarioSummary, ...]:
    """Return ordered summaries of all 4 canonical Golden Cases."""
    out: list[ScenarioSummary] = []
    for sid in SCENARIO_IDS:
        resp = _BUILDERS[sid]()
        out.append(
            ScenarioSummary(
                scenario_id=resp.scenario_id,
                title=resp.title,
                subtitle=_SUBTITLES[sid],
                timezone=resp.trip.timezone,
                now=resp.trip.now,
            )
        )
    return tuple(out)
