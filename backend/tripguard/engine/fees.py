"""Exact integer-fen fee schedules: 12306 HSR refund/change, AIR_DEMO_V1, and hotel cliff."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from tripguard.contracts import Markup, ScheduledLeg, ScheduledMode, Trip
from tripguard.engine.pmf import from_minute, to_minute

FEN_PER_CNY = Decimal("100")
CENT_QUANT = Decimal("0.01")


def to_fen(amount: Decimal) -> int:
    """Convert a 2-decimal-place CNY Decimal to exact integer fen."""
    return int((amount * FEN_PER_CNY).to_integral_exact())


def from_fen(fen: int) -> Decimal:
    """Convert integer fen to exact 2-decimal-place CNY Decimal."""
    return (Decimal(fen) / FEN_PER_CNY).quantize(CENT_QUANT)


def fen_to_float(fen: int) -> float:
    """Convert integer fen to float64 CNY."""
    return fen / 100.0


def hsr_12306_refund_rate_bps(minutes_before: int) -> int | None:
    """12306 HSR refund tier rate in basis points (1% = 100 bps), or None if m <= 0."""
    if minutes_before <= 0:
        return None
    if minutes_before >= 11520:
        return 0
    if minutes_before >= 2880:
        return 500
    if minutes_before >= 1440:
        return 1000
    return 2000


def hsr_rail_fee_fen(fare_fen: int, rate_bps: int) -> int:
    """12306 refund rounding: 50-fen floor, 200-fen (¥2) min, capped at fare."""
    if rate_bps == 0 or fare_fen <= 0:
        return 0
    floored = 50 * ((fare_fen * rate_bps) // 500_000)
    return min(fare_fen, max(200, floored))


def hsr_pct_fee_fen(fare_fen: int, rate_bps: int) -> int:
    """12306 change percentage fee: 50-fen floor without ¥2 minimum."""
    if rate_bps == 0 or fare_fen <= 0:
        return 0
    return 50 * ((fare_fen * rate_bps) // 500_000)


def hsr_12306_refund_fee_fen(fare_fen: int, minutes_before: int) -> int | None:
    """Exact 12306 HSR refund fee in integer fen, or None if m <= 0."""
    bps = hsr_12306_refund_rate_bps(minutes_before)
    if bps is None:
        return None
    return hsr_rail_fee_fen(fare_fen, bps)


def hsr_12306_change_fee_fen(
    old_fare_fen: int,
    new_fare_fen: int,
    minutes_before: int,
    *,
    same_or_earlier_date: bool,
    allow_post_departure: bool = False,
) -> int | None:
    """Exact 12306 HSR change fee in integer fen (math_model.md §5.2.2)."""
    if minutes_before > 0:
        if minutes_before >= 2880 or same_or_earlier_date:
            change_bps = 0
        elif minutes_before >= 1440:
            change_bps = 500
        else:
            change_bps = 1500
        refund_bps = hsr_12306_refund_rate_bps(minutes_before)
        assert refund_bps is not None
    else:
        if not allow_post_departure:
            return None
        change_bps = 0 if same_or_earlier_date else 4000
        refund_bps = 2000

    base_change = hsr_pct_fee_fen(min(old_fare_fen, new_fare_fen), change_bps)
    diff_refund = hsr_rail_fee_fen(max(old_fare_fen - new_fare_fen, 0), refund_bps)
    return base_change + diff_refund


def air_demo_v1_rate_bps(minutes_before: int) -> int | None:
    """Illustrative domestic airline fee schedule AIR_DEMO_V1 in bps, or None if m <= 0."""
    if minutes_before <= 0:
        return None
    if minutes_before > 4320:
        return 500
    if minutes_before > 1440:
        return 1500
    if minutes_before > 240:
        return 3000
    if minutes_before > 120:
        return 5000
    return 8000


def air_demo_v1_fee_fen(fare_fen: int, minutes_before: int) -> int | None:
    """Exact half-up 1-fen rounding for AIR_DEMO_V1."""
    bps = air_demo_v1_rate_bps(minutes_before)
    if bps is None:
        return None
    if fare_fen <= 0:
        return 0
    return (fare_fen * bps + 5000) // 10_000


def refund_fee_fen(
    mode: ScheduledMode,
    fare_fen: int,
    minutes_before: int,
) -> int | None:
    """Pre-departure refund fee in integer fen for HSR or Flight."""
    if mode == "hsr":
        return hsr_12306_refund_fee_fen(fare_fen, minutes_before)
    return air_demo_v1_fee_fen(fare_fen, minutes_before)


def hotel_cancel_fee_fen(
    at_min: int,
    hotel_deadline_min: int,
    hotel_penalty_fen: int,
) -> int:
    """Exclusive hotel free-cancellation cliff: free for t < T_hotel, full penalty for t >= T_hotel."""
    return 0 if at_min < hotel_deadline_min else hotel_penalty_fen


def active_markup_fen(
    at_min: int,
    origin_at: datetime,
    markups: tuple[Markup, ...],
) -> int:
    """Step-replacement backup markup active at minute at_min (not cumulative)."""
    best_at: int | None = None
    best_fen = 0
    for m in markups:
        m_min = to_minute(m.at, origin_at)
        if m_min <= at_min and (best_at is None or m_min > best_at):
            best_at = m_min
            best_fen = to_fen(m.extra_cny)
    return best_fen


def ticket_scheduled_leg(trip: Trip) -> ScheduledLeg:
    """Return the primary ticketed ScheduledLeg referenced by trip.ticket_leg_id."""
    for leg in trip.legs:
        if leg.id == trip.ticket_leg_id and isinstance(leg, ScheduledLeg):
            return leg
    raise ValueError(f"ticket_leg_id '{trip.ticket_leg_id}' not found")


def rebook_fee_and_delta_fen(
    trip: Trip,
    at_min: int,
) -> tuple[int, int] | None:
    """Compute (rebook_fee_fen, fare_delta_fen) at minute at_min, or None if unavailable."""
    if trip.rebook is None:
        return None
    orig_leg = ticket_scheduled_leg(trip)
    orig_svc = orig_leg.services[0]
    new_leg = trip.rebook.line
    new_svc = new_leg.services[0]

    d0_min = to_minute(orig_svc.scheduled_departure, trip.origin_at)
    minutes_before = d0_min - at_min
    if minutes_before <= 0:
        return None

    orig_fare_fen = to_fen(orig_svc.fare_cny)
    markup_fen = active_markup_fen(at_min, trip.origin_at, trip.rebook.markups)
    new_base_fare_fen = to_fen(new_svc.fare_cny)
    fare_delta_fen = (new_base_fare_fen - orig_fare_fen) + markup_fen

    if orig_leg.mode == "hsr" and new_leg.mode == "hsr":
        tz = ZoneInfo(trip.timezone)
        old_date = orig_svc.scheduled_departure.astimezone(tz).date()
        new_date = new_svc.scheduled_departure.astimezone(tz).date()
        fee = hsr_12306_change_fee_fen(
            orig_fare_fen,
            new_base_fare_fen,
            minutes_before,
            same_or_earlier_date=(new_date <= old_date),
            allow_post_departure=False,
        )
        if fee is None:
            return None
        return fee, fare_delta_fen

    if orig_leg.mode == "flight" and new_leg.mode == "flight":
        fee = air_demo_v1_fee_fen(orig_fare_fen, minutes_before)
        if fee is None:
            return None
        return fee, fare_delta_fen

    # Cross-mode rebook (e.g., flight -> HSR): refund original + buy replacement
    fee = refund_fee_fen(orig_leg.mode, orig_fare_fen, minutes_before)
    if fee is None:
        return None
    return fee, fare_delta_fen


def fee_cliff_boundary_minutes(trip: Trip) -> set[int]:
    """Return all schedule/markup/hotel/lock/cutoff boundary minutes in [now, d0]."""
    orig_leg = ticket_scheduled_leg(trip)
    d0 = to_minute(orig_leg.services[0].scheduled_departure, trip.origin_at)
    boundaries: set[int] = {
        d0,
        to_minute(trip.lock_at, trip.origin_at),
        to_minute(trip.terms.hotel_free_cancel_deadline, trip.origin_at),
    }

    if orig_leg.mode == "hsr":
        # Refund and change thresholds: 8d, 48h, 24h, departure
        for offset in (11520, 2880, 1440, 0):
            boundaries.add(d0 - offset)
            boundaries.add(d0 - offset + 1)
    else:
        # AIR_DEMO_V1 thresholds: >4320, >1440, >240, >120, >0
        for offset in (4320, 1440, 240, 120, 0):
            boundaries.add(d0 - offset)

    if trip.rebook is not None:
        for m in trip.rebook.markups:
            boundaries.add(to_minute(m.at, trip.origin_at))
        for svc in trip.rebook.line.services:
            boundaries.add(
                min(
                    to_minute(svc.check_in_cutoff, trip.origin_at),
                    to_minute(svc.boarding_close, trip.origin_at),
                )
            )

    for leg in trip.legs:
        if hasattr(leg, "start_after") and leg.start_after is not None:
            boundaries.add(to_minute(leg.start_after, trip.origin_at))
        if isinstance(leg, ScheduledLeg):
            for svc in leg.services:
                boundaries.add(
                    min(
                        to_minute(svc.check_in_cutoff, trip.origin_at),
                        to_minute(svc.boarding_close, trip.origin_at),
                    )
                )

    return boundaries


def curve_schedule_fees(
    trip: Trip,
    at_min: int,
) -> tuple[Decimal | None, Decimal | None, Decimal]:
    """Return (fee_cny, fare_delta_cny, hotel_cancel_fee_cny) for CurvePoint at at_min."""
    orig_leg = ticket_scheduled_leg(trip)
    orig_svc = orig_leg.services[0]
    d0 = to_minute(orig_svc.scheduled_departure, trip.origin_at)
    hotel_deadline = to_minute(trip.terms.hotel_free_cancel_deadline, trip.origin_at)
    hotel_fee = from_fen(
        hotel_cancel_fee_fen(at_min, hotel_deadline, to_fen(trip.terms.hotel_penalty_cny))
    )

    if trip.rebook is not None:
        rebook_info = rebook_fee_and_delta_fen(trip, at_min)
        if rebook_info is None:
            return None, None, hotel_fee
        fee_fen, delta_fen = rebook_info
        return from_fen(fee_fen), from_fen(delta_fen), hotel_fee

    ref_fen = refund_fee_fen(orig_leg.mode, to_fen(orig_svc.fare_cny), d0 - at_min)
    if ref_fen is None:
        return None, None, hotel_fee
    return from_fen(ref_fen), None, hotel_fee


def minute_to_utc(minute: int, trip: Trip) -> datetime:
    """Helper converting a minute index back to UTC timestamp."""
    return from_minute(minute, trip.origin_at)
