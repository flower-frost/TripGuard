"""Exact single-counting financial loss accounting, physical signal integration & StrategyResult."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from tripguard.contracts import (
    MAX_SIGNAL_TREE_LEAVES,
    Action,
    Leg,
    LegOutcome,
    LossBreakdown,
    Metrics,
    ServiceOutcome,
    Signal,
    Strategy,
    StrategyResult,
    Trip,
)
from tripguard.engine.bayes import bayes_update, coupled_law_sparse
from tripguard.engine.cascade import CascadeResult, propagate_itinerary
from tripguard.engine.fees import (
    fen_to_float,
    hotel_cancel_fee_fen,
    rebook_fee_and_delta_fen,
    refund_fee_fen,
    ticket_scheduled_leg,
    to_fen,
)
from tripguard.engine.observations import CompiledObservations
from tripguard.engine.pmf import (
    ActionUnavailableEngineError,
    InvariantViolationEngineError,
    ModelTooLargeEngineError,
    clamp_prob,
    pmf_to_arrival_points,
    to_minute,
)

LOSS_SUM_ATOL_CNY = 1e-9


@dataclass(frozen=True)
class SignalSpec:
    """Future unobserved signal compiled to coupled likelihood table."""

    signal_id: str
    at_min: int
    add_to_leg_id: str | None
    values: np.ndarray  # shape (M,)
    coupled: np.ndarray  # shape (5, M)


@dataclass(frozen=True)
class RawLegDiag:
    """Intermediate per-leg arrival/stranding/service diagnostics for exact mixture aggregation."""

    leg_id: str
    pmf: np.ndarray  # shape (horizon + 1,)
    stranded: float
    overflow: float
    services: tuple[tuple[str, float, float], ...]  # (service_id, boarded_prob, supplement_cny)


@dataclass(frozen=True)
class RegimeVariantCache:
    """Pre-propagated 5-regime arrival outcomes for a fixed additive-delay & activation state."""

    regime_on_time: np.ndarray  # shape (5,)
    regime_late: np.ndarray  # shape (5,)
    regime_strand: np.ndarray  # shape (5,)
    regime_overflow: np.ndarray  # shape (5,)
    regime_supplement: np.ndarray  # shape (5,)
    cascade_template: CascadeResult


@dataclass(frozen=True)
class ActionOutcome:
    """Complete evaluation of a static commitment action at a given posterior and minute."""

    action: Action
    metrics: Metrics
    breakdown: LossBreakdown


@dataclass(frozen=True)
class IntegratedActionOutcome:
    """Static commitment integrated over any unresolved future physical (add_to_leg_id) signals."""

    action: Action
    metrics: Metrics
    breakdown: LossBreakdown
    arrival_pmf: np.ndarray
    raw_legs: tuple[RawLegDiag, ...]


def delays_key(delays: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((k, v) for k, v in delays.items() if v != 0))


def _replace_leg(legs: tuple[Leg, ...], target_id: str, replacement: Leg) -> tuple[Leg, ...]:
    return tuple(replacement if leg.id == target_id else leg for leg in legs)


def extract_future_signals(
    trip: Trip,
    compiled: CompiledObservations,
    *,
    kappa: float,
) -> tuple[SignalSpec, ...]:
    """Extract unobserved signals scheduled in (now, d0] in deterministic chronological order."""
    now_min = to_minute(trip.now, trip.origin_at)
    orig_leg = ticket_scheduled_leg(trip)
    d0_min = to_minute(orig_leg.services[0].scheduled_departure, trip.origin_at)

    future: list[tuple[int, int, Signal]] = []
    for idx, sig in enumerate(trip.signals):
        if sig.id in compiled.observed_signal_ids:
            continue
        sig_min = to_minute(sig.at, trip.origin_at)
        if now_min < sig_min <= d0_min:
            future.append((sig_min, idx, sig))
    future.sort(key=lambda item: (item[0], item[1]))

    specs: list[SignalSpec] = []
    for sig_min, _, sig in future:
        values, coupled = coupled_law_sparse(sig.law, compiled.base_prior, kappa)
        specs.append(
            SignalSpec(
                signal_id=sig.id,
                at_min=sig_min,
                add_to_leg_id=sig.add_to_leg_id,
                values=values,
                coupled=coupled,
            )
        )
    return tuple(specs)


def validate_signal_tree_size(
    future_signals: tuple[SignalSpec, ...],
    root_posterior: np.ndarray,
) -> None:
    """Reject trees with > 4,096 mathematically positive leaves (p_y > 0.0) on all request paths."""
    if not future_signals:
        return

    active_posteriors: list[np.ndarray] = [root_posterior]
    for sig in future_signals:
        next_posteriors: list[np.ndarray] = []
        for post in active_posteriors:
            pred = post @ sig.coupled
            for m_idx in range(len(sig.values)):
                if float(pred[m_idx]) > 0.0:
                    next_post = bayes_update(post, [sig.coupled[:, m_idx]])
                    next_posteriors.append(next_post)
                    if len(next_posteriors) > MAX_SIGNAL_TREE_LEAVES:
                        raise ModelTooLargeEngineError(
                            f"Future signal tree exceeds {MAX_SIGNAL_TREE_LEAVES} positive leaves"
                        )
        active_posteriors = next_posteriors


def mix_metrics(weighted: list[tuple[float, Metrics]]) -> Metrics:
    exp_loss = sum(w * m.expected_loss_cny for w, m in weighted)
    exp_cash = sum(w * m.expected_cash_loss_cny for w, m in weighted)
    p_on = clamp_prob(sum(w * m.on_time_prob for w, m in weighted))
    p_late = clamp_prob(sum(w * m.late_prob for w, m in weighted))
    p_strand = clamp_prob(sum(w * m.strand_prob for w, m in weighted))
    p_abort = clamp_prob(sum(w * m.abort_prob for w, m in weighted))
    p_ov = clamp_prob(sum(w * m.horizon_overflow_prob for w, m in weighted))
    return Metrics(
        expected_loss_cny=exp_loss,
        expected_cash_loss_cny=exp_cash,
        on_time_prob=p_on,
        late_prob=p_late,
        strand_prob=p_strand,
        abort_prob=p_abort,
        horizon_overflow_prob=p_ov,
    )


def mix_breakdowns(weighted: list[tuple[float, LossBreakdown]]) -> LossBreakdown:
    return LossBreakdown(
        fee_cny=sum(w * b.fee_cny for w, b in weighted),
        fare_delta_cny=sum(w * b.fare_delta_cny for w, b in weighted),
        feeder_cny=sum(w * b.feeder_cny for w, b in weighted),
        fallback_cny=sum(w * b.fallback_cny for w, b in weighted),
        meeting_cny=sum(w * b.meeting_cny for w, b in weighted),
        overnight_cny=sum(w * b.overnight_cny for w, b in weighted),
        hotel_cny=sum(w * b.hotel_cny for w, b in weighted),
        wasted_ticket_cny=sum(w * b.wasted_ticket_cny for w, b in weighted),
        replacement_cny=sum(w * b.replacement_cny for w, b in weighted),
    )


def mix_pmfs(weighted: list[tuple[float, np.ndarray]], horizon: int) -> np.ndarray:
    out = np.zeros(horizon + 1, dtype=np.float64)
    for w, pmf in weighted:
        out += w * pmf
    return out


def extract_leg_diags(cascade: CascadeResult, posterior: np.ndarray) -> tuple[RawLegDiag, ...]:
    """Extract exact posterior-mixed per-leg diagnostics from a 5-regime CascadeResult."""
    diags: list[RawLegDiag] = []
    for idx, leg_id in enumerate(cascade.leg_ids):
        l_pmf = posterior @ cascade.leg_regime_pmfs[idx]
        l_strand = float(posterior @ cascade.leg_regime_stranded[idx])
        l_ov = float(posterior @ cascade.leg_regime_overflow[idx])
        svcs: list[tuple[str, float, float]] = []
        for j, s_id in enumerate(cascade.leg_svc_ids[idx]):
            b_prob = float(posterior @ cascade.leg_regime_svc_masses[idx][j])
            svcs.append((s_id, b_prob, b_prob * cascade.leg_svc_supps[idx][j]))
        diags.append(
            RawLegDiag(
                leg_id=leg_id,
                pmf=l_pmf,
                stranded=l_strand,
                overflow=l_ov,
                services=tuple(svcs),
            )
        )
    return tuple(diags)


def mix_leg_diags(
    weighted: list[tuple[float, tuple[RawLegDiag, ...]]],
    horizon: int,
) -> tuple[RawLegDiag, ...]:
    """Branch-weighted aggregation of per-leg diagnostics preserving alternate service identities."""
    non_empty = [(w, legs) for w, legs in weighted if legs]
    if not non_empty:
        return ()

    num_slots = len(non_empty[0][1])
    if any(len(legs) != num_slots for _, legs in non_empty):
        return ()

    mixed: list[RawLegDiag] = []
    for idx in range(num_slots):
        slot_id = non_empty[0][1][idx].leg_id
        pmf_acc = np.zeros(horizon + 1, dtype=np.float64)
        strand_acc = 0.0
        ov_acc = 0.0
        svc_order: list[str] = []
        svc_prob: dict[str, float] = {}
        svc_supp: dict[str, float] = {}

        for w, legs in non_empty:
            d = legs[idx]
            pmf_acc += w * d.pmf
            strand_acc += w * d.stranded
            ov_acc += w * d.overflow
            for s_id, b_prob, s_cny in d.services:
                if s_id not in svc_prob:
                    svc_order.append(s_id)
                    svc_prob[s_id] = 0.0
                    svc_supp[s_id] = 0.0
                svc_prob[s_id] += w * b_prob
                svc_supp[s_id] += w * s_cny

        mixed.append(
            RawLegDiag(
                leg_id=slot_id,
                pmf=pmf_acc,
                stranded=strand_acc,
                overflow=ov_acc,
                services=tuple((s_id, svc_prob[s_id], svc_supp[s_id]) for s_id in svc_order),
            )
        )
    return tuple(mixed)


def raw_legs_to_dto(raw_legs: tuple[RawLegDiag, ...], origin_at: datetime) -> tuple[LegOutcome, ...]:
    """Serialize RawLegDiag tuples into frozen LegOutcome DTOs."""
    return tuple(
        LegOutcome(
            leg_id=d.leg_id,
            arrival_pmf=pmf_to_arrival_points(d.pmf, origin_at),
            strand_prob=clamp_prob(d.stranded),
            horizon_overflow_prob=clamp_prob(d.overflow),
            services=tuple(
                ServiceOutcome(
                    service_id=s_id,
                    boarded_prob=clamp_prob(b_prob),
                    supplement_cny=float(s_cny),
                )
                for s_id, b_prob, s_cny in d.services
            ),
        )
        for d in raw_legs
    )


def precompute_variant(
    trip: Trip,
    compiled: CompiledObservations,
    *,
    legs: tuple[Leg, ...],
    additive_delays: dict[str, int],
    kappa: float,
    leg_min_starts: dict[int, int] | None = None,
) -> RegimeVariantCache:
    """Propagate a leg sequence across all 5 regimes once for fast posterior dot-products."""
    horizon = to_minute(trip.horizon_at, trip.origin_at)
    meet_min = to_minute(trip.terms.hard_meeting_deadline, trip.origin_at)
    cascade = propagate_itinerary(
        legs=legs,
        origin_at=trip.origin_at,
        horizon=horizon,
        base_prior=compiled.base_prior,
        posterior=compiled.posterior,
        kappa=kappa,
        start_min=0,
        leg_additive_delays=additive_delays,
        leg_overrides=compiled.leg_overrides,
        service_delay_overrides=compiled.service_delay_overrides,
        leg_min_starts=leg_min_starts,
    )

    cutoff_idx = max(0, min(meet_min + 1, horizon + 1))
    regime_on_time = cascade.regime_pmfs[:, :cutoff_idx].sum(axis=1)
    regime_strand = cascade.regime_stranded
    regime_late = np.maximum(0.0, 1.0 - regime_on_time - regime_strand)
    return RegimeVariantCache(
        regime_on_time=regime_on_time,
        regime_late=regime_late,
        regime_strand=regime_strand,
        regime_overflow=cascade.regime_overflow,
        regime_supplement=cascade.regime_supplements,
        cascade_template=cascade,
    )


class VariantPool:
    """Memoized pool of 5-regime cascades keyed by (additive_delays, activation_min)."""

    def __init__(self, trip: Trip, compiled: CompiledObservations, *, kappa: float) -> None:
        self._trip = trip
        self._compiled = compiled
        self._kappa = kappa
        self._base: dict[tuple[tuple[str, int], ...], RegimeVariantCache] = {}
        self._rebook: dict[tuple[tuple[tuple[str, int], ...], int], RegimeVariantCache] = {}
        self._feeder: dict[tuple[tuple[tuple[str, int], ...], int], RegimeVariantCache] = {}

        self._ticket_idx = next(
            idx for idx, leg in enumerate(trip.legs) if leg.id == trip.ticket_leg_id
        )
        self._rebook_legs = (
            _replace_leg(trip.legs, trip.ticket_leg_id, trip.rebook.line)
            if trip.rebook is not None
            else None
        )
        self._switch_idx = (
            next(idx for idx, leg in enumerate(trip.legs) if leg.id == trip.switch.leg_id)
            if trip.switch is not None
            else None
        )
        self._feeder_legs = (
            _replace_leg(trip.legs, trip.switch.leg_id, trip.switch.run)
            if trip.switch is not None
            else None
        )
        self._feeder_orig_sa = (
            to_minute(trip.switch.run.start_after, trip.origin_at)
            if trip.switch is not None and trip.switch.run.start_after is not None
            else 0
        )

    def get_base(self, additive_delays: dict[str, int]) -> RegimeVariantCache:
        key = delays_key(additive_delays)
        cached = self._base.get(key)
        if cached is None:
            cached = precompute_variant(
                self._trip,
                self._compiled,
                legs=self._trip.legs,
                additive_delays=additive_delays,
                kappa=self._kappa,
            )
            self._base[key] = cached
        return cached

    def get_rebook(
        self, additive_delays: dict[str, int], activation_min: int
    ) -> RegimeVariantCache | None:
        if self._rebook_legs is None:
            return None
        eff_min = max(0, int(activation_min))
        key = (delays_key(additive_delays), eff_min)
        cached = self._rebook.get(key)
        if cached is None:
            cached = precompute_variant(
                self._trip,
                self._compiled,
                legs=self._rebook_legs,
                additive_delays=additive_delays,
                kappa=self._kappa,
                leg_min_starts={self._ticket_idx: eff_min},
            )
            self._rebook[key] = cached
        return cached

    def get_feeder(
        self, additive_delays: dict[str, int], activation_min: int
    ) -> RegimeVariantCache | None:
        if self._feeder_legs is None or self._trip.switch is None or self._switch_idx is None:
            return None
        feeder_delays = {k: v for k, v in additive_delays.items() if k != self._trip.switch.leg_id}
        eff_start = max(self._feeder_orig_sa, int(activation_min))
        key = (delays_key(feeder_delays), eff_start)
        cached = self._feeder.get(key)
        if cached is None:
            cached = precompute_variant(
                self._trip,
                self._compiled,
                legs=self._feeder_legs,
                additive_delays=feeder_delays,
                kappa=self._kappa,
                leg_min_starts={self._switch_idx: eff_start},
            )
            self._feeder[key] = cached
        return cached


def _check_breakdown_sum(metrics: Metrics, breakdown: LossBreakdown) -> None:
    total = (
        breakdown.fee_cny
        + breakdown.fare_delta_cny
        + breakdown.feeder_cny
        + breakdown.fallback_cny
        + breakdown.meeting_cny
        + breakdown.overnight_cny
        + breakdown.hotel_cny
        + breakdown.wasted_ticket_cny
        + breakdown.replacement_cny
    )
    if abs(total - metrics.expected_loss_cny) > LOSS_SUM_ATOL_CNY:
        raise InvariantViolationEngineError(
            f"LossBreakdown sum {total:.12f} != expected_loss_cny {metrics.expected_loss_cny:.12f}"
        )


def evaluate_static_action(
    trip: Trip,
    action: Action,
    at_min: int,
    posterior: np.ndarray,
    *,
    base_cache: RegimeVariantCache,
    rebook_cache: RegimeVariantCache | None,
    feeder_cache: RegimeVariantCache | None,
) -> ActionOutcome:
    """Compute exact single-counted Metrics and LossBreakdown for one static action."""
    orig_leg = ticket_scheduled_leg(trip)
    orig_svc = orig_leg.services[0]
    d0_min = to_minute(orig_svc.scheduled_departure, trip.origin_at)
    hotel_deadline = to_minute(trip.terms.hotel_free_cancel_deadline, trip.origin_at)

    fare_cny = fen_to_float(to_fen(orig_svc.fare_cny))
    late_cny = fen_to_float(to_fen(trip.terms.late_cny))
    strand_meet_cny = fen_to_float(to_fen(trip.terms.strand_meeting_cny))
    overnight_cny = fen_to_float(to_fen(trip.terms.overnight_cny))
    hotel_pen_fen = to_fen(trip.terms.hotel_penalty_cny)
    hotel_pen_cny = fen_to_float(hotel_pen_fen)
    replacement_cny = fen_to_float(to_fen(trip.terms.replacement_cny))
    abort_meet_cny = fen_to_float(to_fen(trip.terms.abort_meeting_cny))

    if action == "ABORT_MIN_LOSS":
        ref_fen = refund_fee_fen(orig_leg.mode, to_fen(orig_svc.fare_cny), d0_min - at_min)
        if ref_fen is None:
            raise ActionUnavailableEngineError("ABORT_MIN_LOSS unavailable at or after departure")
        fee_cny = fen_to_float(ref_fen)
        h_cny = fen_to_float(hotel_cancel_fee_fen(at_min, hotel_deadline, hotel_pen_fen))
        expected_loss = abort_meet_cny + fee_cny + h_cny
        breakdown = LossBreakdown(
            fee_cny=fee_cny,
            fare_delta_cny=0.0,
            feeder_cny=0.0,
            fallback_cny=0.0,
            meeting_cny=abort_meet_cny,
            overnight_cny=0.0,
            hotel_cny=h_cny,
            wasted_ticket_cny=0.0,
            replacement_cny=0.0,
        )
        metrics = Metrics(
            expected_loss_cny=expected_loss,
            expected_cash_loss_cny=expected_loss - breakdown.meeting_cny,
            on_time_prob=0.0,
            late_prob=0.0,
            strand_prob=0.0,
            abort_prob=1.0,
            horizon_overflow_prob=0.0,
        )
        _check_breakdown_sum(metrics, breakdown)
        return ActionOutcome(action=action, metrics=metrics, breakdown=breakdown)

    if action == "HOLD_FOREVER":
        cache = base_cache
        fee_cny = 0.0
        fare_delta_cny = 0.0
        feeder_cny = 0.0
        h_eff_cny = hotel_pen_cny
        rep_unit_cny = 0.0
    elif action == "REBOOK_BACKUP":
        if rebook_cache is None or trip.rebook is None:
            raise ActionUnavailableEngineError("REBOOK_BACKUP is not configured for this trip")
        fee_delta = rebook_fee_and_delta_fen(trip, at_min)
        if fee_delta is None:
            raise ActionUnavailableEngineError("REBOOK_BACKUP unavailable at or after departure")
        fee_fen, delta_fen = fee_delta
        cache = rebook_cache
        fee_cny = fen_to_float(fee_fen)
        fare_delta_cny = fen_to_float(delta_fen)
        feeder_cny = 0.0
        h_eff_cny = hotel_pen_cny
        rep_unit_cny = 0.0
    elif action == "SWITCH_FEEDER":
        if feeder_cache is None or trip.switch is None:
            raise ActionUnavailableEngineError("SWITCH_FEEDER is not configured for this trip")
        cache = feeder_cache
        fee_cny = 0.0
        fare_delta_cny = 0.0
        feeder_cny = fen_to_float(to_fen(trip.switch.extra_cny))
        h_eff_cny = hotel_pen_cny
        rep_unit_cny = 0.0
    elif action == "CANCEL_DOWNSTREAM":
        if at_min >= hotel_deadline:
            raise ActionUnavailableEngineError(
                "CANCEL_DOWNSTREAM unavailable at or after hotel_free_cancel_deadline"
            )
        cache = base_cache
        fee_cny = 0.0
        fare_delta_cny = 0.0
        feeder_cny = 0.0
        h_eff_cny = fen_to_float(hotel_cancel_fee_fen(at_min, hotel_deadline, hotel_pen_fen))
        rep_unit_cny = replacement_cny
    else:
        raise ActionUnavailableEngineError(f"Unsupported static action: {action}")

    p_on = clamp_prob(float(posterior @ cache.regime_on_time))
    p_strand = clamp_prob(float(posterior @ cache.regime_strand))
    p_late = clamp_prob(max(0.0, 1.0 - p_on - p_strand))
    p_overflow = clamp_prob(float(posterior @ cache.regime_overflow))
    fallback_cny = float(posterior @ cache.regime_supplement)

    meeting_cny = late_cny * p_late + strand_meet_cny * p_strand
    overnight_loss = overnight_cny * p_strand
    hotel_loss = h_eff_cny * p_strand
    wasted_ticket = fare_cny * p_strand
    rep_loss = rep_unit_cny * (1.0 - p_strand)

    expected_loss = (
        fee_cny
        + fare_delta_cny
        + feeder_cny
        + fallback_cny
        + meeting_cny
        + overnight_loss
        + hotel_loss
        + wasted_ticket
        + rep_loss
    )
    breakdown = LossBreakdown(
        fee_cny=fee_cny,
        fare_delta_cny=fare_delta_cny,
        feeder_cny=feeder_cny,
        fallback_cny=fallback_cny,
        meeting_cny=meeting_cny,
        overnight_cny=overnight_loss,
        hotel_cny=hotel_loss,
        wasted_ticket_cny=wasted_ticket,
        replacement_cny=rep_loss,
    )
    metrics = Metrics(
        expected_loss_cny=expected_loss,
        expected_cash_loss_cny=expected_loss - meeting_cny,
        on_time_prob=p_on,
        late_prob=p_late,
        strand_prob=p_strand,
        abort_prob=0.0,
        horizon_overflow_prob=p_overflow,
    )
    _check_breakdown_sum(metrics, breakdown)
    return ActionOutcome(action=action, metrics=metrics, breakdown=breakdown)


def evaluate_committed_action(
    trip: Trip,
    action: Action,
    at_min: int,
    posterior: np.ndarray,
    delays: dict[str, int],
    *,
    pool: VariantPool,
    unresolved_physical_signals: tuple[SignalSpec, ...],
) -> IntegratedActionOutcome:
    """Evaluate a committed action integrating over all unresolved future physical signals (P0-01)."""
    horizon = to_minute(trip.horizon_at, trip.origin_at)

    if action == "ABORT_MIN_LOSS":
        base_c = pool.get_base(delays)
        out = evaluate_static_action(
            trip,
            action,
            at_min,
            posterior,
            base_cache=base_c,
            rebook_cache=None,
            feeder_cache=None,
        )
        return IntegratedActionOutcome(
            action=action,
            metrics=out.metrics,
            breakdown=out.breakdown,
            arrival_pmf=np.zeros(horizon + 1, dtype=np.float64),
            raw_legs=(),
        )

    # Expand unresolved future physical signals (add_to_leg_id is not None)
    leaves: list[tuple[float, np.ndarray, dict[str, int]]] = [(1.0, posterior, delays)]
    for sig in unresolved_physical_signals:
        if sig.add_to_leg_id is None:
            continue
        if action == "SWITCH_FEEDER" and trip.switch is not None and sig.add_to_leg_id == trip.switch.leg_id:
            # Switching away from the old feeder bypasses its physical additive delay
            continue
        next_leaves: list[tuple[float, np.ndarray, dict[str, int]]] = []
        for w, post_s, del_s in leaves:
            pred = post_s @ sig.coupled
            for m_idx in range(len(sig.values)):
                p_y = float(pred[m_idx])
                if p_y <= 0.0:
                    continue
                y_val = int(sig.values[m_idx])
                c_post = bayes_update(post_s, [sig.coupled[:, m_idx]])
                if y_val > 0:
                    c_del = dict(del_s)
                    c_del[sig.add_to_leg_id] = c_del.get(sig.add_to_leg_id, 0) + y_val
                else:
                    c_del = del_s
                next_leaves.append((w * p_y, c_post, c_del))
        leaves = next_leaves

    w_metrics: list[tuple[float, Metrics]] = []
    w_breakdowns: list[tuple[float, LossBreakdown]] = []
    w_pmfs: list[tuple[float, np.ndarray]] = []
    w_legs: list[tuple[float, tuple[RawLegDiag, ...]]] = []

    for w, leaf_post, leaf_del in leaves:
        base_c = pool.get_base(leaf_del)
        rebook_c = pool.get_rebook(leaf_del, at_min) if action == "REBOOK_BACKUP" else None
        feeder_c = pool.get_feeder(leaf_del, at_min) if action == "SWITCH_FEEDER" else None
        out = evaluate_static_action(
            trip,
            action,
            at_min,
            leaf_post,
            base_cache=base_c,
            rebook_cache=rebook_c,
            feeder_cache=feeder_c,
        )
        if action == "REBOOK_BACKUP":
            assert rebook_c is not None
            chosen_cascade = rebook_c.cascade_template
        elif action == "SWITCH_FEEDER":
            assert feeder_c is not None
            chosen_cascade = feeder_c.cascade_template
        else:
            chosen_cascade = base_c.cascade_template

        leaf_pmf = leaf_post @ chosen_cascade.regime_pmfs
        leaf_legs = extract_leg_diags(chosen_cascade, leaf_post)

        w_metrics.append((w, out.metrics))
        w_breakdowns.append((w, out.breakdown))
        w_pmfs.append((w, leaf_pmf))
        w_legs.append((w, leaf_legs))

    if len(leaves) == 1:
        return IntegratedActionOutcome(
            action=action,
            metrics=w_metrics[0][1],
            breakdown=w_breakdowns[0][1],
            arrival_pmf=w_pmfs[0][1],
            raw_legs=w_legs[0][1],
        )

    mixed_m = mix_metrics(w_metrics)
    mixed_b = mix_breakdowns(w_breakdowns)
    _check_breakdown_sum(mixed_m, mixed_b)
    return IntegratedActionOutcome(
        action=action,
        metrics=mixed_m,
        breakdown=mixed_b,
        arrival_pmf=mix_pmfs(w_pmfs, horizon),
        raw_legs=mix_leg_diags(w_legs, horizon),
    )


def is_static_action_feasible(
    trip: Trip,
    compiled: CompiledObservations,
    action: Action,
    at_min: int,
) -> bool:
    """Check feasibility of a stopping action at minute at_min (including cutoff & progress checks)."""
    if action == "HOLD_FOREVER":
        return True
    lock_min = to_minute(trip.lock_at, trip.origin_at)
    if at_min >= lock_min:
        return False

    orig_leg = ticket_scheduled_leg(trip)
    d0_min = to_minute(orig_leg.services[0].scheduled_departure, trip.origin_at)
    hotel_deadline = to_minute(trip.terms.hotel_free_cancel_deadline, trip.origin_at)

    if action == "REBOOK_BACKUP":
        if trip.rebook is None or at_min >= d0_min:
            return False
        if trip.ticket_leg_id in compiled.started_leg_ids:
            return False
        max_rebook_cutoff = max(
            min(
                to_minute(svc.check_in_cutoff, trip.origin_at),
                to_minute(svc.boarding_close, trip.origin_at),
            )
            for svc in trip.rebook.line.services
        )
        return at_min <= max_rebook_cutoff

    if action == "SWITCH_FEEDER":
        if trip.switch is None:
            return False
        switch_idx = next(
            idx for idx, leg in enumerate(trip.legs) if leg.id == trip.switch.leg_id
        )
        for idx in range(switch_idx, len(trip.legs)):
            if trip.legs[idx].id in compiled.started_leg_ids:
                return False
        return True

    if action == "CANCEL_DOWNSTREAM":
        return at_min < hotel_deadline

    if action == "ABORT_MIN_LOSS":
        if trip.ticket_leg_id in compiled.started_leg_ids:
            return False
        return at_min < d0_min

    return False


def build_variant_caches(
    trip: Trip,
    compiled: CompiledObservations,
    *,
    additive_delays: dict[str, int],
    kappa: float,
    activation_min: int | None = None,
) -> tuple[RegimeVariantCache, RegimeVariantCache | None, RegimeVariantCache | None]:
    """Build (base, rebook, feeder) RegimeVariantCache triple for an additive delay state."""
    act_min = to_minute(trip.now, trip.origin_at) if activation_min is None else activation_min
    pool = VariantPool(trip, compiled, kappa=kappa)
    return (
        pool.get_base(additive_delays),
        pool.get_rebook(additive_delays, act_min),
        pool.get_feeder(additive_delays, act_min),
    )


def evaluate_static_strategy(
    trip: Trip,
    compiled: CompiledObservations,
    strategy: Strategy,
    *,
    kappa: float,
) -> StrategyResult:
    """Evaluate a non-OPTIMAL static strategy at trip.now into a full StrategyResult DTO."""
    if strategy == "OPTIMAL":
        raise ActionUnavailableEngineError("Use stopping.solve_optimal_stopping for OPTIMAL")

    future_signals = extract_future_signals(trip, compiled, kappa=kappa)
    validate_signal_tree_size(future_signals, compiled.posterior)

    now_min = to_minute(trip.now, trip.origin_at)
    if not is_static_action_feasible(trip, compiled, strategy, now_min):
        raise ActionUnavailableEngineError(
            f"Strategy '{strategy}' is not feasible at current timestamp"
        )

    pool = VariantPool(trip, compiled, kappa=kappa)
    unresolved_phys = tuple(s for s in future_signals if s.add_to_leg_id is not None)
    integrated = evaluate_committed_action(
        trip,
        strategy,
        now_min,
        compiled.posterior,
        compiled.leg_additive_delays,
        pool=pool,
        unresolved_physical_signals=unresolved_phys,
    )

    return StrategyResult(
        strategy=strategy,
        metrics=integrated.metrics,
        breakdown=integrated.breakdown,
        arrival_pmf=pmf_to_arrival_points(integrated.arrival_pmf, trip.origin_at),
        legs=raw_legs_to_dto(integrated.raw_legs, trip.origin_at),
    )
