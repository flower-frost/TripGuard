"""Observation compiler: Signal, Delay, Position (censored survival), and Clock events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tripguard.contracts import (
    ClockEvent,
    ContinuousLeg,
    DelayEvent,
    PositionEvent,
    ScheduledLeg,
    Service,
    Signal,
    SignalEvent,
    Trip,
)
from tripguard.engine.bayes import NUM_REGIMES, bayes_update, coupled_law_sparse, prior_array
from tripguard.engine.cascade import ObservedLegOverride, build_service_dense_delay
from tripguard.engine.pmf import (
    ImpossibleObservationEngineError,
    sparse_to_dense,
    to_minute,
)


@dataclass(frozen=True)
class CompiledObservations:
    """Bayesian posterior and physical leg/service conditioning compiled from Trip.observations."""

    base_prior: np.ndarray
    posterior: np.ndarray
    observed_signal_ids: frozenset[str]
    leg_additive_delays: dict[str, int]
    leg_overrides: dict[str, ObservedLegOverride]
    service_delay_overrides: dict[str, np.ndarray]
    completed_leg_ids: frozenset[str]
    started_leg_ids: frozenset[str]


def _safe_ratio(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
    return np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), 0.0)


def compile_observations(trip: Trip, *, kappa_override: float | None = None) -> CompiledObservations:
    """Process all live observations chronologically once, avoiding double-counting."""
    kappa = trip.kappa if kappa_override is None else kappa_override
    base_prior = prior_array(trip.prior)

    legs_by_id = {leg.id: leg for leg in trip.legs}
    signals_by_id: dict[str, Signal] = {sig.id: sig for sig in trip.signals}
    services_by_id: dict[str, Service] = {}
    for leg in trip.legs:
        if isinstance(leg, ScheduledLeg):
            for svc in leg.services:
                services_by_id[svc.id] = svc

    # Sort observations chronologically while preserving input order for ties
    indexed_obs = sorted(enumerate(trip.observations), key=lambda pair: (pair[1].at, pair[0]))

    likelihoods: list[np.ndarray] = []
    observed_signal_values: dict[str, int] = {}
    leg_additive_delays: dict[str, int] = {}
    leg_overrides: dict[str, ObservedLegOverride] = {}
    service_delay_overrides: dict[str, np.ndarray] = {}
    completed_leg_ids: set[str] = set()
    started_leg_ids: set[str] = set()

    # Sequential censoring and lifecycle trackers
    # Continuous leg: (started_min, last_at_min, finished)
    cont_lifecycle: dict[str, tuple[int, int, bool]] = {}
    # Continuous leg survival: (prev_elapsed, prev_survival_vec)
    leg_prev_survival: dict[str, tuple[int, np.ndarray]] = {}
    # Scheduled leg: (service_id, started_min, last_at_min, finished)
    sched_lifecycle: dict[str, tuple[str, int, int, bool]] = {}
    # Scheduled service survival from PositionEvent(moving): (prev_e_delay, prev_surv_vec)
    sched_prev_survival: dict[str, tuple[int, np.ndarray]] = {}
    # DelayEvent state per service: (prev_delay_min, prev_surv_or_none, is_exact_override)
    svc_delay_state: dict[str, tuple[int, np.ndarray | None, bool]] = {}

    for _, obs in indexed_obs:
        if isinstance(obs, ClockEvent):
            continue

        if isinstance(obs, SignalEvent):
            sig = signals_by_id[obs.signal_id]
            if obs.at < sig.at:
                raise ImpossibleObservationEngineError(
                    f"SignalEvent '{obs.id}' arrived before scheduled signal.at"
                )
            if obs.signal_id in observed_signal_values:
                if observed_signal_values[obs.signal_id] != obs.value:
                    raise ImpossibleObservationEngineError(
                        f"Conflicting observations for signal '{obs.signal_id}'"
                    )
                # Identical physical realization already processed; do not double-count
                continue

            values, coupled = coupled_law_sparse(sig.law, base_prior, kappa)
            match = np.flatnonzero(values == obs.value)
            if len(match) == 0:
                raise ImpossibleObservationEngineError(
                    f"Signal '{obs.signal_id}' value {obs.value} is outside law support"
                )
            lk = coupled[:, int(match[0])]
            if float(lk.max()) <= 0.0:
                raise ImpossibleObservationEngineError(
                    f"Signal '{obs.signal_id}' value {obs.value} has zero probability"
                )
            likelihoods.append(lk)
            observed_signal_values[obs.signal_id] = int(obs.value)
            if sig.add_to_leg_id is not None and obs.value > 0:
                leg_additive_delays[sig.add_to_leg_id] = (
                    leg_additive_delays.get(sig.add_to_leg_id, 0) + int(obs.value)
                )
            continue

        if isinstance(obs, DelayEvent):
            svc = services_by_id[obs.service_id]
            dense = build_service_dense_delay(svc.delay, base_prior, kappa)
            d_min = int(obs.delay_min)
            max_d = dense.shape[1] - 1

            prev_state = svc_delay_state.get(obs.service_id)
            if prev_state is not None:
                prev_d, prev_surv, prev_exact = prev_state
                if d_min < prev_d:
                    raise ImpossibleObservationEngineError(
                        f"DelayEvent on '{obs.service_id}' decreased from {prev_d} to {d_min}"
                    )
                if d_min == prev_d:
                    continue
                if prev_exact and prev_surv is not None and d_min <= max_d:
                    raise ImpossibleObservationEngineError(
                        f"DelayEvent on '{obs.service_id}' contradicts prior exact delay {prev_d}"
                    )

            if d_min <= max_d and float(dense[:, d_min].max()) > 0.0:
                lk_raw = dense[:, d_min].copy()
                if prev_state is not None and prev_state[1] is not None:
                    lk = _safe_ratio(lk_raw, prev_state[1])
                else:
                    lk = lk_raw
                if float(lk.max()) <= 0.0:
                    raise ImpossibleObservationEngineError(
                        f"DelayEvent on '{obs.service_id}' contradicts prior survival"
                    )
                likelihoods.append(lk)
                point_pmf = np.zeros((NUM_REGIMES, d_min + 1), dtype=np.float64)
                point_pmf[:, d_min] = 1.0
                service_delay_overrides[obs.service_id] = point_pmf
                svc_delay_state[obs.service_id] = (d_min, lk_raw, True)
            elif d_min <= max_d:
                surv = dense[:, d_min:].sum(axis=1)
                if float(surv.max()) <= 0.0:
                    raise ImpossibleObservationEngineError(
                        f"DelayEvent on '{obs.service_id}' has zero survival probability"
                    )
                if prev_state is not None and prev_state[1] is not None:
                    lk = _safe_ratio(surv, prev_state[1])
                else:
                    lk = surv
                likelihoods.append(lk)
                cond = np.zeros_like(dense)
                for k in range(NUM_REGIMES):
                    if surv[k] > 0.0:
                        cond[k, d_min:] = dense[k, d_min:] / surv[k]
                    else:
                        cond[k, d_min] = 1.0
                service_delay_overrides[obs.service_id] = cond
                svc_delay_state[obs.service_id] = (d_min, surv, False)
            else:
                # Exogenous physical delay beyond prior support; still tracked monotonically
                point_pmf = np.zeros((NUM_REGIMES, d_min + 1), dtype=np.float64)
                point_pmf[:, d_min] = 1.0
                service_delay_overrides[obs.service_id] = point_pmf
                svc_delay_state[obs.service_id] = (d_min, None, True)
            continue

        if isinstance(obs, PositionEvent):
            leg = legs_by_id[obs.leg_id]
            started_leg_ids.add(obs.leg_id)
            at_min = to_minute(obs.at, trip.origin_at)
            start_min = to_minute(obs.started_at, trip.origin_at)
            elapsed = at_min - start_min

            if isinstance(leg, ContinuousLeg):
                if leg.start_after is not None:
                    sa_min = to_minute(leg.start_after, trip.origin_at)
                    if start_min < sa_min:
                        raise ImpossibleObservationEngineError(
                            f"PositionEvent on '{leg.id}' started_at precedes start_after"
                        )

                prev_lc = cont_lifecycle.get(leg.id)
                if prev_lc is not None:
                    prev_start, prev_at, prev_fin = prev_lc
                    if prev_start != start_min:
                        raise ImpossibleObservationEngineError(
                            f"PositionEvent on '{leg.id}' changed started_at"
                        )
                    if prev_fin:
                        raise ImpossibleObservationEngineError(
                            f"Leg '{leg.id}' is already finished; further position events invalid"
                        )
                    if at_min < prev_at:
                        raise ImpossibleObservationEngineError(
                            f"Non-monotonic PositionEvent timestamp on '{leg.id}'"
                        )

                values, coupled = coupled_law_sparse(leg.duration, base_prior, kappa)
                shift = leg_additive_delays.get(leg.id, 0)
                dense = sparse_to_dense(values, coupled, shift=shift)
                max_d = dense.shape[1] - 1

                if obs.status == "moving":
                    if elapsed > 0:
                        if elapsed >= max_d:
                            raise ImpossibleObservationEngineError(
                                f"PositionEvent(moving) elapsed={elapsed} exceeds max duration {max_d}"
                            )
                        surv = dense[:, elapsed + 1 :].sum(axis=1)
                        if float(surv.max()) <= 0.0:
                            raise ImpossibleObservationEngineError(
                                f"PositionEvent(moving) on '{leg.id}' has zero survival probability"
                            )
                        if leg.id in leg_prev_survival:
                            prev_e, prev_surv = leg_prev_survival[leg.id]
                            if elapsed < prev_e:
                                raise ImpossibleObservationEngineError(
                                    f"Sequential moving elapsed decreased on '{leg.id}'"
                                )
                            lk = _safe_ratio(surv, prev_surv)
                        else:
                            lk = surv
                        likelihoods.append(lk)
                        leg_prev_survival[leg.id] = (elapsed, surv)

                        rem_len = max_d - elapsed + 1
                        rem_pmf = np.zeros((NUM_REGIMES, rem_len), dtype=np.float64)
                        for k in range(NUM_REGIMES):
                            if surv[k] > 0.0:
                                rem_pmf[k, 1:] = dense[k, elapsed + 1 :] / surv[k]
                            else:
                                rem_pmf[k, 1] = 1.0
                        leg_overrides[leg.id] = ObservedLegOverride(
                            mode="moving",
                            at_min=at_min,
                            anchor_min=at_min,
                            remaining_pmf=rem_pmf,
                        )
                    else:
                        if max_d == 0:
                            raise ImpossibleObservationEngineError(
                                f"Zero-duration leg '{leg.id}' cannot be moving at elapsed=0"
                            )
                        leg_overrides[leg.id] = ObservedLegOverride(
                            mode="moving",
                            at_min=at_min,
                            anchor_min=at_min,
                            remaining_pmf=dense,
                        )
                    cont_lifecycle[leg.id] = (start_min, at_min, False)
                else:
                    if elapsed > max_d or float(dense[:, elapsed].max()) <= 0.0:
                        raise ImpossibleObservationEngineError(
                            f"PositionEvent(finished) duration {elapsed} impossible for leg '{leg.id}'"
                        )
                    lk_raw = dense[:, elapsed].copy()
                    if leg.id in leg_prev_survival:
                        prev_e, prev_surv = leg_prev_survival[leg.id]
                        if elapsed <= prev_e:
                            raise ImpossibleObservationEngineError(
                                f"Finished duration {elapsed} <= prior moving elapsed {prev_e}"
                            )
                        lk = _safe_ratio(lk_raw, prev_surv)
                    else:
                        lk = lk_raw
                    if float(lk.max()) <= 0.0:
                        raise ImpossibleObservationEngineError(
                            f"Finished duration {elapsed} impossible given prior survival"
                        )
                    likelihoods.append(lk)
                    completed_leg_ids.add(leg.id)
                    cont_lifecycle[leg.id] = (start_min, at_min, True)
                    leg_overrides[leg.id] = ObservedLegOverride(
                        mode="finished",
                        at_min=at_min,
                        anchor_min=at_min,
                    )
            else:
                # Scheduled leg PositionEvent: bind boarded service, enforce lifecycle & survival
                if obs.service_id is not None:
                    svc = services_by_id[obs.service_id]
                elif len(leg.services) == 1:
                    svc = leg.services[0]
                else:
                    raise ImpossibleObservationEngineError(
                        f"Scheduled leg '{leg.id}' PositionEvent requires service_id"
                    )

                sched_dep = to_minute(svc.scheduled_departure, trip.origin_at)
                if start_min < sched_dep:
                    raise ImpossibleObservationEngineError(
                        f"Scheduled PositionEvent started_at precedes scheduled_departure of '{svc.id}'"
                    )

                prev_slc = sched_lifecycle.get(leg.id)
                if prev_slc is not None:
                    prev_sid, prev_start, prev_at, prev_fin = prev_slc
                    if prev_sid != svc.id:
                        raise ImpossibleObservationEngineError(
                            f"Scheduled leg '{leg.id}' changed boarded service_id"
                        )
                    if prev_start != start_min:
                        raise ImpossibleObservationEngineError(
                            f"Scheduled leg '{leg.id}' changed started_at"
                        )
                    if prev_fin:
                        raise ImpossibleObservationEngineError(
                            f"Scheduled leg '{leg.id}' is already finished"
                        )
                    if at_min < prev_at:
                        raise ImpossibleObservationEngineError(
                            f"Non-monotonic PositionEvent timestamp on scheduled leg '{leg.id}'"
                        )

                sched_arr = to_minute(svc.scheduled_arrival, trip.origin_at)
                dense = (
                    service_delay_overrides[svc.id]
                    if svc.id in service_delay_overrides
                    else build_service_dense_delay(svc.delay, base_prior, kappa)
                )
                max_d = dense.shape[1] - 1
                e_delay = at_min - sched_arr
                supp_cny = float(svc.supplement_cny)

                if obs.status == "moving":
                    if e_delay < 0:
                        # Already boarded svc, still before scheduled arrival
                        leg_overrides[leg.id] = ObservedLegOverride(
                            mode="moving",
                            at_min=at_min,
                            anchor_min=sched_arr,
                            remaining_pmf=dense,
                            service_id=svc.id,
                            incurred_supplement=supp_cny,
                        )
                    else:
                        # Still moving at scheduled_arrival + e_delay => D > e_delay (excludes e_delay)
                        if e_delay >= max_d:
                            raise ImpossibleObservationEngineError(
                                f"Scheduled moving delay {e_delay} exceeds support max {max_d}"
                            )
                        surv = dense[:, e_delay + 1 :].sum(axis=1)
                        if float(surv.max()) <= 0.0:
                            raise ImpossibleObservationEngineError(
                                f"Scheduled moving at delay {e_delay} has zero survival probability"
                            )
                        if svc.id in sched_prev_survival:
                            prev_e, prev_surv = sched_prev_survival[svc.id]
                            if e_delay < prev_e:
                                raise ImpossibleObservationEngineError(
                                    f"Scheduled moving delay decreased on '{svc.id}'"
                                )
                            lk = _safe_ratio(surv, prev_surv)
                        else:
                            lk = surv
                        if float(lk.max()) <= 0.0:
                            raise ImpossibleObservationEngineError(
                                f"Scheduled moving delay {e_delay} contradicts prior survival"
                            )
                        likelihoods.append(lk)
                        sched_prev_survival[svc.id] = (e_delay, surv)

                        cond_delay = np.zeros_like(dense)
                        for k in range(NUM_REGIMES):
                            if surv[k] > 0.0:
                                cond_delay[k, e_delay + 1 :] = dense[k, e_delay + 1 :] / surv[k]
                            else:
                                cond_delay[k, e_delay + 1] = 1.0
                        leg_overrides[leg.id] = ObservedLegOverride(
                            mode="moving",
                            at_min=at_min,
                            anchor_min=sched_arr,
                            remaining_pmf=cond_delay,
                            service_id=svc.id,
                            incurred_supplement=supp_cny,
                        )
                    sched_lifecycle[leg.id] = (svc.id, start_min, at_min, False)
                else:
                    # status == "finished": arrival must match a valid support point d >= 0
                    obs_delay = e_delay
                    if obs_delay < 0 or obs_delay > max_d or float(dense[:, obs_delay].max()) <= 0.0:
                        raise ImpossibleObservationEngineError(
                            f"Scheduled finished delay {obs_delay} is impossible for '{svc.id}'"
                        )
                    lk_raw = dense[:, obs_delay].copy()
                    if svc.id in sched_prev_survival:
                        prev_e, prev_surv = sched_prev_survival[svc.id]
                        if obs_delay <= prev_e:
                            raise ImpossibleObservationEngineError(
                                f"Scheduled finished delay {obs_delay} <= prior moving {prev_e}"
                            )
                        lk = _safe_ratio(lk_raw, prev_surv)
                    else:
                        lk = lk_raw
                    if float(lk.max()) <= 0.0:
                        raise ImpossibleObservationEngineError(
                            f"Scheduled finished delay {obs_delay} impossible given prior survival"
                        )
                    likelihoods.append(lk)
                    completed_leg_ids.add(leg.id)
                    sched_lifecycle[leg.id] = (svc.id, start_min, at_min, True)
                    leg_overrides[leg.id] = ObservedLegOverride(
                        mode="finished",
                        at_min=at_min,
                        anchor_min=at_min,
                        service_id=svc.id,
                        incurred_supplement=supp_cny,
                    )

    posterior = bayes_update(base_prior, likelihoods)
    return CompiledObservations(
        base_prior=base_prior,
        posterior=posterior,
        observed_signal_ids=frozenset(observed_signal_values.keys()),
        leg_additive_delays=leg_additive_delays,
        leg_overrides=leg_overrides,
        service_delay_overrides=service_delay_overrides,
        completed_leg_ids=frozenset(completed_leg_ids),
        started_leg_ids=frozenset(started_leg_ids),
    )
