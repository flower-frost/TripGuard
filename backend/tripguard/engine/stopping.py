"""Fee-cliff decision epochs, Bellman backward induction DP, and exact decision_cliff_at."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tripguard.contracts import (
    Action,
    ActionValue,
    Branch,
    CurvePoint,
    LossBreakdown,
    Metrics,
    Policy,
    Recommendation,
    StrategyResult,
    Trip,
)
from tripguard.engine.bayes import bayes_update, to_regime_vector
from tripguard.engine.fees import (
    curve_schedule_fees,
    fee_cliff_boundary_minutes,
    ticket_scheduled_leg,
)
from tripguard.engine.losses import (
    RawLegDiag,
    SignalSpec,
    VariantPool,
    delays_key,
    evaluate_committed_action,
    extract_future_signals,
    is_static_action_feasible,
    mix_breakdowns,
    mix_leg_diags,
    mix_metrics,
    mix_pmfs,
    raw_legs_to_dto,
    validate_signal_tree_size,
)
from tripguard.engine.observations import CompiledObservations
from tripguard.engine.pmf import (
    clamp_prob,
    from_minute,
    pmf_to_arrival_points,
    to_minute,
)

DECISION_TIE_ATOL_CNY = 1e-9

# Deterministic tie-breaking priority (lowest rank wins within 1e-9 CNY)
ACTION_PRIORITY: dict[Action, int] = {
    "HOLD_FOREVER": 0,
    "REBOOK_BACKUP": 1,
    "SWITCH_FEEDER": 2,
    "ABORT_MIN_LOSS": 3,
    "CANCEL_DOWNSTREAM": 4,
    "HOLD": 5,
}

STATIC_ACTIONS: tuple[Action, ...] = (
    "HOLD_FOREVER",
    "REBOOK_BACKUP",
    "SWITCH_FEEDER",
    "ABORT_MIN_LOSS",
    "CANCEL_DOWNSTREAM",
)


@dataclass(frozen=True)
class DPNodeValue:
    """Bellman optimal value and branch-weighted mixture artifacts at one (epoch, state) node."""

    action: Action
    commit_min: int | None
    metrics: Metrics
    breakdown: LossBreakdown
    arrival_pmf: np.ndarray  # shape (horizon + 1,)
    raw_legs: tuple[RawLegDiag, ...]
    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class StoppingSolution:
    """Complete optimal stopping DP solution, forced-deferral curve, and OPTIMAL StrategyResult."""

    policy: Policy
    curve: tuple[CurvePoint, ...]
    optimal_strategy: StrategyResult
    epochs: tuple[int, ...]
    future_signals: tuple[SignalSpec, ...]
    variant_pool: VariantPool
    root_commit_min: int | None


def _choose_best_action(candidates: list[tuple[Action, DPNodeValue]]) -> DPNodeValue:
    min_loss = min(val.metrics.expected_loss_cny for _, val in candidates)
    tied = [
        (act, val)
        for act, val in candidates
        if val.metrics.expected_loss_cny <= min_loss + DECISION_TIE_ATOL_CNY
    ]
    tied.sort(key=lambda pair: ACTION_PRIORITY[pair[0]])
    return tied[0][1]


def build_decision_epochs(
    trip: Trip,
    future_signals: tuple[SignalSpec, ...],
) -> tuple[int, ...]:
    """Construct sorted unique decision epochs in [now, d0] per math_model.md §6.1."""
    now_min = to_minute(trip.now, trip.origin_at)
    orig_leg = ticket_scheduled_leg(trip)
    d0_min = to_minute(orig_leg.services[0].scheduled_departure, trip.origin_at)

    if now_min >= d0_min:
        return (now_min,)

    epochs: set[int] = {now_min}
    for b in fee_cliff_boundary_minutes(trip):
        for candidate in (b - 1, b, b + 1):
            if now_min <= candidate <= d0_min:
                epochs.add(candidate)
    for sig in future_signals:
        if now_min <= sig.at_min <= d0_min:
            epochs.add(sig.at_min)
    return tuple(sorted(epochs))


def _map_recommendation(action: Action, decision_cliff_at: object) -> Recommendation:
    if action == "HOLD":
        return "HOLD_UNTIL_CLIFF" if decision_cliff_at is not None else "HOLD"
    if action == "HOLD_FOREVER":
        return "HOLD"
    if action == "REBOOK_BACKUP":
        return "REBOOK_NOW"
    if action == "SWITCH_FEEDER":
        return "SWITCH_FEEDER"
    if action == "CANCEL_DOWNSTREAM":
        return "CANCEL_DOWNSTREAM"
    return "ABORT_MIN_LOSS"


def _solve_bellman_over_epochs(
    trip: Trip,
    compiled: CompiledObservations,
    epochs: tuple[int, ...],
    future_signals: tuple[SignalSpec, ...],
    pool: VariantPool,
) -> tuple[DPNodeValue, list[DPNodeValue], list[list[tuple[float, np.ndarray, dict[str, int]]]]]:
    """Run exact Bellman DP over epochs and return (root, forced_values, epoch_states)."""
    horizon = to_minute(trip.horizon_at, trip.origin_at)
    num_epochs = len(epochs)

    signals_at_epoch: dict[int, tuple[SignalSpec, ...]] = {}
    for sig in future_signals:
        signals_at_epoch[sig.at_min] = signals_at_epoch.get(sig.at_min, ()) + (sig,)

    # Precompute unresolved physical signals strictly after each epoch
    phys_after_epoch: list[tuple[SignalSpec, ...]] = [
        tuple(s for s in future_signals if s.add_to_leg_id is not None and s.at_min > t_min)
        for t_min in epochs
    ]

    memo: dict[tuple[int, int, bytes, tuple[tuple[str, int], ...], int], DPNodeValue] = {}

    def solve_node(
        epoch_idx: int,
        sig_sub_idx: int,
        posterior: np.ndarray,
        delays: dict[str, int],
        min_commit_idx: int,
    ) -> DPNodeValue:
        t_min = epochs[epoch_idx]
        d_key = delays_key(delays)
        cache_key = (epoch_idx, sig_sub_idx, posterior.tobytes(), d_key, min_commit_idx)
        if cache_key in memo:
            return memo[cache_key]

        epoch_sigs = signals_at_epoch.get(t_min, ())
        if sig_sub_idx < len(epoch_sigs):
            sig = epoch_sigs[sig_sub_idx]
            pred = posterior @ sig.coupled
            weighted_metrics: list[tuple[float, Metrics]] = []
            weighted_breakdowns: list[tuple[float, LossBreakdown]] = []
            weighted_pmfs: list[tuple[float, np.ndarray]] = []
            weighted_legs: list[tuple[float, tuple[RawLegDiag, ...]]] = []
            branches: list[Branch] = []

            for m_idx in range(len(sig.values)):
                p_y = float(pred[m_idx])
                if p_y <= 0.0:
                    continue
                y_val = int(sig.values[m_idx])
                child_post = bayes_update(posterior, [sig.coupled[:, m_idx]])
                if sig.add_to_leg_id is not None and y_val > 0:
                    child_delays = dict(delays)
                    child_delays[sig.add_to_leg_id] = child_delays.get(sig.add_to_leg_id, 0) + y_val
                else:
                    child_delays = delays
                child_val = solve_node(
                    epoch_idx,
                    sig_sub_idx + 1,
                    child_post,
                    child_delays,
                    min_commit_idx,
                )
                weighted_metrics.append((p_y, child_val.metrics))
                weighted_breakdowns.append((p_y, child_val.breakdown))
                weighted_pmfs.append((p_y, child_val.arrival_pmf))
                weighted_legs.append((p_y, child_val.raw_legs))
                branches.append(
                    Branch(
                        signal_id=sig.signal_id,
                        value=y_val,
                        probability=clamp_prob(p_y),
                        posterior=to_regime_vector(child_post),
                        action=child_val.action,
                        metrics=child_val.metrics,
                        children=child_val.branches,
                    )
                )

            val = DPNodeValue(
                action="HOLD",
                commit_min=None,
                metrics=mix_metrics(weighted_metrics),
                breakdown=mix_breakdowns(weighted_breakdowns),
                arrival_pmf=mix_pmfs(weighted_pmfs, horizon),
                raw_legs=mix_leg_diags(weighted_legs, horizon),
                branches=tuple(branches),
            )
            memo[cache_key] = val
            return val

        if epoch_idx < min_commit_idx:
            next_val = solve_node(epoch_idx + 1, 0, posterior, delays, min_commit_idx)
            val = DPNodeValue(
                action="HOLD",
                commit_min=next_val.commit_min,
                metrics=next_val.metrics,
                breakdown=next_val.breakdown,
                arrival_pmf=next_val.arrival_pmf,
                raw_legs=next_val.raw_legs,
                branches=next_val.branches,
            )
            memo[cache_key] = val
            return val

        unresolved_phys = phys_after_epoch[epoch_idx]
        candidates: list[tuple[Action, DPNodeValue]] = []
        for act in STATIC_ACTIONS:
            if not is_static_action_feasible(trip, compiled, act, t_min):
                continue
            integ = evaluate_committed_action(
                trip,
                act,
                t_min,
                posterior,
                delays,
                pool=pool,
                unresolved_physical_signals=unresolved_phys,
            )
            candidates.append(
                (
                    act,
                    DPNodeValue(
                        action=act,
                        commit_min=t_min,
                        metrics=integ.metrics,
                        breakdown=integ.breakdown,
                        arrival_pmf=integ.arrival_pmf,
                        raw_legs=integ.raw_legs,
                        branches=(),
                    ),
                )
            )

        if epoch_idx + 1 < num_epochs:
            next_val = solve_node(epoch_idx + 1, 0, posterior, delays, min_commit_idx)
            hold_val = DPNodeValue(
                action="HOLD",
                commit_min=next_val.commit_min,
                metrics=next_val.metrics,
                breakdown=next_val.breakdown,
                arrival_pmf=next_val.arrival_pmf,
                raw_legs=next_val.raw_legs,
                branches=next_val.branches,
            )
            candidates.append(("HOLD", hold_val))

        best = _choose_best_action(candidates)
        memo[cache_key] = best
        return best

    root_val = solve_node(0, 0, compiled.posterior, compiled.leg_additive_delays, 0)

    epoch_states: list[list[tuple[float, np.ndarray, dict[str, int]]]] = []
    cur_states: list[tuple[float, np.ndarray, dict[str, int]]] = [
        (1.0, compiled.posterior, dict(compiled.leg_additive_delays))
    ]
    for t_min in epochs:
        for sig in signals_at_epoch.get(t_min, ()):
            next_states: list[tuple[float, np.ndarray, dict[str, int]]] = []
            for prob_s, post_s, delays_s in cur_states:
                pred = post_s @ sig.coupled
                for m_idx in range(len(sig.values)):
                    p_y = float(pred[m_idx])
                    if p_y <= 0.0:
                        continue
                    y_val = int(sig.values[m_idx])
                    c_post = bayes_update(post_s, [sig.coupled[:, m_idx]])
                    if sig.add_to_leg_id is not None and y_val > 0:
                        c_del = dict(delays_s)
                        c_del[sig.add_to_leg_id] = c_del.get(sig.add_to_leg_id, 0) + y_val
                    else:
                        c_del = delays_s
                    next_states.append((prob_s * p_y, c_post, c_del))
            cur_states = next_states
        epoch_states.append(cur_states)

    forced_values = [
        solve_node(0, 0, compiled.posterior, compiled.leg_additive_delays, k_idx)
        for k_idx in range(num_epochs)
    ]
    return root_val, forced_values, epoch_states


def _find_exact_cliff_minute(
    trip: Trip,
    compiled: CompiledObservations,
    epochs: tuple[int, ...],
    forced_values: list[DPNodeValue],
    future_signals: tuple[SignalSpec, ...],
    pool: VariantPool,
) -> int | None:
    """Find earliest reachable minute b where W(b) - W(b - 1) > 1e-9, returning b - 1."""
    for k_idx in range(1, len(epochs)):
        prev_t = epochs[k_idx - 1]
        curr_t = epochs[k_idx]
        prev_loss = forced_values[k_idx - 1].metrics.expected_loss_cny
        curr_loss = forced_values[k_idx].metrics.expected_loss_cny
        if curr_loss - prev_loss > DECISION_TIE_ATOL_CNY:
            if curr_t == prev_t + 1:
                return prev_t
            # Exact binary search for adjacent boundary b in (prev_t, curr_t] (no prev_t fallback)
            lo = prev_t
            hi = curr_t
            while hi - lo > 1:
                mid = (lo + hi) // 2
                probe_epochs = tuple(sorted(set(epochs) | {mid}))
                mid_idx = probe_epochs.index(mid)
                _, probe_forced, _ = _solve_bellman_over_epochs(
                    trip, compiled, probe_epochs, future_signals, pool
                )
                mid_loss = probe_forced[mid_idx].metrics.expected_loss_cny
                if mid_loss - prev_loss > DECISION_TIE_ATOL_CNY:
                    hi = mid
                else:
                    lo = mid
            return hi - 1
    return None


def solve_optimal_stopping(
    trip: Trip,
    compiled: CompiledObservations,
    *,
    kappa: float,
) -> StoppingSolution:
    """Solve the exact fee-cliff optimal stopping DP and build Policy, Curve, and OPTIMAL result."""
    future_signals = extract_future_signals(trip, compiled, kappa=kappa)
    validate_signal_tree_size(future_signals, compiled.posterior)

    epochs = build_decision_epochs(trip, future_signals)
    num_epochs = len(epochs)
    pool = VariantPool(trip, compiled, kappa=kappa)

    root_val, forced_values, epoch_states = _solve_bellman_over_epochs(
        trip, compiled, epochs, future_signals, pool
    )

    phys_after_epoch: list[tuple[SignalSpec, ...]] = [
        tuple(s for s in future_signals if s.add_to_leg_id is not None and s.at_min > t_min)
        for t_min in epochs
    ]

    curve_points: list[CurvePoint] = []
    for k_idx, t_min in enumerate(epochs):
        w_val = forced_values[k_idx]
        states_k = epoch_states[k_idx]
        unresolved_phys = phys_after_epoch[k_idx]

        act_vals: list[ActionValue] = []
        for act in STATIC_ACTIONS:
            if not is_static_action_feasible(trip, compiled, act, t_min):
                continue
            w_m = [
                (
                    prob_s,
                    evaluate_committed_action(
                        trip,
                        act,
                        t_min,
                        post_s,
                        del_s,
                        pool=pool,
                        unresolved_physical_signals=unresolved_phys,
                    ).metrics,
                )
                for prob_s, post_s, del_s in states_k
            ]
            act_vals.append(ActionValue(action=act, metrics=mix_metrics(w_m)))

        if k_idx + 1 < num_epochs:
            act_vals.append(ActionValue(action="HOLD", metrics=forced_values[k_idx + 1].metrics))

        fee_cny, fare_delta_cny, hotel_fee_cny = curve_schedule_fees(trip, t_min)
        curve_points.append(
            CurvePoint(
                at=from_minute(t_min, trip.origin_at),
                fee_cny=fee_cny,
                fare_delta_cny=fare_delta_cny,
                hotel_cancel_fee_cny=hotel_fee_cny,
                optimal=w_val.metrics,
                action_values=tuple(act_vals),
                branches=w_val.branches,
            )
        )

    decision_cliff_min = _find_exact_cliff_minute(
        trip, compiled, epochs, forced_values, future_signals, pool
    )
    decision_cliff_at = (
        from_minute(decision_cliff_min, trip.origin_at)
        if decision_cliff_min is not None
        else None
    )
    recommendation = _map_recommendation(root_val.action, decision_cliff_at)

    now_min = epochs[0]
    unresolved_root_phys = phys_after_epoch[0]
    hold_now = evaluate_committed_action(
        trip,
        "HOLD_FOREVER",
        now_min,
        compiled.posterior,
        compiled.leg_additive_delays,
        pool=pool,
        unresolved_physical_signals=unresolved_root_phys,
    )
    savings_vs_hold = hold_now.metrics.expected_loss_cny - root_val.metrics.expected_loss_cny

    savings_vs_panic: float | None = None
    if is_static_action_feasible(trip, compiled, "REBOOK_BACKUP", now_min):
        panic_now = evaluate_committed_action(
            trip,
            "REBOOK_BACKUP",
            now_min,
            compiled.posterior,
            compiled.leg_additive_delays,
            pool=pool,
            unresolved_physical_signals=unresolved_root_phys,
        )
        savings_vs_panic = (
            panic_now.metrics.expected_loss_cny - root_val.metrics.expected_loss_cny
        )

    policy = Policy(
        action=root_val.action,
        recommendation=recommendation,
        decision_cliff_at=decision_cliff_at,
        metrics=root_val.metrics,
        savings_vs_hold_cny=savings_vs_hold,
        savings_vs_panic_cny=savings_vs_panic,
        branches=root_val.branches,
    )

    optimal_strategy = StrategyResult(
        strategy="OPTIMAL",
        metrics=root_val.metrics,
        breakdown=root_val.breakdown,
        arrival_pmf=pmf_to_arrival_points(root_val.arrival_pmf, trip.origin_at),
        legs=raw_legs_to_dto(root_val.raw_legs, trip.origin_at),
    )

    return StoppingSolution(
        policy=policy,
        curve=tuple(curve_points),
        optimal_strategy=optimal_strategy,
        epochs=epochs,
        future_signals=future_signals,
        variant_pool=pool,
        root_commit_min=root_val.commit_min,
    )
