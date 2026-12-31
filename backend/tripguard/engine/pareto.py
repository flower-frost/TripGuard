"""Exact recursive multi-objective Pareto frontier with incremental dominance pruning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tripguard.contracts import Action, Branch, FrontierPoint, Metrics, Strategy, Trip
from tripguard.engine.bayes import bayes_update, to_regime_vector
from tripguard.engine.losses import (
    SignalSpec,
    delays_key,
    evaluate_committed_action,
    is_static_action_feasible,
    mix_metrics,
)
from tripguard.engine.observations import CompiledObservations
from tripguard.engine.pmf import ModelTooLargeEngineError, clamp_prob
from tripguard.engine.stopping import (
    ACTION_PRIORITY,
    STATIC_ACTIONS,
    StoppingSolution,
)

COST_DEDUP_ATOL = 1e-9
PROB_DEDUP_ATOL = 1e-12
MAX_PARETO_INTERMEDIATE_WORK = 4096

ACTION_TO_STRATEGY: dict[Action, Strategy] = {
    "HOLD": "OPTIMAL",
    "HOLD_FOREVER": "HOLD_FOREVER",
    "REBOOK_BACKUP": "REBOOK_BACKUP",
    "SWITCH_FEEDER": "SWITCH_FEEDER",
    "CANCEL_DOWNSTREAM": "CANCEL_DOWNSTREAM",
    "ABORT_MIN_LOSS": "ABORT_MIN_LOSS",
}

STRATEGY_LABELS: dict[Strategy, str] = {
    "HOLD_FOREVER": "Hold Original Ticket",
    "REBOOK_BACKUP": "Rebook Backup Immediately",
    "SWITCH_FEEDER": "Switch Feeder (Taxi Rescue)",
    "CANCEL_DOWNSTREAM": "Cancel Hotel Proactively",
    "ABORT_MIN_LOSS": "Abort & Minimize Loss",
    "OPTIMAL": "Conditional Optimal Stopping",
}

DEFERRED_ACTION_NAMES: dict[Action, str] = {
    "HOLD_FOREVER": "Hold Original Ticket",
    "REBOOK_BACKUP": "Rebook Backup",
    "SWITCH_FEEDER": "Switch Feeder",
    "CANCEL_DOWNSTREAM": "Cancel Hotel",
    "ABORT_MIN_LOSS": "Abort & Minimize Loss",
    "HOLD": "Conditional Policy",
}


@dataclass(frozen=True)
class CandidatePolicy:
    action: Action
    commit_min: int | None
    metrics: Metrics
    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class _PartialCombo:
    """Weighted partial combination of child branch policies for incremental pruning."""

    exp_loss: float
    on_time: float
    strand: float
    abort: float
    weighted_metrics: tuple[tuple[float, Metrics], ...]
    branches: tuple[Branch, ...]


def _objective_tuple(m: Metrics) -> tuple[float, float, float]:
    return (m.expected_loss_cny, -m.on_time_prob, m.strand_prob)


def _dominates_vec(ua: tuple[float, float, float], ub: tuple[float, float, float]) -> bool:
    tols = (COST_DEDUP_ATOL, PROB_DEDUP_ATOL, PROB_DEDUP_ATOL)
    weakly_better = all(ua[i] <= ub[i] + tols[i] for i in range(3))
    strictly_better = any(ua[i] < ub[i] - tols[i] for i in range(3))
    return weakly_better and strictly_better


def _dominates(a: Metrics, b: Metrics) -> bool:
    return _dominates_vec(_objective_tuple(a), _objective_tuple(b))


def _metrics_equal(a: Metrics, b: Metrics) -> bool:
    return (
        abs(a.expected_loss_cny - b.expected_loss_cny) <= COST_DEDUP_ATOL
        and abs(a.on_time_prob - b.on_time_prob) <= PROB_DEDUP_ATOL
        and abs(a.strand_prob - b.strand_prob) <= PROB_DEDUP_ATOL
        and abs(a.abort_prob - b.abort_prob) <= PROB_DEDUP_ATOL
    )


def _candidate_rank(c: CandidatePolicy) -> tuple[int, int]:
    """Prefer immediate static commitments over identical deferred copies."""
    is_deferred = 0 if c.commit_min is not None else 1
    commit_key = c.commit_min if c.commit_min is not None else 10**9
    return (is_deferred, commit_key * 10 + ACTION_PRIORITY[c.action])


def _prune_frontier(candidates: list[CandidatePolicy]) -> list[CandidatePolicy]:
    """Deduplicate identical objective outcomes and keep exact non-dominated policies."""
    ordered = sorted(
        candidates,
        key=lambda c: (
            c.metrics.expected_loss_cny,
            -c.metrics.on_time_prob,
            c.metrics.strand_prob,
            _candidate_rank(c),
        ),
    )

    deduped: list[CandidatePolicy] = []
    for cand in ordered:
        dup = False
        for idx, existing in enumerate(deduped):
            if _metrics_equal(cand.metrics, existing.metrics):
                if _candidate_rank(cand) < _candidate_rank(existing):
                    deduped[idx] = cand
                dup = True
                break
        if not dup:
            deduped.append(cand)

    frontier: list[CandidatePolicy] = []
    for cand in deduped:
        if any(_dominates(other.metrics, cand.metrics) for other in deduped if other is not cand):
            continue
        frontier.append(cand)
    return frontier


def _prune_partials(partials: list[_PartialCombo]) -> list[_PartialCombo]:
    """Incremental exact dominance & duplicate pruning on additive partial objectives (P1-10)."""
    ordered = sorted(partials, key=lambda p: (p.exp_loss, -p.on_time, p.strand))
    deduped: list[_PartialCombo] = []
    for cand in ordered:
        if any(
            abs(cand.exp_loss - ex.exp_loss) <= COST_DEDUP_ATOL
            and abs(cand.on_time - ex.on_time) <= PROB_DEDUP_ATOL
            and abs(cand.strand - ex.strand) <= PROB_DEDUP_ATOL
            and abs(cand.abort - ex.abort) <= PROB_DEDUP_ATOL
            for ex in deduped
        ):
            continue
        deduped.append(cand)

    surviving: list[_PartialCombo] = []
    for cand in deduped:
        uc = (cand.exp_loss, -cand.on_time, cand.strand)
        if any(
            _dominates_vec((other.exp_loss, -other.on_time, other.strand), uc)
            for other in deduped
            if other is not cand
        ):
            continue
        surviving.append(cand)
    return surviving


def compute_pareto_frontier(
    trip: Trip,
    compiled: CompiledObservations,
    solution: StoppingSolution,
    *,
    kappa: float,
) -> tuple[FrontierPoint, ...]:
    """Compute the exact non-dominated frontier minimizing (J, -p_on, p_strand)."""
    del kappa  # variant_pool is already bound to effective kappa
    epochs = solution.epochs
    num_epochs = len(epochs)
    now_min = epochs[0]
    pool = solution.variant_pool

    signals_at_epoch: dict[int, tuple[SignalSpec, ...]] = {}
    for sig in solution.future_signals:
        signals_at_epoch[sig.at_min] = signals_at_epoch.get(sig.at_min, ()) + (sig,)

    phys_after_epoch: list[tuple[SignalSpec, ...]] = [
        tuple(s for s in solution.future_signals if s.add_to_leg_id is not None and s.at_min > t_min)
        for t_min in epochs
    ]

    memo: dict[tuple[int, int, bytes, tuple[tuple[str, int], ...]], list[CandidatePolicy]] = {}

    def solve_pareto(
        epoch_idx: int,
        sig_sub_idx: int,
        posterior: np.ndarray,
        delays: dict[str, int],
    ) -> list[CandidatePolicy]:
        t_min = epochs[epoch_idx]
        d_key = delays_key(delays)
        key = (epoch_idx, sig_sub_idx, posterior.tobytes(), d_key)
        if key in memo:
            return memo[key]

        epoch_sigs = signals_at_epoch.get(t_min, ())
        if sig_sub_idx < len(epoch_sigs):
            sig = epoch_sigs[sig_sub_idx]
            pred = posterior @ sig.coupled
            child_groups: list[tuple[int, float, np.ndarray, list[CandidatePolicy]]] = []

            for m_idx in range(len(sig.values)):
                p_y = float(pred[m_idx])
                if p_y <= 0.0:
                    continue
                y_val = int(sig.values[m_idx])
                c_post = bayes_update(posterior, [sig.coupled[:, m_idx]])
                if sig.add_to_leg_id is not None and y_val > 0:
                    c_del = dict(delays)
                    c_del[sig.add_to_leg_id] = c_del.get(sig.add_to_leg_id, 0) + y_val
                else:
                    c_del = delays
                c_frontier = solve_pareto(epoch_idx, sig_sub_idx + 1, c_post, c_del)
                child_groups.append((y_val, p_y, c_post, c_frontier))

            # Incremental merge + dominance pruning after EVERY child (prevents exponential blowup)
            partial: list[_PartialCombo] = [
                _PartialCombo(0.0, 0.0, 0.0, 0.0, (), ())
            ]
            for y_val, p_y, c_post, c_frontier in child_groups:
                if len(partial) * len(c_frontier) > MAX_PARETO_INTERMEDIATE_WORK:
                    raise ModelTooLargeEngineError(
                        "Pareto policy frontier intermediate work exceeds safe limit"
                    )
                next_partial: list[_PartialCombo] = []
                for p_combo in partial:
                    for c_pol in c_frontier:
                        br = Branch(
                            signal_id=sig.signal_id,
                            value=y_val,
                            probability=clamp_prob(p_y),
                            posterior=to_regime_vector(c_post),
                            action=c_pol.action,
                            metrics=c_pol.metrics,
                            children=c_pol.branches,
                        )
                        next_partial.append(
                            _PartialCombo(
                                exp_loss=p_combo.exp_loss + p_y * c_pol.metrics.expected_loss_cny,
                                on_time=p_combo.on_time + p_y * c_pol.metrics.on_time_prob,
                                strand=p_combo.strand + p_y * c_pol.metrics.strand_prob,
                                abort=p_combo.abort + p_y * c_pol.metrics.abort_prob,
                                weighted_metrics=p_combo.weighted_metrics
                                + ((p_y, c_pol.metrics),),
                                branches=p_combo.branches + (br,),
                            )
                        )
                partial = _prune_partials(next_partial)

            combined = [
                CandidatePolicy(
                    action="HOLD",
                    commit_min=None,
                    metrics=mix_metrics(list(p_combo.weighted_metrics)),
                    branches=p_combo.branches,
                )
                for p_combo in partial
            ]
            pruned = _prune_frontier(combined)
            memo[key] = pruned
            return pruned

        unresolved_phys = phys_after_epoch[epoch_idx]
        candidates: list[CandidatePolicy] = []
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
                CandidatePolicy(
                    action=act,
                    commit_min=t_min,
                    metrics=integ.metrics,
                    branches=(),
                )
            )

        if epoch_idx + 1 < num_epochs:
            future_front = solve_pareto(epoch_idx + 1, 0, posterior, delays)
            for pol in future_front:
                candidates.append(
                    CandidatePolicy(
                        action="HOLD" if pol.branches else pol.action,
                        commit_min=None if pol.branches else pol.commit_min,
                        metrics=pol.metrics,
                        branches=pol.branches,
                    )
                )

        pruned = _prune_frontier(candidates)
        memo[key] = pruned
        return pruned

    raw_frontier = solve_pareto(0, 0, compiled.posterior, compiled.leg_additive_delays)

    points: list[FrontierPoint] = []
    used_ids: set[str] = set()
    dynamic_idx = 0
    for pol in raw_frontier:
        is_deferred_static = (
            not pol.branches
            and pol.commit_min is not None
            and pol.commit_min > now_min
            and pol.action != "HOLD_FOREVER"
        )
        if pol.branches:
            strat: Strategy = "OPTIMAL"
            dynamic_idx += 1
            pid = f"policy_optimal_{dynamic_idx}"
            label = (
                "Optimal Stopping Policy"
                if _metrics_equal(pol.metrics, solution.policy.metrics)
                else f"Conditional Policy #{dynamic_idx}"
            )
        elif is_deferred_static:
            strat = "OPTIMAL"
            assert pol.commit_min is not None
            pid = f"policy_deferred_{pol.action.lower()}_{pol.commit_min}"
            label = f"Deferred {DEFERRED_ACTION_NAMES[pol.action]} (+{pol.commit_min}m)"
        else:
            strat = ACTION_TO_STRATEGY[pol.action]
            base_id = f"policy_{strat.lower()}"
            pid = base_id
            suffix = 2
            while pid in used_ids:
                pid = f"{base_id}_{suffix}"
                suffix += 1
            label = STRATEGY_LABELS[strat]

        used_ids.add(pid)
        points.append(
            FrontierPoint(
                policy_id=pid,
                label=label,
                strategy=strat,
                metrics=pol.metrics,
                branches=pol.branches,
            )
        )
    return tuple(points)
