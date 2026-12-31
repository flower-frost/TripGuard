"""Reproducible synthetic benchmark runner (seed=20261231, N=20,000 MC, 4 Golden + 400 Stress).

Usage:
    python -m benchmarks.run_benchmarks --seed 20261231
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.scenarios import GOLDEN_EXPECTED, SCENARIO_IDS, get_scenario_definition  # noqa: E402

from tripguard.contracts import (  # noqa: E402
    Action,
    BenchmarkResponse,
    BenchmarkRow,
    Branch,
    ContinuousLeg,
    Leg,
    ScheduledLeg,
    Trip,
)
from tripguard.engine import (  # noqa: E402
    StoppingSolution,
    VariantPool,
    bayes_update,
    compile_observations,
    coupled_law_sparse,
    evaluate_committed_action,
    extract_future_signals,
    is_static_action_feasible,
    propagate_naive_linear,
    solve_optimal_stopping,
    to_minute,
)

DEFAULT_SEED = 20261231
DEFAULT_MC_SAMPLES = 20000
DEFAULT_RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"


@dataclass(frozen=True)
class MCOutcome:
    on_time_prob: float
    strand_prob: float


def generate_stress_trips(seed: int = DEFAULT_SEED, count: int = 400) -> list[Trip]:
    """Deterministic 400-scenario stress generator locked in docs/math_model.md §8.3."""
    golden_trips = [get_scenario_definition(sid).trip for sid in SCENARIO_IDS]
    rng = np.random.default_rng(seed)
    trips: list[Trip] = []

    for j in range(count):
        base = golden_trips[j % 4]
        k_pct, shift, loss, premium, hotel, taxi = map(
            int,
            rng.integers([25, -25, 400, 50, 0, 35], [101, 26, 1801, 301, 901, 131]),
        )
        data = base.model_dump(mode="python")
        data["kappa"] = k_pct / 100.0
        data["terms"]["hard_meeting_deadline"] = base.terms.hard_meeting_deadline + timedelta(
            minutes=shift
        )
        loss_dec = Decimal(f"{loss}.00")
        data["terms"]["late_cny"] = loss_dec
        data["terms"]["strand_meeting_cny"] = loss_dec
        data["terms"]["abort_meeting_cny"] = loss_dec
        data["terms"]["hotel_penalty_cny"] = Decimal(f"{hotel}.00")

        if base.rebook is not None:
            orig_reb_fare = base.rebook.line.services[0].fare_cny
            new_reb_fare = orig_reb_fare + Decimal(f"{premium - 100}.00")
            svcs = list(data["rebook"]["line"]["services"])
            svcs[0] = dict(svcs[0])
            svcs[0]["fare_cny"] = new_reb_fare
            data["rebook"]["line"]["services"] = tuple(svcs)

        if base.switch is not None:
            data["switch"]["extra_cny"] = Decimal(f"{taxi}.00")

        trips.append(Trip.model_validate(data))

    return trips


def _sample_regime_discrete(
    rng: np.random.Generator,
    regimes: np.ndarray,
    values: np.ndarray,
    coupled_probs: np.ndarray,
) -> np.ndarray:
    """Vectorized sampling of discrete values given per-sample regime index in {0..4}."""
    n = len(regimes)
    if len(values) == 1:
        return np.full(n, int(values[0]), dtype=np.int64)
    cdf = np.cumsum(coupled_probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(n)
    row_cdfs = cdf[regimes]
    idx = (u[:, None] > row_cdfs).sum(axis=1)
    idx = np.minimum(idx, len(values) - 1)
    return values[idx]


def _legs_for_action(trip: Trip, action: Action) -> tuple[Leg, ...]:
    if action == "REBOOK_BACKUP" and trip.rebook is not None:
        return tuple(
            trip.rebook.line if leg.id == trip.ticket_leg_id else leg for leg in trip.legs
        )
    if action == "SWITCH_FEEDER" and trip.switch is not None:
        return tuple(
            trip.switch.run if leg.id == trip.switch.leg_id else leg for leg in trip.legs
        )
    return trip.legs


def _simulate_legs_mc(
    trip: Trip,
    legs: tuple[Leg, ...],
    regimes: np.ndarray,
    additive_delays: dict[str, int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized MC simulation returning boolean (on_time, stranded) arrays."""
    n_samples = len(regimes)
    horizon = to_minute(trip.horizon_at, trip.origin_at)
    meet_min = to_minute(trip.terms.hard_meeting_deadline, trip.origin_at)
    base_prior = np.asarray(trip.prior, dtype=np.float64)

    times = np.zeros(n_samples, dtype=np.int64)
    stranded = np.zeros(n_samples, dtype=bool)

    for leg in legs:
        if isinstance(leg, ContinuousLeg):
            if leg.start_after is not None:
                sa = to_minute(leg.start_after, trip.origin_at)
                times = np.maximum(times, sa)
            vals, coupled = coupled_law_sparse(leg.duration, base_prior, trip.kappa)
            dur = _sample_regime_discrete(rng, regimes, vals, coupled)
            add_d = additive_delays.get(leg.id, 0)
            times = times + dur + add_d
            stranded |= times > horizon
        elif isinstance(leg, ScheduledLeg):
            boarded = np.zeros(n_samples, dtype=bool)
            next_times = times.copy()
            for svc in leg.services:
                cutoff = min(
                    to_minute(svc.check_in_cutoff, trip.origin_at),
                    to_minute(svc.boarding_close, trip.origin_at),
                )
                arr = to_minute(svc.scheduled_arrival, trip.origin_at)
                q = float(svc.seat_available_prob)
                elig = (~stranded) & (~boarded) & (times <= cutoff)
                if not np.any(elig):
                    continue
                take = elig if q >= 1.0 else elig & (rng.random(n_samples) < q)
                if np.any(take):
                    vals, coupled = coupled_law_sparse(svc.delay, base_prior, trip.kappa)
                    delay_draw = _sample_regime_discrete(rng, regimes[take], vals, coupled)
                    next_times[take] = arr + delay_draw
                    boarded |= take
            stranded |= ~boarded
            times = next_times
            stranded |= times > horizon

    on_time = (~stranded) & (times <= meet_min)
    return on_time, stranded


def simulate_hold_mc(
    trip: Trip,
    posterior: np.ndarray,
    additive_delays: dict[str, int],
    rng: np.random.Generator,
    n_samples: int = DEFAULT_MC_SAMPLES,
) -> MCOutcome:
    """Vectorized Monte Carlo cross-check of HOLD_FOREVER cascade under exact posterior."""
    regimes = rng.choice(5, size=n_samples, p=posterior)
    on_time, stranded = _simulate_legs_mc(trip, trip.legs, regimes, additive_delays, rng)
    return MCOutcome(
        on_time_prob=float(on_time.mean()),
        strand_prob=float(stranded.mean()),
    )


def simulate_policy_mc(
    trip: Trip,
    sol: StoppingSolution,
    posterior: np.ndarray,
    additive_delays: dict[str, int],
    rng: np.random.Generator,
    n_samples: int = DEFAULT_MC_SAMPLES,
) -> MCOutcome:
    """Independently simulate the optimal stopping policy (including signal branches) in MC."""
    pol = sol.policy
    if pol.action == "ABORT_MIN_LOSS":
        return MCOutcome(on_time_prob=0.0, strand_prob=0.0)

    regimes = rng.choice(5, size=n_samples, p=posterior)
    if not pol.branches:
        act: Action = "HOLD_FOREVER" if pol.action == "HOLD" else pol.action
        eff_delays = (
            {k: v for k, v in additive_delays.items() if trip.switch is None or k != trip.switch.leg_id}
            if act == "SWITCH_FEEDER"
            else additive_delays
        )
        on_time, stranded = _simulate_legs_mc(
            trip, _legs_for_action(trip, act), regimes, eff_delays, rng
        )
        return MCOutcome(on_time_prob=float(on_time.mean()), strand_prob=float(stranded.mean()))

    # Sample future signal outcomes conditional on sampled regimes and dispatch branch actions
    base_prior = np.asarray(trip.prior, dtype=np.float64)
    signals_by_id = {sig.id: sig for sig in trip.signals}
    on_time = np.zeros(n_samples, dtype=bool)
    stranded = np.zeros(n_samples, dtype=bool)

    def _run_branches(
        mask_idx: np.ndarray,
        branches: tuple[Branch, ...],
        cur_delays: dict[str, int],
    ) -> None:
        if len(mask_idx) == 0 or not branches:
            return
        sig = signals_by_id[branches[0].signal_id]
        vals, coupled = coupled_law_sparse(sig.law, base_prior, trip.kappa)
        drawn = _sample_regime_discrete(rng, regimes[mask_idx], vals, coupled)
        for br in branches:
            sub = mask_idx[drawn == br.value]
            if len(sub) == 0:
                continue
            sub_delays = dict(cur_delays)
            if sig.add_to_leg_id is not None and br.value > 0:
                sub_delays[sig.add_to_leg_id] = sub_delays.get(sig.add_to_leg_id, 0) + br.value
            if br.children:
                _run_branches(sub, br.children, sub_delays)
            elif br.action == "ABORT_MIN_LOSS":
                continue
            else:
                eff_act: Action = "HOLD_FOREVER" if br.action == "HOLD" else br.action
                eff_del = (
                    {
                        k: v
                        for k, v in sub_delays.items()
                        if trip.switch is None or k != trip.switch.leg_id
                    }
                    if eff_act == "SWITCH_FEEDER"
                    else sub_delays
                )
                sub_on, sub_st = _simulate_legs_mc(
                    trip, _legs_for_action(trip, eff_act), regimes[sub], eff_del, rng
                )
                on_time[sub] = sub_on
                stranded[sub] = sub_st

    _run_branches(np.arange(n_samples, dtype=np.int64), pol.branches, additive_delays)
    return MCOutcome(on_time_prob=float(on_time.mean()), strand_prob=float(stranded.mean()))


def _compute_brier_and_ece(preds: list[float], empiricals: list[float]) -> tuple[float, float]:
    """Compute cohort-level Brier score and 10-bin ECE against MC empirical outcomes."""
    p_arr = np.asarray(preds, dtype=np.float64)
    y_arr = np.asarray(empiricals, dtype=np.float64)
    brier = float(np.mean((p_arr - y_arr) ** 2 + y_arr * (1.0 - y_arr)))

    ece = 0.0
    n = len(p_arr)
    for b in range(10):
        low = b / 10.0
        high = (b + 1) / 10.0
        mask = (p_arr >= low) & (p_arr <= high) if b == 9 else (p_arr >= low) & (p_arr < high)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_arr[mask].mean()) - float(y_arr[mask].mean()))
    return brier, float(ece)


def evaluate_policy_tree_under_true_model(
    trip: Trip,
    chosen_sol: StoppingSolution,
    compiled_true,
) -> float:
    """Evaluate the actual policy tree (including deferred commits & branches) under the true model."""
    now_min = to_minute(trip.now, trip.origin_at)
    future_true = extract_future_signals(trip, compiled_true, kappa=trip.kappa)
    signals_by_id = {sig.signal_id: sig for sig in future_true}
    pool_true = VariantPool(trip, compiled_true, kappa=trip.kappa)

    pol = chosen_sol.policy
    if not pol.branches:
        # Unconditional commitment (possibly deferred to root_commit_min > now_min)
        commit_min = chosen_sol.root_commit_min if chosen_sol.root_commit_min is not None else now_min
        if pol.action == "HOLD":
            # Find the actual committed action at commit_min in the chosen solution's curve
            act: Action = "HOLD_FOREVER"
            for pt in chosen_sol.curve:
                if to_minute(pt.at, trip.origin_at) == commit_min:
                    # Pick lowest-loss feasible static action at commit_min
                    static_av = [av for av in pt.action_values if av.action != "HOLD"]
                    if static_av:
                        act = min(static_av, key=lambda av: av.metrics.expected_loss_cny).action
                    break
        else:
            act = pol.action
        unresolved_phys = tuple(
            s for s in future_true if s.add_to_leg_id is not None and s.at_min > commit_min
        )
        return evaluate_committed_action(
            trip,
            act,
            commit_min,
            compiled_true.posterior,
            compiled_true.leg_additive_delays,
            pool=pool_true,
            unresolved_physical_signals=unresolved_phys,
        ).metrics.expected_loss_cny

    def _eval_branches(
        branches: tuple[Branch, ...],
        post: np.ndarray,
        delays: dict[str, int],
    ) -> float:
        sig = signals_by_id[branches[0].signal_id]
        pred = post @ sig.coupled
        total = 0.0
        for br in branches:
            match = np.flatnonzero(sig.values == br.value)
            if len(match) == 0:
                continue
            m_idx = int(match[0])
            p_y = float(pred[m_idx])
            if p_y <= 0.0:
                continue
            c_post = bayes_update(post, [sig.coupled[:, m_idx]])
            if sig.add_to_leg_id is not None and br.value > 0:
                c_del = dict(delays)
                c_del[sig.add_to_leg_id] = c_del.get(sig.add_to_leg_id, 0) + br.value
            else:
                c_del = delays
            if br.children:
                total += p_y * _eval_branches(br.children, c_post, c_del)
            else:
                act: Action = "HOLD_FOREVER" if br.action == "HOLD" else br.action
                unresolved_phys = tuple(
                    s for s in future_true if s.add_to_leg_id is not None and s.at_min > sig.at_min
                )
                total += p_y * evaluate_committed_action(
                    trip,
                    act,
                    sig.at_min,
                    c_post,
                    c_del,
                    pool=pool_true,
                    unresolved_physical_signals=unresolved_phys,
                ).metrics.expected_loss_cny
        return total

    return _eval_branches(pol.branches, compiled_true.posterior, compiled_true.leg_additive_delays)


def _evaluate_cohort(
    cohort_name: str,
    trips: list[Trip],
    rng: np.random.Generator,
    mc_samples: int,
) -> tuple[list[BenchmarkRow], float, float, float, int, int]:
    """Evaluate all baselines & optimal stopping on a cohort of trips."""
    n = len(trips)
    naive_losses: list[float] = []
    naive_on_times: list[float] = []
    k0_policy_losses: list[float] = []
    k0_on_times: list[float] = []
    hold_losses: list[float] = []
    hold_on_times: list[float] = []
    hold_strands: list[float] = []
    panic_losses: list[float] = []
    opt_losses: list[float] = []
    opt_on_times: list[float] = []
    opt_strands: list[float] = []
    mc_hold_on_times: list[float] = []
    mc_opt_on_times: list[float] = []

    max_mass_err = 0.0
    max_mc_on_err = 0.0
    max_mc_strand_err = 0.0
    k0_flips = 0
    worse_than_best = 0

    for trip in trips:
        now_min = to_minute(trip.now, trip.origin_at)
        meet_min = to_minute(trip.terms.hard_meeting_deadline, trip.origin_at)

        compiled = compile_observations(trip, kappa_override=trip.kappa)
        sol = solve_optimal_stopping(trip, compiled, kappa=trip.kappa)
        pool = sol.variant_pool
        base_c = pool.get_base(compiled.leg_additive_delays)
        max_mass_err = max(max_mass_err, base_c.cascade_template.max_mass_error)
        unresolved_phys = tuple(s for s in sol.future_signals if s.add_to_leg_id is not None)

        hold_out = evaluate_committed_action(
            trip,
            "HOLD_FOREVER",
            now_min,
            compiled.posterior,
            compiled.leg_additive_delays,
            pool=pool,
            unresolved_physical_signals=unresolved_phys,
        )
        if is_static_action_feasible(trip, compiled, "REBOOK_BACKUP", now_min):
            panic_out = evaluate_committed_action(
                trip,
                "REBOOK_BACKUP",
                now_min,
                compiled.posterior,
                compiled.leg_additive_delays,
                pool=pool,
                unresolved_physical_signals=unresolved_phys,
            )
            panic_loss = panic_out.metrics.expected_loss_cny
        else:
            panic_loss = hold_out.metrics.expected_loss_cny

        opt_loss = sol.policy.metrics.expected_loss_cny
        best_static = min(hold_out.metrics.expected_loss_cny, panic_loss)
        if opt_loss > best_static + 1e-9:
            worse_than_best += 1

        # Naive linear sum baseline
        naive_pmf, naive_strand = propagate_naive_linear(
            trip, compiled.posterior, compiled.leg_additive_delays
        )
        naive_on = float(naive_pmf[: min(meet_min + 1, len(naive_pmf))].sum())
        naive_late = max(0.0, 1.0 - naive_on - naive_strand)
        orig_fare = float(
            next(
                leg.services[0].fare_cny
                for leg in trip.legs
                if leg.id == trip.ticket_leg_id and isinstance(leg, ScheduledLeg)
            )
        )
        naive_loss = float(trip.terms.late_cny) * naive_late + (
            float(trip.terms.strand_meeting_cny)
            + float(trip.terms.overnight_cny)
            + orig_fare
            + float(trip.terms.hotel_penalty_cny)
        ) * naive_strand

        # Independent kappa=0 baseline (evaluating its actual decision tree under the true model)
        compiled_k0 = compile_observations(trip, kappa_override=0.0)
        sol_k0 = solve_optimal_stopping(trip, compiled_k0, kappa=0.0)
        k0_hold = evaluate_committed_action(
            trip,
            "HOLD_FOREVER",
            now_min,
            compiled_k0.posterior,
            compiled_k0.leg_additive_delays,
            pool=sol_k0.variant_pool,
            unresolved_physical_signals=tuple(
                s for s in sol_k0.future_signals if s.add_to_leg_id is not None
            ),
        )
        if sol_k0.policy.action != sol.policy.action:
            k0_flips += 1
        k0_true_loss = evaluate_policy_tree_under_true_model(trip, sol_k0, compiled)

        # Independent MC verification for BOTH HOLD_FOREVER and OPTIMAL policy
        mc_hold = simulate_hold_mc(
            trip,
            compiled.posterior,
            compiled.leg_additive_delays,
            rng,
            n_samples=mc_samples,
        )
        mc_opt = simulate_policy_mc(
            trip,
            sol,
            compiled.posterior,
            compiled.leg_additive_delays,
            rng,
            n_samples=mc_samples,
        )
        max_mc_on_err = max(
            max_mc_on_err,
            abs(hold_out.metrics.on_time_prob - mc_hold.on_time_prob),
            abs(sol.policy.metrics.on_time_prob - mc_opt.on_time_prob),
        )
        max_mc_strand_err = max(
            max_mc_strand_err,
            abs(hold_out.metrics.strand_prob - mc_hold.strand_prob),
            abs(sol.policy.metrics.strand_prob - mc_opt.strand_prob),
        )

        naive_losses.append(naive_loss)
        naive_on_times.append(naive_on)
        k0_on_times.append(k0_hold.metrics.on_time_prob)
        k0_policy_losses.append(k0_true_loss)
        hold_losses.append(hold_out.metrics.expected_loss_cny)
        hold_on_times.append(hold_out.metrics.on_time_prob)
        hold_strands.append(hold_out.metrics.strand_prob)
        panic_losses.append(panic_loss)
        opt_losses.append(opt_loss)
        opt_on_times.append(sol.policy.metrics.on_time_prob)
        opt_strands.append(sol.policy.metrics.strand_prob)
        mc_hold_on_times.append(mc_hold.on_time_prob)
        mc_opt_on_times.append(mc_opt.on_time_prob)

    brier_naive, ece_naive = _compute_brier_and_ece(naive_on_times, mc_hold_on_times)
    brier_k0, ece_k0 = _compute_brier_and_ece(k0_on_times, mc_hold_on_times)
    brier_hold, ece_hold = _compute_brier_and_ece(hold_on_times, mc_hold_on_times)
    brier_opt, ece_opt = _compute_brier_and_ece(opt_on_times, mc_opt_on_times)

    mean_hold_loss = float(np.mean(hold_losses))
    mean_k0_loss = float(np.mean(k0_policy_losses))
    mean_panic_loss = float(np.mean(panic_losses))
    mean_opt_loss = float(np.mean(opt_losses))

    cohort_lit = "golden" if cohort_name == "golden" else "stress"
    rows = [
        BenchmarkRow(
            cohort=cohort_lit,
            model="naive_linear_sum",
            sample_count=n,
            mean_loss_cny=float(np.mean(naive_losses)),
            mean_on_time_prob=float(np.mean(naive_on_times)),
            mean_strand_prob=0.0,
            brier=brier_naive,
            ece=ece_naive,
            mean_saving_cny=None,
        ),
        BenchmarkRow(
            cohort=cohort_lit,
            model="independent_kappa_0",
            sample_count=n,
            mean_loss_cny=mean_k0_loss,
            mean_on_time_prob=float(np.mean(k0_on_times)),
            mean_strand_prob=None,
            brier=brier_k0,
            ece=ece_k0,
            mean_saving_cny=mean_hold_loss - mean_k0_loss,
        ),
        BenchmarkRow(
            cohort=cohort_lit,
            model="hold_forever",
            sample_count=n,
            mean_loss_cny=mean_hold_loss,
            mean_on_time_prob=float(np.mean(hold_on_times)),
            mean_strand_prob=float(np.mean(hold_strands)),
            brier=brier_hold,
            ece=ece_hold,
            mean_saving_cny=0.0,
        ),
        BenchmarkRow(
            cohort=cohort_lit,
            model="panic_rebook_now",
            sample_count=n,
            mean_loss_cny=mean_panic_loss,
            mean_on_time_prob=None,
            mean_strand_prob=None,
            brier=None,
            ece=None,
            mean_saving_cny=mean_hold_loss - mean_panic_loss,
        ),
        BenchmarkRow(
            cohort=cohort_lit,
            model="fee_cliff_optimal_stopping",
            sample_count=n,
            mean_loss_cny=mean_opt_loss,
            mean_on_time_prob=float(np.mean(opt_on_times)),
            mean_strand_prob=float(np.mean(opt_strands)),
            brier=brier_opt,
            ece=ece_opt,
            mean_saving_cny=mean_hold_loss - mean_opt_loss,
        ),
    ]
    return rows, max_mass_err, max_mc_on_err, max_mc_strand_err, k0_flips, worse_than_best


def verify_golden_regression() -> None:
    """Assert all 4 Golden Cases match GOLDEN_EXPECTED within locked tolerances."""
    for sid in SCENARIO_IDS:
        sc = get_scenario_definition(sid)
        trip = sc.trip
        comp = compile_observations(trip)
        sol = solve_optimal_stopping(trip, comp, kappa=trip.kappa)
        exp = GOLDEN_EXPECTED[sid]
        pol = sol.policy
        cliff_min = (
            to_minute(pol.decision_cliff_at, trip.origin_at)
            if pol.decision_cliff_at is not None
            else None
        )
        assert pol.recommendation == exp.recommendation, (
            f"{sid}: rec {pol.recommendation} != {exp.recommendation}"
        )
        assert cliff_min == exp.decision_cliff_offset, (
            f"{sid}: cliff {cliff_min} != {exp.decision_cliff_offset}"
        )
        assert abs(pol.metrics.expected_loss_cny - exp.expected_loss_cny) < 1e-6, (
            f"{sid}: loss {pol.metrics.expected_loss_cny} != {exp.expected_loss_cny}"
        )
        assert abs(pol.metrics.on_time_prob - exp.on_time_prob) < 1e-8, (
            f"{sid}: on_time {pol.metrics.on_time_prob} != {exp.on_time_prob}"
        )
        assert abs(pol.metrics.strand_prob - exp.strand_prob) < 1e-8, (
            f"{sid}: strand {pol.metrics.strand_prob} != {exp.strand_prob}"
        )
        assert abs(pol.metrics.abort_prob - exp.abort_prob) < 1e-8, (
            f"{sid}: abort {pol.metrics.abort_prob} != {exp.abort_prob}"
        )


def _render_markdown_report(
    summary: BenchmarkResponse,
    *,
    k0_stress_flips: int,
    stress_worse: int,
) -> str:
    lines = [
        "# TripGuard Synthetic Benchmark Report",
        "",
        f"- **Seed**: `{summary.seed}`",
        f"- **Monte Carlo Samples**: `{summary.monte_carlo_n:,}` per scenario",
        f"- **Cohorts**: `{summary.golden_count}` Golden Cases + `{summary.stress_count}` Stress Scenarios (`synthetic=True`)",
        f"- **Max Mass Conservation Error**: `{summary.max_mass_error:.3e}` (`< 1e-12`)",
        f"- **Max MC On-Time Error**: `{summary.max_mc_on_time_error:.6f}` (`< 0.015`)",
        f"- **Max MC Strand Error**: `{summary.max_mc_strand_error:.6f}` (`< 0.015`)",
        f"- **Stress `kappa=0` Policy Flips**: `{k0_stress_flips}/{summary.stress_count}`",
        f"- **Optimal DP Worse Than Best Static Baseline**: `{stress_worse}/{summary.stress_count}`",
        "",
        "| Cohort | Model | Mean Loss (¥) | Mean On-Time | Brier ↓ | ECE₁₀ ↓ | Mean Saving vs Hold (¥) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.rows:
        loss_s = f"{row.mean_loss_cny:.2f}" if row.mean_loss_cny is not None else "—"
        on_s = f"{row.mean_on_time_prob * 100:.2f}%" if row.mean_on_time_prob is not None else "—"
        brier_s = f"{row.brier:.6f}" if row.brier is not None else "—"
        ece_s = f"{row.ece:.6f}" if row.ece is not None else "—"
        sav_s = f"{row.mean_saving_cny:.2f}" if row.mean_saving_cny is not None else "—"
        lines.append(
            f"| {row.cohort} ({row.sample_count}) | `{row.model}` | {loss_s} | {on_s} | {brier_s} | {ece_s} | {sav_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_benchmarks(
    *,
    seed: int = DEFAULT_SEED,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    output_dir: Path | None = None,
    save: bool = True,
) -> BenchmarkResponse:
    """Execute canonical Golden regression, 400-scenario stress suite, and MC verification."""
    if seed != DEFAULT_SEED or mc_samples != DEFAULT_MC_SAMPLES:
        raise ValueError(
            f"Canonical benchmark requires seed={DEFAULT_SEED} and mc_samples={DEFAULT_MC_SAMPLES}, "
            f"got seed={seed}, mc_samples={mc_samples}"
        )

    verify_golden_regression()

    golden_trips = [get_scenario_definition(sid).trip for sid in SCENARIO_IDS]
    stress_trips = generate_stress_trips(seed=seed, count=400)

    mc_rng = np.random.default_rng(seed)
    g_rows, g_mass, g_on_err, g_st_err, _, g_worse = _evaluate_cohort(
        "golden", golden_trips, mc_rng, mc_samples
    )
    s_rows, s_mass, s_on_err, s_st_err, s_flips, s_worse = _evaluate_cohort(
        "stress", stress_trips, mc_rng, mc_samples
    )

    assert g_worse == 0, f"Golden optimal DP worse than baseline {g_worse} times"
    assert s_worse == 0, f"Stress optimal DP worse than baseline {s_worse} times"
    max_mass_err = max(g_mass, s_mass)
    max_mc_on_err = max(g_on_err, s_on_err)
    max_mc_strand_err = max(g_st_err, s_st_err)
    assert max_mass_err < 1e-12, f"Mass conservation error {max_mass_err} >= 1e-12"
    assert max_mc_on_err < 0.015, f"MC on-time error {max_mc_on_err} >= 0.015"
    assert max_mc_strand_err < 0.015, f"MC strand error {max_mc_strand_err} >= 0.015"

    summary = BenchmarkResponse(
        seed=DEFAULT_SEED,
        monte_carlo_n=DEFAULT_MC_SAMPLES,
        golden_count=4,
        stress_count=400,
        synthetic=True,
        rows=tuple(g_rows + s_rows),
        max_mass_error=max_mass_err,
        max_mc_on_time_error=max_mc_on_err,
        max_mc_strand_error=max_mc_strand_err,
    )

    if save:
        out_dir = output_dir or DEFAULT_RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            summary.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (out_dir / "report.md").write_text(
            _render_markdown_report(
                summary,
                k0_stress_flips=s_flips,
                stress_worse=s_worse,
            ),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TripGuard reproducible synthetic benchmarks.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mc-samples", type=int, default=DEFAULT_MC_SAMPLES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    summary = run_all_benchmarks(
        seed=args.seed,
        mc_samples=args.mc_samples,
        output_dir=args.output_dir,
        save=True,
    )
    print(f"Benchmarks passed (seed={summary.seed}, N={summary.monte_carlo_n}):")
    print(
        f"  max_mass_error={summary.max_mass_error:.3e} | "
        f"max_mc_on_time_error={summary.max_mc_on_time_error:.6f} | "
        f"max_mc_strand_error={summary.max_mc_strand_error:.6f}"
    )
    for row in summary.rows:
        loss = f"{row.mean_loss_cny:.2f}" if row.mean_loss_cny is not None else "-"
        brier = f"{row.brier:.6f}" if row.brier is not None else "-"
        ece = f"{row.ece:.6f}" if row.ece is not None else "-"
        sav = f"{row.mean_saving_cny:.2f}" if row.mean_saving_cny is not None else "-"
        print(
            f"  [{row.cohort:6s}] {row.model:28s} loss={loss:>7s} "
            f"brier={brier:>8s} ece={ece:>8s} save={sav:>7s}"
        )


if __name__ == "__main__":
    main()
