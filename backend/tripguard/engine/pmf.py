"""1-minute discrete PMF grid utilities, exact convolution, and mass conservation."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from tripguard.contracts import ArrivalPoint, Law

MASS_ATOL = 1e-12
PROB_ZERO_EPS = 1e-15


class EngineError(Exception):
    """Base error raised by the pure numerical engine."""


class InvalidPMFEngineError(EngineError):
    """Raised when PMF or likelihood inputs violate probability axioms."""


class ImpossibleObservationEngineError(EngineError):
    """Raised when observations have zero probability under all regimes."""


class ActionUnavailableEngineError(EngineError):
    """Raised when a requested action or strategy is infeasible."""


class ModelTooLargeEngineError(EngineError):
    """Raised when future signal tree exceeds the 4,096 positive-probability leaf cap."""


class InvariantViolationEngineError(EngineError):
    """Raised when probability conservation or loss accounting invariants fail."""


def to_minute(ts: datetime, origin_at: datetime) -> int:
    """Convert an aware minute-aligned timestamp to integer minute offset from origin_at."""
    delta_sec = int((ts - origin_at).total_seconds())
    return delta_sec // 60


def from_minute(minute: int, origin_at: datetime) -> datetime:
    """Convert an integer minute offset back to an aware UTC timestamp."""
    return origin_at + timedelta(minutes=int(minute))


def assert_mass_conserved(
    pmf: np.ndarray,
    stranded: float,
    *,
    atol: float = MASS_ATOL,
) -> float:
    """Verify non-negativity, finiteness, and exact probability conservation (< 1e-12)."""
    if not np.all(np.isfinite(pmf)) or not np.isfinite(stranded):
        raise InvariantViolationEngineError("Non-finite probability mass detected")
    if float(np.min(pmf)) < -PROB_ZERO_EPS or stranded < -PROB_ZERO_EPS:
        raise InvariantViolationEngineError("Negative probability mass detected")
    err = abs(float(pmf.sum()) + float(stranded) - 1.0)
    if err >= atol:
        raise InvariantViolationEngineError(
            f"Probability conservation violated: |sum(p) + s - 1| = {err:.3e}"
        )
    return err


def law_to_sparse(law: Law) -> tuple[np.ndarray, np.ndarray]:
    """Convert a validated Law DTO into (values[M], probs[5, M]) arrays."""
    m = len(law)
    values = np.empty(m, dtype=np.int64)
    probs = np.empty((5, m), dtype=np.float64)
    for idx, pt in enumerate(law):
        values[idx] = pt.value
        for k in range(5):
            probs[k, idx] = pt.p[k]
    # Canonicalize already-validated (1 +/- 1e-12) columns to exact float64 unit sum
    col_sums = probs.sum(axis=1)
    for k in range(5):
        if abs(float(col_sums[k]) - 1.0) > MASS_ATOL:
            raise InvalidPMFEngineError(
                f"Law regime column {k} sums to {col_sums[k]:.15f}, expected 1.0 +/- 1e-12"
            )
        if col_sums[k] != 1.0:
            probs[k] /= col_sums[k]
    return values, probs


def sparse_to_dense(values: np.ndarray, probs: np.ndarray, *, shift: int = 0) -> np.ndarray:
    """Convert (values[M], probs[5, M]) into dense PMF array of shape (5, max_val + shift + 1)."""
    if shift < 0:
        raise InvalidPMFEngineError("Additive duration shift must be non-negative")
    max_val = int(values[-1]) + shift
    dense = np.zeros((5, max_val + 1), dtype=np.float64)
    dense[:, values + shift] = probs
    return dense


def apply_start_after(
    p: np.ndarray,
    start_after_min: int | None,
    horizon: int,
) -> tuple[np.ndarray, float]:
    """Shift incoming mass at t < start_after up to start_after (or overflow if > horizon)."""
    if start_after_min is None or start_after_min <= 0:
        return p.copy(), 0.0
    if start_after_min > horizon:
        return np.zeros(horizon + 1, dtype=np.float64), float(p.sum())
    out = p.copy()
    early_mass = float(out[:start_after_min].sum())
    out[:start_after_min] = 0.0
    out[start_after_min] += early_mass
    return out, 0.0


def convolve_with_horizon(
    p: np.ndarray,
    kernel: np.ndarray,
    stranded: float,
    horizon: int,
) -> tuple[np.ndarray, float, float]:
    """Exact discrete convolution with explicit horizon overflow into STRANDED."""
    u = np.convolve(p, kernel)
    out = np.zeros(horizon + 1, dtype=np.float64)
    visible_len = min(len(u), horizon + 1)
    out[:visible_len] = u[:visible_len]
    overflow = float(u[horizon + 1 :].sum()) if len(u) > horizon + 1 else 0.0
    new_stranded = float(stranded) + overflow
    assert_mass_conserved(out, new_stranded)
    return out, new_stranded, overflow


def pmf_to_arrival_points(
    pmf: np.ndarray,
    origin_at: datetime,
    *,
    eps: float = PROB_ZERO_EPS,
) -> tuple[ArrivalPoint, ...]:
    """Serialize non-zero grid masses into sorted ArrivalPoint tuples."""
    indices = np.flatnonzero(pmf > eps)
    return tuple(
        ArrivalPoint(
            at=from_minute(int(idx), origin_at),
            probability=float(min(1.0, max(0.0, float(pmf[idx])))),
        )
        for idx in indices
    )


def clamp_prob(value: float) -> float:
    """Clamp tiny floating-point rounding overshoot into [0.0, 1.0]."""
    if value < 0.0 and value > -1e-12:
        return 0.0
    if value > 1.0 and value < 1.0 + 1e-12:
        return 1.0
    return float(value)
