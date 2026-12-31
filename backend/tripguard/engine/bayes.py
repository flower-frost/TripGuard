"""5-regime latent hub/weather factor Z, marginal-preserving kappa coupling, and Bayes updates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tripguard.contracts import REGIMES, Law, RegimeVector
from tripguard.engine.pmf import (
    MASS_ATOL,
    ImpossibleObservationEngineError,
    InvalidPMFEngineError,
    law_to_sparse,
)

DEFAULT_PRIOR: RegimeVector = (0.50, 0.25, 0.13, 0.08, 0.04)
NUM_REGIMES = len(REGIMES)


def prior_array(prior: RegimeVector) -> np.ndarray:
    """Return validated float64 prior vector of shape (5,)."""
    arr = np.asarray(prior, dtype=np.float64)
    if arr.shape != (NUM_REGIMES,):
        raise InvalidPMFEngineError("Prior must have length 5")
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise InvalidPMFEngineError("Prior must be finite and non-negative")
    total = float(arr.sum())
    if abs(total - 1.0) > MASS_ATOL:
        raise InvalidPMFEngineError("Prior must sum to 1 within 1e-12")
    if total != 1.0:
        arr = arr / total
    return arr


def standardized_severity_scores(prior: RegimeVector = DEFAULT_PRIOR) -> np.ndarray:
    """Compute standardized severity scores z_k = (k - mean) / std under prior."""
    pi = prior_array(prior)
    idx = np.arange(NUM_REGIMES, dtype=np.float64)
    mean = float(pi @ idx)
    var = float(pi @ ((idx - mean) ** 2))
    if var <= MASS_ATOL:
        raise InvalidPMFEngineError("Prior must have positive severity variance")
    return (idx - mean) / float(np.sqrt(var))


def couple_table(
    full_table: np.ndarray,
    prior: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Apply marginal-preserving coupling: f^(k) = (1 - kappa) * R_bar + kappa * R_k."""
    if not (0.0 <= kappa <= 1.0) or not np.isfinite(kappa):
        raise InvalidPMFEngineError(f"kappa must be in [0, 1], got {kappa}")
    marginal = prior @ full_table  # shape (N,)
    if kappa == 0.0:
        return np.broadcast_to(marginal, full_table.shape).copy()
    if kappa == 1.0:
        return full_table.copy()
    return (1.0 - kappa) * marginal[None, :] + kappa * full_table


def coupled_law_sparse(
    law: Law,
    prior: np.ndarray,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (values[M], coupled_probs[5, M]) for a Law DTO."""
    values, raw = law_to_sparse(law)
    return values, couple_table(raw, prior, kappa)


def bayes_update(
    prior: np.ndarray,
    likelihoods: Sequence[np.ndarray],
) -> np.ndarray:
    """Exact log-space Bayesian posterior update preserving prior invariance on flat likelihoods."""
    pi = np.asarray(prior, dtype=np.float64)
    if len(likelihoods) == 0:
        return pi.copy()

    # Exact prior invariance when every likelihood is constant and positive across regimes (kappa=0)
    all_flat = True
    for lk in likelihoods:
        lk_arr = np.asarray(lk, dtype=np.float64)
        if lk_arr.shape != (NUM_REGIMES,) or not np.all(np.isfinite(lk_arr)):
            raise InvalidPMFEngineError("Likelihood vector must be finite with shape (5,)")
        if np.any(lk_arr < 0.0):
            raise InvalidPMFEngineError("Likelihood vector must be non-negative")
        if float(np.max(lk_arr)) <= 0.0:
            raise ImpossibleObservationEngineError(
                "Observation has zero probability under every latent regime"
            )
        if not (float(np.min(lk_arr)) > 0.0 and float(np.max(lk_arr) - np.min(lk_arr)) == 0.0):
            all_flat = False

    if all_flat:
        return pi.copy()

    log_w = np.full(NUM_REGIMES, -np.inf, dtype=np.float64)
    pos_prior = pi > 0.0
    log_w[pos_prior] = np.log(pi[pos_prior])

    for lk in likelihoods:
        lk_arr = np.asarray(lk, dtype=np.float64)
        zero_mask = lk_arr <= 0.0
        log_w[zero_mask] = -np.inf
        active = (~zero_mask) & np.isfinite(log_w)
        log_w[active] += np.log(lk_arr[active])

    max_log = float(np.max(log_w))
    if not np.isfinite(max_log):
        raise ImpossibleObservationEngineError(
            "Observation has zero posterior probability under all latent regimes"
        )
    weights = np.exp(log_w - max_log)
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise ImpossibleObservationEngineError("Posterior normalization collapsed to zero")
    return weights / total


def to_regime_vector(vec: np.ndarray) -> RegimeVector:
    """Convert a length-5 numpy array into a clamped RegimeVector tuple."""
    vals = [float(min(1.0, max(0.0, float(v)))) for v in vec]
    return (vals[0], vals[1], vals[2], vals[3], vals[4])
