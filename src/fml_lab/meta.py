"""A training-date-checked, standardized logistic gate for a frozen primary side."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ._checks import indices, integer, nonnegative, real_array


@dataclass(frozen=True)
class MetaGate:
    cutoff: int
    training_rows: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    intercept: float
    coefficients: np.ndarray

    def predict_proba(self, features, decisions):
        x = real_array(features, 2, "features")
        d = indices(decisions, "decisions")
        if x.shape != (len(d), len(self.center)) or np.any(d < self.cutoff):
            raise ValueError(
                "predictions require matching rows dated on or after model cutoff"
            )
        return expit(
            self.intercept + ((x - self.center) / self.scale) @ self.coefficients
        )


def fit_gate_asof(features, labels, times, cutoff, *, penalty=0.03):
    """Fit on all labels strictly mature before cutoff. No future feature is standardized."""
    cutoff = integer(cutoff, "cutoff", 0)
    penalty = nonnegative(penalty, "penalty")
    if penalty == 0:
        raise ValueError("a positive slope penalty is required")
    rows = times.matured_before(cutoff)
    raw, labels = np.asarray(features), np.asarray(labels)
    if (
        raw.ndim != 2
        or raw.shape[0] != len(times.end)
        or labels.shape != times.end.shape
    ):
        raise ValueError("features and labels must align with event times")
    if not len(rows) or not raw.shape[1]:
        raise ValueError("need mature training rows and at least one feature")
    x = real_array(raw[rows], 2, "training features")
    y = real_array(labels[rows], 1, "training labels")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("mature meta-labels must be binary")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - center) / scale
    if np.all(y == y[0]):
        # Jeffreys smoothing makes an early, single-class training window usable.
        intercept = float(logit((y.sum() + 0.5) / (len(y) + 1)))
        return MetaGate(cutoff, rows, center, scale, intercept, np.zeros(x.shape[1]))

    def objective(beta):
        scores = beta[0] + z @ beta[1:]
        residual = expit(scores) - y
        loss = np.mean(np.logaddexp(0.0, scores) - y * scores)
        loss += 0.5 * penalty * np.dot(beta[1:], beta[1:])
        gradient = np.r_[residual.mean(), z.T @ residual / len(y) + penalty * beta[1:]]
        return loss, gradient

    gradient_tolerance = 1e-8
    fit = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={
            "ftol": 1e-13,
            "gtol": gradient_tolerance,
            "maxls": 50,
            "maxiter": 500,
        },
    )
    # A line search may stall once changes in the objective reach machine precision.
    if not fit.success and np.linalg.norm(fit.jac, np.inf) > gradient_tolerance:
        raise ArithmeticError(f"logistic fit failed: {fit.message}")
    return MetaGate(cutoff, rows, center, scale, float(fit.x[0]), fit.x[1:].copy())
