"""Per-observation excess-return statistics. Kurtosis is Pearson (normal = 3)."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import ndtr, ndtri

from ._checks import integer, nonnegative, real_array


def _location_scale(values):
    """Mean, centered observations and sample SD in a common power-of-two scale."""
    if len(values) < 2 or values.size == 0:
        raise ValueError("Sharpe requires at least two observations per strategy")
    if np.any(values.max(axis=0) == values.min(axis=0)):
        raise ValueError("Sharpe is undefined for constant returns")
    exponent = np.frexp(np.abs(values).max(axis=0))[1]
    scaled = np.ldexp(values, -exponent)
    # Center the small differences first, preserving adjacent float64 quotes.
    centered = scaled - scaled[0]
    centered -= centered.mean(axis=0)
    sd = np.sqrt(np.sum(centered**2, axis=0) / (len(values) - 1))
    return scaled.mean(axis=0), centered, sd


def sharpe(returns):
    """Sample mean divided by sample standard deviation, in input frequency."""
    mean, _, sd = _location_scale(real_array(returns, 1, "returns"))
    return float(mean / sd)


def column_sharpes(returns):
    """The same estimator for each column of a synchronous T by M panel."""
    mean, _, sd = _location_scale(real_array(returns, 2, "returns"))
    return mean / sd


def aggregation_multiplier(autocorrelations):
    """Lo's q-period multiplier given correlations at lags 1 through q-1."""
    rho = real_array(autocorrelations, 1, "autocorrelations")
    if np.any(np.abs(rho) > 1):
        raise ValueError("autocorrelations must lie in [-1, 1]")
    q = rho.size + 1
    variance = q + 2 * np.dot(np.arange(q - 1, 0, -1), rho)
    if variance <= 0:
        raise ValueError("nonpositive variance for the requested horizon")
    return float(q / sqrt(variance))


def aggregated_sharpe(returns, horizon):
    """Plug-in Sharpe of additive returns, using biased sample autocovariances."""
    mean, centered, sd = _location_scale(real_array(returns, 1, "returns"))
    q = integer(horizon, "horizon", 1)
    if q > len(centered):
        raise ValueError("insufficient history for the requested lags")
    energy = np.dot(centered, centered)
    rho = [np.dot(centered[:-lag], centered[lag:]) / energy for lag in range(1, q)]
    return float(mean / sd * aggregation_multiplier(rho))


@dataclass(frozen=True)
class SharpeMoments:
    n: int
    sr: float
    skewness: float
    kurtosis: float

    @classmethod
    def from_returns(cls, returns):
        mean, centered, sd = _location_scale(real_array(returns, 1, "returns"))
        n = len(centered)
        if n < 4:
            raise ValueError("moment inference requires at least four observations")
        z = centered / (sd * sqrt((n - 1) / n))
        return cls(
            n,
            float(mean / sd),
            float(np.mean(z**3)),
            float(np.mean(z**4)),
        )


def probabilistic_sharpe(moments, benchmark=0.0):
    """Asymptotic one-sided PSR against a fixed per-period Sharpe benchmark."""
    n = integer(moments.n, "n", 4)
    sr, skew, kurt, target = real_array(
        [moments.sr, moments.skewness, moments.kurtosis, benchmark], 1, "moments"
    )
    if kurt + 1e-12 * max(kurt, 1) < 1 + skew**2:
        raise ValueError("incompatible Pearson kurtosis and skewness")
    # Algebraically 1 - skew*sr + (kurt-1)*sr**2/4, with less cancellation.
    variance = (1 - skew * sr / 2) ** 2 + (kurt - 1 - skew**2) * sr**2 / 4
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("degenerate asymptotic Sharpe variance")
    return float(ndtr((sr - target) * sqrt((n - 1) / variance)))


def expected_max_sharpe(trial_std, independent_trials):
    """Bailey–López de Prado extreme-value approximation under a zero-mean null."""
    n = integer(independent_trials, "independent_trials", 1)
    spread = nonnegative(trial_std, "trial_std")
    if n == 1 or spread == 0:
        return 0.0
    # Use lower-tail probabilities to avoid cancellation at large n.
    z1 = -ndtri(1.0 / n)
    z2 = -ndtri(np.exp(-1.0) / n)
    return float(spread * ((1 - np.euler_gamma) * z1 + np.euler_gamma * z2))


def deflated_sharpe(moments, trial_std, independent_trials):
    """PSR of one trial relative to the expected best null Sharpe."""
    return probabilistic_sharpe(
        moments, expected_max_sharpe(trial_std, independent_trials)
    )
