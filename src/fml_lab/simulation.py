"""Seed-local synthetic processes. Every market field exposed to predictors is dated."""

from dataclasses import dataclass

import numpy as np

from ._checks import integer, nonnegative


def ar1_returns(n, phi, mean, sigma, seed):
    """Stationary Gaussian AR(1) with the requested marginal mean and std."""
    n = integer(n, "n", 1)
    if not np.isfinite(phi) or abs(phi) >= 1 or not np.isfinite(mean):
        raise ValueError("require finite mean and |phi| < 1")
    sigma = nonnegative(sigma, "sigma")
    if sigma == 0:
        raise ValueError("sigma must be positive")
    z = np.random.default_rng(seed).standard_normal(n)
    r = np.empty(n)
    r[0] = mean + sigma * z[0]
    innovation = sigma * np.sqrt(1 - phi**2)
    for t in range(1, n):
        r[t] = mean + phi * (r[t - 1] - mean) + innovation * z[t]
    return r


@dataclass(frozen=True)
class Market:
    price: np.ndarray
    side: np.ndarray
    public_proxy: np.ndarray


def regime_market(n, seed, *, edge=0.006):
    """Observable side/proxy at d; the planted edge first affects return d+1 -> d+2.

    A persistent hidden regime changes risk and signal reliability. The noisy
    public proxy is released at d. The hidden regime is never a model feature.
    Independent per-bar innovations make generation invariant to suffix length.
    """
    n = integer(n, "n", 3)
    edge = nonnegative(edge, "edge")
    rng = np.random.default_rng(seed)
    # One fixed-dimensional draw per bar also pairs scenarios across edge values.
    shocks = rng.standard_normal((n, 4))
    side = np.where(shocks[:, 0] >= 0, 1, -1)
    state = np.ones(n)
    for t in range(1, n):
        state[t] = -state[t - 1] if shocks[t, 1] > 1.75 else state[t - 1]
    proxy = state + 0.85 * shocks[:, 2]
    sigma = np.where(state > 0, 0.008, 0.012)
    log_r = np.zeros(n)
    log_r[1:] = sigma[:-1] * shocks[1:, 3]
    log_r[2:] += edge * side[:-2] * state[:-2]
    return Market(100 * np.exp(np.cumsum(log_r)), side, proxy)


def heston_merton_prices(n, seed):
    """Daily two-regime Heston diffusion with compensated Merton log-price jumps.

    Calm/volatile diffusion coefficients use Arian et al., Table 1. We take
    0.0119 as a jump standard deviation, omit the bubble state, and project
    variance to zero after each Euler step. See docs/papers/05-validation.md.
    """
    n = integer(n, "n", 2)
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    intensity, jump_mean, jump_sd = 121.0, -0.000709, 0.0119
    compensator = intensity * np.expm1(jump_mean + 0.5 * jump_sd**2)
    params = ((3.98, 0.029, 0.389645311), (3.81, 0.25056, 0.59176974))
    state, variance = 0, params[0][1]
    log_price = np.zeros(n)
    for t in range(1, n):
        kappa, theta, xi = params[state]
        z_price, z_independent, z_jump = rng.standard_normal(3)
        jumps = rng.poisson(intensity * dt)
        jump = jumps * jump_mean + np.sqrt(jumps) * jump_sd * z_jump
        diffusion = np.sqrt(variance * dt)
        log_price[t] = (
            log_price[t - 1]
            + (0.1 - 0.5 * variance - compensator) * dt
            + diffusion * z_price
            + jump
        )
        z_var = -0.7 * z_price + np.sqrt(1 - 0.7**2) * z_independent
        variance = max(
            0.0, variance + kappa * (theta - variance) * dt + xi * diffusion * z_var
        )
        switch_probability = dt if state == 0 else 20 * dt
        if rng.random() < switch_probability:
            state = 1 - state
    return 100 * np.exp(log_price)
