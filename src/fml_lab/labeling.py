"""Causal price features and discrete first-touch outcomes at executable quote ticks."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ._checks import indices, integer, nonnegative, real_array


def _prices(prices):
    p = real_array(prices, 1, "prices")
    if not len(p) or np.any(p <= 0):
        raise ValueError("prices must be nonempty and strictly positive")
    return p


def trailing_volatility(prices, lookback):
    """Sample std of the last L log returns at each decision. Warm-up is NaN."""
    p = _prices(prices)
    width = integer(lookback, "lookback", 2)
    out = np.full(len(p), np.nan)
    r = np.diff(np.log(p))
    if len(r) >= width:
        windows = np.lib.stride_tricks.sliding_window_view(r, width)
        out[width:] = windows.std(axis=1, ddof=1)
    return out


@dataclass(frozen=True)
class Outcomes:
    entry: np.ndarray
    end: np.ndarray
    touch: np.ndarray
    gross: np.ndarray
    net: np.ndarray
    meta: np.ndarray

    @property
    def barrier_label(self):
        """Side-oriented +1 profit, -1 stop, 0 expiry, NaN pending."""
        result = (self.touch == "profit").astype(float) - (self.touch == "stop").astype(
            float
        )
        return np.where(self.end >= 0, result, np.nan)


def label_events(
    prices, decisions, sides, targets, *, horizon, profit=1.0, stop=1.0, cost=0.0
):
    """Set orders at d, enter at d+1, observe close quotes (entry, entry+H].

    Targets are known positive widths in simple-return units at decision d.
    None disables a horizontal barrier. Horizontal touches have priority on
    expiry. Pending labels have end/meta=-1, touch='pending' and NaN returns.
    Gross and net returns are signed, per unit of entry notional.
    """
    p = _prices(prices)
    d = indices(decisions, "decisions")
    side = real_array(sides, 1, "sides")
    width = real_array(targets, 1, "targets")
    h = integer(horizon, "horizon", 1)
    fee = nonnegative(cost, "cost")
    if not (d.shape == side.shape == width.shape):
        raise ValueError("one side and target per decision is required")
    if np.any((d < 0) | (d >= len(p))) or np.any(np.diff(d) < 0):
        raise ValueError("decisions must be ordered indices on the price clock")
    if np.any(np.abs(side) != 1) or np.any(width <= 0):
        raise ValueError("sides must be +/-1 and targets strictly positive")
    take = np.inf if profit is None else nonnegative(profit, "profit")
    loss = np.inf if stop is None else nonnegative(stop, "stop")
    if min(take, loss) <= 0:
        raise ValueError(
            "use None to disable a barrier, otherwise use a positive width"
        )
    entry = d + 1
    end = np.full(len(d), -1, dtype=np.int64)
    touch = np.full(len(d), "pending", dtype="U8")
    gross = np.full(len(d), np.nan)
    for i, bar in enumerate(entry):
        expiry = int(bar) + h
        last = min(expiry, len(p) - 1)
        for j in range(int(bar) + 1, last + 1):
            change = side[i] * ((p[j] - p[bar]) / p[bar])
            if not isfinite(change):
                raise ValueError("price ratio exceeds float64 range")
            if change >= take * width[i]:
                reason = "profit"
            elif change <= -loss * width[i]:
                reason = "stop"
            elif j == expiry:
                reason = "vertical"
            else:
                continue
            end[i], gross[i], touch[i] = j, change, reason
            break
    net = gross - fee
    meta = np.where(end < 0, -1, (net > 0).astype(np.int8)).astype(np.int8)
    return Outcomes(entry, end, touch, gross, net, meta)
