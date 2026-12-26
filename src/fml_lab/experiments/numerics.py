"""Reference calculations independent of the vectorized algorithm under test."""

from decimal import Decimal, localcontext
from itertools import combinations
from math import exp, log, pi, sqrt
from statistics import mean, stdev

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from ..labeling import label_events
from ..meta import fit_gate_asof
from ..overfitting import cscv_pbo
from ..sharpe import (
    SharpeMoments,
    aggregation_multiplier,
    deflated_sharpe,
    expected_max_sharpe,
    sharpe,
)
from ..validation import EventTimes, cpcv, path_map


def zero_sum_null(seed, n=1000, strategies=100):
    """Sequential Gaussian bridge equivalent in law to demeaning each noise column."""
    rng = np.random.default_rng(seed)
    balance = np.zeros(strategies)
    panel = np.empty((n, strategies))
    for i in range(n):
        left = n - i
        panel[i] = -balance / left + sqrt((left - 1) / left) * rng.standard_normal(
            strategies
        )
        balance += panel[i]
    return panel


def event_benchmarks():
    prices = [98, 100, 106, 95, 96, 103, 101, 108, 100, 96, 94, 102]
    decisions = np.arange(9)
    sides = np.where(decisions % 2, -1, 1)
    y = label_events(
        prices, decisions, sides, np.full(9, 0.035), horizon=2, cost=0.0006
    )
    max_return_error, time_mismatches = 0.0, 0
    for i in range(len(decisions)):
        entry = i + 1
        for exit_bar in (entry + 1, entry + 2):
            change = Decimal(
                int(sides[i]) * (prices[exit_bar] - prices[entry])
            ) / Decimal(prices[entry])
            if abs(change) >= Decimal("0.035") or exit_bar == entry + 2:
                reference = change - Decimal("0.0006")
                err = float(abs(Decimal.from_float(y.net[i]) - reference))
                max_return_error = max(err, max_return_error)
                time_mismatches += int(y.end[i] != exit_bar)
                break
    x = np.tile([[-1.0], [1.0]], (8, 1))
    d = np.arange(len(x))
    model = fit_gate_asof(
        x, (x[:, 0] > 0).astype(int), EventTimes(d, d, d + 1), 20, penalty=0.1
    )
    reference = brentq(lambda w: 0.1 * w - 1 / (1 + exp(w)), 0, 10, xtol=1e-14)
    times = EventTimes(np.maximum(0, d - 1), d, d + (d % 4))
    differences = 0
    for split in cpcv(times, 5, 2, embargo=1):
        oracle = {
            i
            for i in d
            if all(
                times.end[i] < times.start[j] or times.start[i] > times.end[j] + 1
                for j in split.test
            )
        }
        differences += len(oracle.symmetric_difference(split.train))
    mapping = path_map(5, 2)
    actual = {(int(split), group) for group in range(5) for split in mapping[:, group]}
    expected = {
        (s, g) for s, chosen in enumerate(combinations(range(5), 2)) for g in chosen
    }
    return dict(
        max_net_error_decimal=max_return_error,
        end_mismatches=time_mismatches,
        slope_error=abs(float(model.coefficients[0]) - reference),
        purged_index_differences=differences,
        path_incidence_differences=len(actual ^ expected),
    )


def benchmarks():
    published_dsr = 0.9004
    m = SharpeMoments(1250, 2.5 / sqrt(250), -3, 10)
    trial_std = sqrt(0.5 / 250)
    dsr = deflated_sharpe(m, trial_std, 100)
    exact_max = []
    for n in (2, 16, 100):
        # For Z_i iid standard Normal, f_max(z) = n phi(z) Phi(z)^(n-1).
        def integrand(z):
            return z * n * exp(-0.5 * z * z) / sqrt(2 * pi) * ndtr(z) ** (n - 1)

        exact, error = quad(integrand, -12, 12, epsabs=1e-12, epsrel=1e-12)
        approx = expected_max_sharpe(1.0, n)
        exact_max.append(
            dict(
                n=n,
                approximation=approx,
                integral=exact,
                abs_error=abs(approx - exact),
                quadrature_error=error,
            )
        )
    lo = []
    for phi, printed in [(-0.2, 4.17), (0.0, 3.46), (0.2, 2.88)]:
        value = aggregation_multiplier(phi ** np.arange(1, 12))
        lo.append(
            dict(
                phi=phi, published=printed, value=value, abs_error=abs(value - printed)
            )
        )
    # A small deterministic panel, independently recomputed on every half-split below.
    panel = np.random.default_rng(8942).integers(-48, 52, (24, 6))
    pbo = cscv_pbo(panel, 6)
    errors = []
    expected_fails = 0
    for selected, record in zip(combinations(range(6), 3), pbo.trials, strict=True):
        inside = [
            list(map(int, col))
            for col in panel[[i // 4 in selected for i in range(24)]].T
        ]
        outside = [
            list(map(int, col))
            for col in panel[[i // 4 not in selected for i in range(24)]].T
        ]
        wins = [mean(x) / stdev(x) for x in inside]
        scores = [mean(x) / stdev(x) for x in outside]
        pick = wins.index(max(wins))
        ordered = sorted(scores)
        rank = mean([i + 1 for i, v in enumerate(ordered) if v == scores[pick]])
        expected_fails += rank <= (len(scores) + 1) / 2
        errors.append(abs(record.logit - log(rank / (len(scores) + 1 - rank))))
    with localcontext() as ctx:
        ctx.prec = 60
        values = [Decimal(int(v)) for v in panel[:, 0]]
        mu = sum(values) / len(values)
        sd = (sum((v - mu) ** 2 for v in values) / (len(values) - 1)).sqrt()
        sr_error = float(abs(Decimal.from_float(sharpe(panel[:, 0])) - mu / sd))
    bridge = zero_sum_null(703)
    conditioned = cscv_pbo(bridge, 8)
    return dict(
        pbo_paper_null=dict(
            n=1000,
            strategies=100,
            blocks=8,
            seed=703,
            max_abs_column_sum=float(np.abs(bridge.sum(axis=0)).max()),
            probability=conditioned.probability,
        ),
        event_methods=event_benchmarks(),
        lo_table2=lo,
        dsr_example=dict(
            published=published_dsr,
            computed=dsr,
            threshold=expected_max_sharpe(trial_std, 100),
            abs_error=abs(dsr - published_dsr),
        ),
        expected_max=exact_max,
        sharpe_abs_error_decimal=sr_error,
        max_logit_error=max(errors),
        pbo_abs_error=abs(pbo.probability - expected_fails / len(errors)),
    )
