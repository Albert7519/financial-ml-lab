"""Independent path as the replication unit for Sharpe and selection experiments."""

import numpy as np

from ..overfitting import cscv_pbo, rank_trial
from ..sharpe import (
    SharpeMoments,
    aggregated_sharpe,
    aggregation_multiplier,
    column_sharpes,
    deflated_sharpe,
    probabilistic_sharpe,
    sharpe,
)
from ..simulation import ar1_returns


def aggregation_study(seed):
    rows = []
    for phi in (-0.45, 0.0, 0.45):
        r = ar1_returns(1440, phi, 0.0008, 0.01, seed)
        true_sr = 0.08 * aggregation_multiplier(phi ** np.arange(1, 12))
        rows.append(
            dict(
                phi=phi,
                truth=true_sr,
                iid=float(np.sqrt(12) * sharpe(r)),
                adjusted=aggregated_sharpe(r, 12),
            )
        )
    return rows


def selection_study(seed):
    rng = np.random.default_rng(seed)
    t, n = 192, 16
    noise = rng.standard_normal((2 * t, n))
    common = rng.standard_normal((2 * t, 1))
    scenarios = {
        "iid_null": noise,
        "one_edge": noise + np.r_[0.30, np.zeros(n - 1)],
        "correlated_null": np.sqrt(0.6) * common + np.sqrt(0.4) * noise,
        "skewed_null": (1 - noise**2) / np.sqrt(2),
    }
    rows = []
    for name, returns in scenarios.items():
        archive = 0.01 * returns[:t]
        scores = column_sharpes(archive)
        winner = int(np.argmax(scores))
        moments = SharpeMoments.from_returns(archive[:, winner])
        spread = float(scores.std(ddof=1))
        pbo = cscv_pbo(archive, n_blocks=8)
        half = rank_trial(
            column_sharpes(archive[: t // 2]), column_sharpes(archive[t // 2 :])
        )
        # Winner and search ledger are frozen before inspecting this second path segment.
        forward = rank_trial(scores, column_sharpes(returns[t:]))
        rows.append(
            dict(
                scenario=name,
                winner=winner,
                trial_std=spread,
                archive_sr=moments.sr,
                forward_sr=forward.out_score,
                forward_below_median=int(forward.logit <= 0),
                half_holdout_below_median=int(half.logit <= 0),
                pbo=pbo.probability,
                psr=probabilistic_sharpe(moments),
                dsr=deflated_sharpe(moments, spread, n),
                dsr_if_four_independent=deflated_sharpe(moments, spread, 4),
            )
        )
    return rows
