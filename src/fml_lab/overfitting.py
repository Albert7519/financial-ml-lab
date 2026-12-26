"""Symmetric combinatorial diagnostics on a completed panel of trial returns."""

from dataclasses import dataclass
from itertools import combinations
from math import log

import numpy as np

from ._checks import integer, real_array
from .sharpe import column_sharpes


@dataclass(frozen=True)
class RankTrial:
    winner: int
    in_score: float
    out_score: float
    out_rank: float
    logit: float


def rank_trial(in_scores, out_scores):
    """Predeclared column order breaks IS ties. OOS ties receive their midrank."""
    inside = real_array(in_scores, 1, "in_scores")
    outside = real_array(out_scores, 1, "out_scores")
    if inside.size < 2 or inside.shape != outside.shape:
        raise ValueError("two or more matching trial scores are required")
    winner = int(np.argmax(inside))
    score = outside[winner]
    rank = (
        np.count_nonzero(outside < score) + (np.count_nonzero(outside == score) + 1) / 2
    )
    logit = log(rank / (outside.size + 1 - rank))
    return RankTrial(winner, float(inside[winner]), float(score), float(rank), logit)


@dataclass(frozen=True)
class PBOResult:
    in_groups: tuple
    trials: tuple[RankTrial, ...]

    @property
    def probability(self):
        """Empirical mass at or below the median, including logit zero."""
        return sum(trial.logit <= 0 for trial in self.trials) / len(self.trials)


def cscv_pbo(returns, n_blocks=8):
    """Enumerate all oriented half-splits of equal contiguous blocks, scored by Sharpe."""
    panel = real_array(returns, 2, "returns")
    blocks = integer(n_blocks, "n_blocks", 2)
    t, m = panel.shape
    if blocks % 2 or blocks > t or t % blocks:
        raise ValueError("CSCV requires an even number of equal, nonempty blocks")
    if t // 2 < 2 or m < 2:
        raise ValueError("each half needs >=2 observations and >=2 strategies")
    group = np.repeat(np.arange(blocks), t // blocks)
    records, groups = [], []
    for chosen in combinations(range(blocks), blocks // 2):
        mask = np.isin(group, chosen)
        try:
            records.append(
                rank_trial(column_sharpes(panel[mask]), column_sharpes(panel[~mask]))
            )
        except ValueError as error:
            raise ValueError(
                f"undefined score in CSCV half-split {chosen}: {error}"
            ) from error
        groups.append(chosen)
    return PBOResult(tuple(groups), tuple(records))
