from itertools import combinations
from math import log
from statistics import mean, stdev

import numpy as np
import pytest

from fml_lab.overfitting import cscv_pbo, rank_trial


def test_rank_midpoint_and_predeclared_ties():
    trial = rank_trial([7, 7, 0, 1], [0, 2, 0, -1])
    assert (trial.winner, trial.out_rank, trial.logit) == (0, 2.5, 0)
    assert rank_trial([0, 1, 2], [1, 2, 3]).logit == pytest.approx(log(3))
    with pytest.raises(ValueError):
        rank_trial([0], [0])


def test_pbo_independent_bitmask_oracle_with_all_orientations():
    x = np.random.default_rng(713).integers(-20, 40, (12, 5))
    got = cscv_pbo(x, 6)
    expected = {}
    for number in range(64):
        inside = tuple(i for i in range(6) if number >> i & 1)
        if len(inside) != 3:
            continue
        scores = []
        for include in (True, False):
            rows = [i for i in range(12) if (i // 2 in inside) == include]
            scores.append(
                [mean(v) / stdev(v) for v in [list(map(int, col)) for col in x[rows].T]]
            )
        winner = scores[0].index(max(scores[0]))
        ranks = [
            r
            for r, v in enumerate(sorted(scores[1]), start=1)
            if v == scores[1][winner]
        ]
        rank = mean(ranks)
        expected[inside] = (winner, rank, log(rank / (6 - rank)))
    assert set(got.in_groups) == set(combinations(range(6), 3))
    for key, trial in zip(got.in_groups, got.trials, strict=True):
        assert (trial.winner, trial.out_rank, trial.logit) == pytest.approx(
            expected[key]
        )
    assert got.probability == sum(v[2] <= 0 for v in expected.values()) / 20


def test_dominance_and_all_ties():
    x = np.tile([-1, 1], 4)
    assert cscv_pbo(np.column_stack((x + 3, x, x - 2)), 4).probability == 0
    result = cscv_pbo(np.column_stack((x, x)), 4)
    assert result.probability == 1
    assert all(trial.logit == 0 for trial in result.trials)


@pytest.mark.parametrize(
    ("t", "m", "s"),
    [(13, 3, 4), (12, 3, 3), (4, 3, 6), (2, 3, 2), (12, 1, 4), (10, 2, 0)],
)
def test_cscv_dimensions(t, m, s):
    with pytest.raises(ValueError):
        cscv_pbo(np.arange(t * m).reshape(t, m), s)


def test_half_with_constant_trial_is_reported():
    x = np.array([[1, 1], [1, 2], [1, 1], [1, 2], [3, 1], [7, 2], [8, 1], [9, 2]])
    with pytest.raises(ValueError, match="half-split"):
        cscv_pbo(x, 4)
