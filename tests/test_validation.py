from itertools import combinations
from math import comb

import numpy as np
import pytest

from fml_lab.validation import (
    EventTimes,
    archive_splits,
    cpcv,
    path_map,
    purged_kfold,
    stitch_paths,
    time_groups,
    walk_forward,
)


@pytest.mark.parametrize(
    ("n_groups", "k", "embargo"), [(4, 1, 0), (6, 2, 3), (5, 3, 1)]
)
def test_purging_matches_pairwise_oracle(n_groups, k, embargo):
    rng = np.random.default_rng(31)
    d = np.sort(rng.integers(10, 180, 48))
    # Includes duplicates, nested labels, unsorted start/end times, and gaps.
    times = EventTimes(
        np.maximum(0, d - rng.integers(0, 9, len(d))),
        d,
        d + rng.integers(0, 15, len(d)),
    )
    g = time_groups(times, n_groups)
    got = list(cpcv(times, n_groups, k, embargo=embargo))
    for part, chosen in zip(got, combinations(range(n_groups), k), strict=True):
        test = [i for i in range(len(d)) if g[i] in chosen]
        train = [
            i
            for i in range(len(d))
            if i not in test
            and all(
                times.end[i] < times.start[j] or times.start[i] > times.end[j] + embargo
                for j in test
            )
        ]
        assert part.test_groups == chosen
        np.testing.assert_array_equal(part.train, train)
        np.testing.assert_array_equal(part.test, test)
    assert len(got) == comb(n_groups, k)


def test_closed_boundaries_embargo_and_disjoint_test_gaps():
    t = EventTimes([0, 2, 4, 7, 10, 13], [0, 2, 4, 7, 10, 13], [2, 3, 6, 9, 12, 13])
    fold = next(s for s in cpcv(t, 6, 2, embargo=1) if s.test_groups == (1, 4))
    # Row 0 touches the left test edge, 2 and 5 touch embargo ends. Middle row 3 stays.
    assert fold.train.tolist() == [3]
    assert {len(s.test_groups) for s in purged_kfold(t, 3)} == {1}
    dense = EventTimes([0] * 6, np.arange(6), np.full(6, 11))
    assert all(s.train.size == 0 for s in purged_kfold(dense, 3))


@pytest.mark.parametrize(("n_groups", "k"), [(6, 2), (5, 3), (3, 1), (6, 5)])
def test_stitched_paths_use_each_test_incidence_once(n_groups, k):
    t = EventTimes(np.arange(17), np.arange(17), np.arange(17))
    folds = list(cpcv(t, n_groups, k))
    group = time_groups(t, n_groups)
    mapping = path_map(n_groups, k)
    assert mapping.shape == (comb(n_groups - 1, k - 1), n_groups)
    values = [s.test + 100 * i for i, s in enumerate(folds)]
    paths = stitch_paths(t, n_groups, k, values)
    for g in range(n_groups):
        expected_ids = [i for i, s in enumerate(folds) if g in s.test_groups]
        assert sorted(mapping[:, g]) == expected_ids
        for row in np.flatnonzero(group == g):
            np.testing.assert_array_equal(paths[:, row], mapping[:, g] * 100 + row)
    with pytest.raises(ValueError):
        stitch_paths(t, n_groups, k, values[:-1])
    with pytest.raises(ValueError):
        stitch_paths(t, n_groups, k, values + [values[-1]])
    with pytest.raises(ValueError):
        stitch_paths(t, n_groups, k, [np.full(len(v), np.nan) for v in values])


def test_walk_forward_cutoff_pending_and_duplicate_decisions():
    t = EventTimes([0, 1, 2, 3, 5, 8], [0, 2, 3, 3, 6, 9], [4, 5, -1, 4, 8, -1])
    folds = list(walk_forward(t, [3, 6, 10], gap=1))
    assert folds[0].train.tolist() == [] and folds[0].test.tolist() == [2, 3]
    assert folds[1].train.tolist() == [0, 3] and folds[1].test.tolist() == [4, 5]
    assert t.matured_before(5).tolist() == [0, 3]
    assert time_groups(t, 3)[2] == time_groups(t, 3)[3]
    with pytest.raises(ValueError):
        list(archive_splits(t, 3))


def test_invalid_splits_bar_index_bounds_and_input_ownership():
    d = np.array([1, 2])
    t = EventTimes(d, d, d)
    d[0] = -1
    assert t.start[0] == 1
    with pytest.raises(ValueError):
        list(walk_forward(t, [3, 2]))
    for args in [(3, 1), (2, 2), (2, 0)]:
        with pytest.raises(ValueError):
            list(cpcv(t, *args))
    with pytest.raises(ValueError):
        list(archive_splits(t, 2, purge=False, embargo=1))
    tmax = EventTimes([0, 1], [0, 1], [1, np.iinfo(np.int64).max])
    with pytest.raises(ValueError, match="embargo"):
        list(cpcv(tmax, 2, 1, embargo=1))
    for start, decision, end in [
        ([0], [1, 2], [1]),
        ([2], [1], [2]),
        ([0], [2], [1]),
        ([0, 0], [2, 1], [2, 2]),
        ([0.5], [1], [2]),
        ([0], [0], [-2]),
    ]:
        with pytest.raises(ValueError):
            EventTimes(start, decision, end)
