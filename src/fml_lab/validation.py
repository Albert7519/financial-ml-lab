"""Event-time validation. Symmetric folds describe a completed historical archive."""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from ._checks import indices, integer


@dataclass(frozen=True)
class EventTimes:
    """Inclusive information footprints [start, end], ordered by decision.

    An unresolved outcome has end = -1. Duplicate decision bars stay together.
    With start = decision the footprint includes only the decision/label window.
    """

    start: np.ndarray
    decision: np.ndarray
    end: np.ndarray

    def __post_init__(self):
        for key in ("start", "decision", "end"):
            value = indices(getattr(self, key), key).copy()
            value.flags.writeable = False
            object.__setattr__(self, key, value)
        if self.start.shape != self.end.shape or self.decision.shape != self.end.shape:
            raise ValueError("event time arrays must have the same length")
        if np.any(self.start < 0) or np.any(self.start > self.decision):
            raise ValueError("require 0 <= start <= decision")
        if np.any(self.decision[1:] < self.decision[:-1]):
            raise ValueError("decisions must be chronological")
        if np.any((self.end != -1) & (self.end < self.decision)):
            raise ValueError("end must be >= decision, or -1 for a pending label")

    def matured_before(self, cutoff):
        cutoff = integer(cutoff, "cutoff", 0)
        return np.flatnonzero((self.end >= 0) & (self.end < cutoff))


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    test: np.ndarray
    test_groups: tuple[int, ...]


def walk_forward(times, boundaries, *, gap=0):
    """Dated [left, right) test windows; training labels must end before left-gap."""
    edges = indices(boundaries, "boundaries")
    gap = integer(gap, "gap", 0)
    if edges.size < 2 or edges[0] < 0 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("supply increasing nonnegative test boundaries")
    for group, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        train = times.matured_before(max(0, int(left) - gap))
        test = np.flatnonzero((times.decision >= left) & (times.decision < right))
        yield Split(train, test, (group,))


def _counts(n_groups, k):
    n_groups = integer(n_groups, "n_groups", 2)
    k = integer(k, "test_groups", 1)
    if k >= n_groups:
        raise ValueError("need at least one training group")
    return n_groups, k


def time_groups(times, n_groups):
    """Partition distinct decision bars contiguously; concurrent events share a group."""
    n_groups = integer(n_groups, "n_groups", 2)
    bars = np.unique(times.decision)
    if n_groups > len(bars):
        raise ValueError("more groups than distinct decision bars")
    chunks = np.array_split(bars, n_groups)
    return np.searchsorted([chunk[-1] for chunk in chunks], times.decision)


def _outside_test_intervals(times, test, embargo):
    # Intersection with a union of closed intervals, including nested event windows.
    order = test[np.argsort(times.start[test], kind="stable")]
    starts = times.start[order]
    if int(times.end[test].max()) + embargo > np.iinfo(np.int64).max:
        raise ValueError("embargo exceeds the time index range")
    right = np.maximum.accumulate(times.end[order] + embargo)
    pos = np.searchsorted(starts, times.end, side="right") - 1
    return (pos < 0) | (right[np.maximum(pos, 0)] < times.start)


def archive_splits(times, n_groups, test_groups=1, *, purge=True, embargo=0):
    """Enumerate canonical blocked / purged / combinatorial splits of mature events.

    Each held-out interval is extended to its right by 'embargo' bars. These
    retrospective training sets may include later dates than the held-out dates.
    No estimator is fitted here. For forecasts use walk_forward or fit_gate_asof.
    """
    n_groups, k = _counts(n_groups, test_groups)
    embargo = integer(embargo, "embargo", 0)
    if not purge and embargo:
        raise ValueError("embargo requires purging")
    if np.any(times.end < 0):
        raise ValueError("symmetric splits require a fully matured archive")
    group = time_groups(times, n_groups)
    for chosen in combinations(range(n_groups), k):
        test_mask = np.isin(group, chosen)
        test = np.flatnonzero(test_mask)
        keep = ~test_mask
        if purge:
            keep &= _outside_test_intervals(times, test, embargo)
        yield Split(np.flatnonzero(keep), test, chosen)


def purged_kfold(times, n_groups, *, embargo=0):
    return archive_splits(times, n_groups, 1, embargo=embargo)


def cpcv(times, n_groups, test_groups, *, embargo=0):
    return archive_splits(times, n_groups, test_groups, embargo=embargo)


def path_map(n_groups, test_groups):
    """Row = chronological path, column = group, cell = lexicographic split ID."""
    n_groups, k = _counts(n_groups, test_groups)
    paths = np.empty((comb(n_groups - 1, k - 1), n_groups), dtype=np.intp)
    next_slot = [0] * n_groups
    for split_id, chosen in enumerate(combinations(range(n_groups), k)):
        for group in chosen:
            paths[next_slot[group], group] = split_id
            next_slot[group] += 1
    return paths


def stitch_paths(times, n_groups, test_groups, heldout_values):
    """Join one finite value per held-out event/split into full ordered archive paths."""
    n_groups, k = _counts(n_groups, test_groups)
    mapping = path_map(n_groups, k)
    group = time_groups(times, n_groups)
    paths = np.empty((len(mapping), len(group)))
    rows_by_group = [np.flatnonzero(group == g) for g in range(n_groups)]
    entries = zip(combinations(range(n_groups), k), heldout_values, strict=True)
    for split_id, (chosen, values) in enumerate(entries):
        values = np.asarray(values, dtype=float)
        expected = sum(len(rows_by_group[g]) for g in chosen)
        if values.shape != (expected,) or not np.isfinite(values).all():
            raise ValueError("need one finite value for each test row, in event order")
        offset = 0
        for g in chosen:
            rows = rows_by_group[g]
            path = np.searchsorted(mapping[:, g], split_id)
            paths[path, rows] = values[offset : offset + len(rows)]
            offset += len(rows)
    return paths
