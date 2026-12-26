from decimal import Decimal
from statistics import stdev

import numpy as np
import pytest

from fml_lab.labeling import label_events, trailing_volatility


def test_volatility_reference_and_prefix():
    p = np.array([100, 101, 99, 102, 98, 101, 109], dtype=float)
    v = trailing_volatility(p, 3)
    assert np.isnan(v[:3]).all()
    for t in range(3, len(p)):
        assert v[t] == pytest.approx(stdev(np.diff(np.log(p[t - 3 : t + 1]))))
    np.testing.assert_array_equal(trailing_volatility(p[:5], 3), v[:5])
    assert np.isnan(trailing_volatility(p, 20)).all()


@pytest.mark.parametrize(
    ("path", "side", "touch", "label", "meta", "end"),
    [
        (
            [90, 100, 102, 95, 92],
            1,
            "profit",
            1,
            1,
            2,
        ),  # original decision price is not executable
        ([90, 100, 102, 95, 92], -1, "stop", -1, 0, 2),
        ([90, 100, 100, 98, 99], -1, "profit", 1, 1, 3),  # exact touch on expiry
        ([90, 100, 100, 99, 105], 1, "vertical", 0, 0, 3),
        ([90, 100, 100, 101, 105], 1, "vertical", 0, 1, 3),
        ([90, 100, 100, 100], 1, "vertical", 0, 0, 3),
    ],
)
def test_first_touch_and_metalabel(path, side, touch, label, meta, end):
    got = label_events(path, [0], [side], [0.02], horizon=2)
    assert (
        got.entry[0],
        got.touch[0],
        got.barrier_label[0],
        got.meta[0],
        got.end[0],
    ) == (1, touch, label, meta, end)


def test_fixed_horizon_disabled_barriers_and_post_cost_break_even():
    p = [105, 100, 108, 101]
    out = label_events(
        p, [0], [1], [0.03], horizon=2, profit=None, stop=None, cost=0.01
    )
    assert out.touch.tolist() == ["vertical"]
    assert out.net[0] == 0 and out.meta[0] == 0
    assert label_events(p, [0], [1], [0.03], horizon=2, profit=None).end[0] == 3
    assert label_events(p, [0], [1], [0.03], horizon=2, stop=None).end[0] == 2


def test_tail_censoring_including_an_early_touch():
    out = label_events(
        [91, 100, 101, 106], [0, 1, 2, 3], [1] * 4, [0.04] * 4, horizon=6
    )
    np.testing.assert_array_equal(out.end, [3, 3, -1, -1])
    np.testing.assert_array_equal(out.meta, [1, 1, -1, -1])
    assert np.isnan(out.net[-2:]).all() and np.isnan(out.barrier_label[-2:]).all()
    assert len(label_events([100], [], [], [], horizon=1).end) == 0


def test_random_first_passage_against_decimal_oracle():
    rng = np.random.default_rng(117)
    p = 100 + rng.integers(-7, 8, 80)
    decisions = np.arange(0, len(p), 2)
    sides = np.where(decisions % 4 == 0, 1, -1)
    out = label_events(
        p, decisions, sides, np.full(len(sides), 0.035), horizon=7, cost=0.001
    )
    for i, d in enumerate(decisions):
        a = int(d) + 1
        expected = None
        for t in range(a + 1, min(len(p), a + 8)):
            signed = Decimal(int(sides[i] * (p[t] - p[a]))) / Decimal(int(p[a]))
            if abs(signed) >= Decimal("0.035") or t == a + 7:
                expected = t, float(signed), int(signed > Decimal("0.001"))
                break
        if expected is None:
            assert out.end[i] == -1
        else:
            assert (out.end[i], out.gross[i], out.meta[i]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "replacement",
    [
        dict(prices=[-1, 2, 3]),
        dict(prices=[1, np.nan, 3]),
        dict(sides=[0]),
        dict(targets=[0]),
        dict(decisions=[0.5]),
        dict(decisions=[3]),
        dict(cost=-0.01),
        dict(profit=0),
        dict(horizon=0),
        dict(sides=[]),
        dict(stop=np.inf),
    ],
)
def test_reject_invalid_barriers(replacement):
    kwargs = dict(prices=[3, 4, 5], decisions=[0], sides=[1], targets=[0.02], horizon=2)
    kwargs.update(replacement)
    with pytest.raises(ValueError):
        label_events(**kwargs)
