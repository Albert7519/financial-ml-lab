from math import erf, sqrt
from statistics import mean, stdev

import numpy as np
import pytest
from scipy.stats import kurtosis, skew

from fml_lab.sharpe import (
    SharpeMoments,
    aggregated_sharpe,
    aggregation_multiplier,
    column_sharpes,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
    sharpe,
)


def test_sharpe_against_scalar_reference_and_units():
    x = [-0.002, 0.003, 0.004, -0.003, 0.001]
    ref = mean(x) / stdev(x)
    np.testing.assert_allclose(
        column_sharpes(np.column_stack([x, np.negative(x)])), [ref, -ref]
    )
    assert sharpe(np.multiply(x, 1e250)) == pytest.approx(ref)
    assert sharpe(np.multiply(x, 1e-250)) == pytest.approx(ref)


def test_adjacent_floats_preserve_a_small_nonzero_variance():
    base = 10000.0
    one_ulp = np.spacing(base)
    # Deviations from the exact mean are -h/4, 3h/4, -h/4, -h/4. Sample SD = h/2.
    values = np.array([base, base + one_ulp, base, base])
    expected = 2 * base / one_ulp + 0.5
    assert sharpe(values) == pytest.approx(expected, rel=4e-16)
    m = SharpeMoments.from_returns(values)
    assert m.skewness == pytest.approx(2 / sqrt(3))
    assert m.kurtosis == pytest.approx(7 / 3)


@pytest.mark.parametrize(
    "x", [[], [1], [1, 1], [1, np.nan], [1, np.inf], [[1, 2]], [1j, 2j]]
)
def test_invalid_sharpe(x):
    with pytest.raises(ValueError):
        sharpe(x)


@pytest.mark.parametrize(("phi", "printed"), [(-0.2, 4.17), (0, 3.46), (0.2, 2.88)])
def test_lo_table_2_against_direct_covariance_matrix(phi, printed):
    index = np.arange(12)
    cov = phi ** np.abs(index[:, None] - index)
    factor = aggregation_multiplier(phi ** np.arange(1, 12))
    assert factor == pytest.approx(12 / sqrt(cov.sum()))
    assert round(factor, 2) == printed


def test_sample_aggregation_against_double_sum():
    x = np.array([-2, 1, 3, -2, 0, 2, 5, 4.0])
    centered = x - x.mean()

    def gamma(lag):
        return sum(centered[i] * centered[i + lag] for i in range(len(x) - lag)) / len(
            x
        )

    var = sum(gamma(abs(i - j)) for i in range(3) for j in range(3))
    assert aggregated_sharpe(x, 3) == pytest.approx(
        3 * mean(x) / stdev(x) * sqrt(gamma(0) / var)
    )
    assert aggregated_sharpe(x, 1) == pytest.approx(sharpe(x))
    with pytest.raises(ValueError):
        aggregated_sharpe(x, 9)
    with pytest.raises(ValueError):
        aggregation_multiplier([-1])
    with pytest.raises(ValueError):
        aggregation_multiplier([1.1])


def test_moment_convention_and_psr_reference():
    x = np.array([0.01, 0.05, -0.06, 0.02, 0.008, 0.003])
    m = SharpeMoments.from_returns(x)
    assert m.skewness == pytest.approx(skew(x, bias=True))
    assert m.kurtosis == pytest.approx(kurtosis(x, fisher=False, bias=True))
    sr = mean(x) / stdev(x)
    variance = 1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) * sr**2 / 4
    z = (sr - 0.03) * sqrt((len(x) - 1) / variance)
    assert probabilistic_sharpe(m, 0.03) == pytest.approx((1 + erf(z / sqrt(2))) / 2)
    assert probabilistic_sharpe(m, m.sr) == 0.5


@pytest.mark.parametrize(
    ("n", "skewness", "kurt", "published"),
    [(100, -3, 10, 0.9004), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)],
)
def test_deflated_sharpe_paper_numerical_example(n, skewness, kurt, published):
    m = SharpeMoments(1250, 2.5 / sqrt(250), skewness, kurt)
    assert deflated_sharpe(m, sqrt(0.5 / 250), n) == pytest.approx(published, abs=5e-5)


def test_deflation_boundary_and_monotonicity():
    m = SharpeMoments(100, 0.16, 0, 3)
    assert deflated_sharpe(m, 0.11, 1) == probabilistic_sharpe(m)
    assert deflated_sharpe(m, 0, 200) == probabilistic_sharpe(m)
    assert deflated_sharpe(m, 0.11, 50) < deflated_sharpe(m, 0.11, 5)
    assert np.isfinite(expected_max_sharpe(1, 10**20))
    for spread, trials in [(-1, 2), (1, 0), (1, 2.1), (np.nan, 1), (1, True)]:
        with pytest.raises(ValueError):
            expected_max_sharpe(spread, trials)


def test_moment_degeneracy():
    for m in [
        SharpeMoments(3, 0, 0, 3),
        SharpeMoments(4, 2, 1, 2),
        SharpeMoments(4, 1, 3, 3),
    ]:
        with pytest.raises(ValueError):
            probabilistic_sharpe(m)
    with pytest.raises(ValueError):
        SharpeMoments.from_returns([1, 2, 3])
