import numpy as np
import pytest

from fml_lab.experiments.numerics import zero_sum_null
from fml_lab.simulation import ar1_returns, heston_merton_prices, regime_market


def test_ar1_marginal_and_dependence():
    x = ar1_returns(50000, 0.55, 0.04, 0.3, 21)
    assert x.mean() == pytest.approx(0.04, abs=0.012)
    assert x.std() == pytest.approx(0.3, abs=0.008)
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(0.55, abs=0.016)
    np.testing.assert_array_equal(x[:5], ar1_returns(5, 0.55, 0.04, 0.3, 21))
    for phi in [-1, 1, np.inf]:
        with pytest.raises(ValueError):
            ar1_returns(5, phi, 0, 1, 2)


def test_regime_process_public_clock_and_two_bar_delay():
    prefix = regime_market(65, 188)
    full = regime_market(152, 188)
    for field in ("price", "side", "public_proxy"):
        np.testing.assert_array_equal(getattr(full, field)[:65], getattr(prefix, field))
    null = regime_market(152, 188, edge=0)
    np.testing.assert_array_equal(full.side, null.side)
    np.testing.assert_array_equal(full.public_proxy, null.public_proxy)
    np.testing.assert_array_equal(full.price[:2], null.price[:2])
    effect = np.diff(np.log(full.price / null.price))
    np.testing.assert_allclose(np.abs(effect[1:]), 0.006, atol=1e-14)
    assert set(np.unique(full.side)) == {-1, 1}


def test_heston_first_step_against_explicit_jump_and_diffusion():
    seed = 97
    rng = np.random.default_rng(seed)
    zp, _, zj = rng.standard_normal(3)
    count = rng.poisson(121 / 252)
    expected = (
        (0.1 - 0.029 / 2 - 121 * np.expm1(-0.000709 + 0.0119**2 / 2)) / 252
        + np.sqrt(0.029 / 252) * zp
        - count * 0.000709
        + np.sqrt(count) * 0.0119 * zj
    )
    short = heston_merton_prices(15, seed)
    assert short[1] / short[0] == pytest.approx(np.exp(expected))
    np.testing.assert_array_equal(short, heston_merton_prices(500, seed)[:15])
    assert np.all(short > 0)


def test_bridge_closes_and_has_the_correct_first_step_law():
    x = zero_sum_null(303, 40, 5000)
    np.testing.assert_allclose(x.sum(axis=0), 0, atol=2e-13)
    assert x[0].var() == pytest.approx(39 / 40, abs=0.05)
