import numpy as np
import pytest
from scipy.optimize import brentq

from fml_lab.meta import fit_gate_asof
from fml_lab.validation import EventTimes


def test_independent_logistic_optimum_and_probability():
    x = np.tile([[-1.0], [1.0]], (8, 1))
    t = EventTimes(np.arange(16), np.arange(16), np.arange(16) + 1)
    y = (x[:, 0] > 0).astype(int)
    model = fit_gate_asof(x, y, t, 20, penalty=0.1)
    b = brentq(lambda w: 0.1 * w - 1 / (1 + np.exp(w)), 0, 10)
    assert model.intercept == pytest.approx(0, abs=1e-10)
    assert model.coefficients[0] == pytest.approx(b, abs=5e-7)
    np.testing.assert_allclose(
        model.predict_proba([[-2], [2]], [20, 21]),
        1 / (1 + np.exp(-b * np.array([-2, 2]))),
        rtol=1e-6,
    )


def test_poisoned_future_and_long_immature_label_do_not_change_fit():
    d = np.arange(15)
    ends = d + 1
    ends[1] = 14
    t = EventTimes(d, d, ends)
    x = np.column_stack([np.cos(d), d]).astype(float)
    labels = (d % 2).astype(float)
    a = fit_gate_asof(x, labels, t, 8)
    np.testing.assert_array_equal(a.training_rows, [0, 2, 3, 4, 5, 6])
    x[ends >= 8] = np.nan
    labels[ends >= 8] = 999
    b = fit_gate_asof(x, labels, t, 8)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    np.testing.assert_array_equal(a.center, b.center)
    with pytest.raises(ValueError):
        a.predict_proba([[0, 1]], [7])


def test_single_class_constant_feature_and_missing_training():
    d = np.arange(5)
    t = EventTimes(d, d, d)
    x = np.ones((5, 2))
    m = fit_gate_asof(x, [0] * 5, t, 4)
    assert m.predict_proba([[1, 1]], [4])[0] == pytest.approx(0.5 / 5)
    regular = fit_gate_asof(x, [1, 0, 1, 0, 1], t, 4)
    assert regular.predict_proba([[1, 1]], [4])[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fit_gate_asof(x, [1] * 5, t, 0)
    with pytest.raises(ValueError):
        fit_gate_asof(x, [1, 2, 1, 1, 1], t, 4)
    with pytest.raises(ValueError):
        m.predict_proba([[1]], [6])
