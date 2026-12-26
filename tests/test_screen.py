import json
from pathlib import Path
import numpy as np
import pytest
from fml_lab.experiments.screen import classify, audit, run, interval
from fml_lab.sharpe import SharpeMoments, column_sharpes, deflated_sharpe


def test_agrees_with_scalar():
    raw = np.random.default_rng(82).normal(size=(6, 192, 16))
    for shift in (0, 0.3):
        rows = classify(raw, shift)
        for i, x in enumerate(raw):
            y = x.copy()
            y[:, 0] += shift
            scores = column_sharpes(y)
            j = scores.argmax()
            assert rows["winner"][i] == j
            observed = SharpeMoments.from_returns(y[:, j])
            for key, sample in [("dsr", y), ("diagnostic", x)]:
                expected = deflated_sharpe(
                    observed, column_sharpes(sample).std(ddof=1), 16
                )
                assert rows[key][i] == pytest.approx(expected, abs=1e-12)


def test_no_edge_and_accounting():
    grid = run(n=7)
    assert len(grid["cells"]) == 96
    for c in grid["cells"]:
        assert c["selected"] >= c["kept"]
        assert c["kept"] + c["false_pass"] <= c["psr_pass"] <= 7
        assert c["restored"] - c["removed"] == c["matched_kept"] - c["kept"]
        if not c["edge"]:
            assert c["selected"] == 0 and c["bar"] == c["matched_bar"]


def test_recount():
    p = Path(__file__).parents[1] / "reports"
    result = audit(json.loads((p / "results.json").read_text()))
    assert result["panels"]["one_edge"]["selected"] == 125
    assert result["panels"]["one_edge"]["kept"] == 59
    assert result["validation"]["planted"]["same"] == 106


def test_interval_and_degeneracy():
    assert interval(0, 0) is None
    assert interval(0, 128)[1] > 0.02
    with pytest.raises(ValueError):
        classify(np.ones((2, 192, 4)), 0.3)
