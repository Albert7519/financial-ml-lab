import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]


def test_winner_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    fresh = runpy.run_path(str(ROOT / "examples/export_summary.py"))["summary"]()
    saved = json.loads((ROOT / "summary.json").read_text())
    assert fresh == saved
    assert saved["scenarios"]["iid_null"]["psr"] == 76
    assert saved["scenarios"]["iid_null"]["dsr"] == 0
    assert all(abs(p["mean_test_sharpe"]) < 2 * p["test_mc_se"] for p in saved["pools"])


def test_annual_sharpe_sample_std():
    annual = runpy.run_path(str(ROOT / "examples/selection_experiment.py"))[
        "annual_sharpe"
    ]
    x = np.array([[[1.0, 2.0, 3.0]]])
    assert np.isclose(annual(x)[0, 0], 2 * np.sqrt(252))
