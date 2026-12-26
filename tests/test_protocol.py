import json

import numpy as np
import pytest

from fml_lab.experiments.__main__ import main
from fml_lab.experiments.events import (
    ARCHIVE,
    HORIZON,
    LOOKBACK,
    TRAIN,
    _outcomes,
    compare_archive,
    design,
    market_study,
    trade_metrics,
)
from fml_lab.experiments.report import render
from fml_lab.labeling import label_events
from fml_lab.meta import fit_gate_asof
from fml_lab.simulation import Market, regime_market
from fml_lab.validation import EventTimes


def test_replay_against_physically_truncated_market():
    market = regime_market(180, 556)
    d = np.arange(LOOKBACK, 165, 3)
    original = design(market, d)
    outcomes = _outcomes(market.price, original)
    cutoff = 111
    # Recreate exactly what a researcher could have at that time, including unresolved labels.
    small = Market(
        *(getattr(market, k)[: cutoff + 1] for k in ("price", "side", "public_proxy"))
    )
    short = design(small, d[d <= cutoff])
    observed = _outcomes(small.price, short)
    np.testing.assert_array_equal(
        original.features[: len(short.features)], short.features
    )
    mature = outcomes.end < cutoff
    mature &= outcomes.end >= 0
    np.testing.assert_array_equal(
        outcomes.meta[mature], observed.meta[mature[: len(short.decisions)]]
    )

    def train(data, y):
        return fit_gate_asof(
            data.features,
            y.meta,
            EventTimes(data.decisions - LOOKBACK, data.decisions, y.end),
            cutoff,
        )

    full_model, short_model = train(original, outcomes), train(short, observed)
    np.testing.assert_array_equal(full_model.training_rows, short_model.training_rows)
    np.testing.assert_array_equal(full_model.coefficients, short_model.coefficients)
    x = original.features[d == cutoff + 1]
    np.testing.assert_array_equal(
        full_model.predict_proba(x, [cutoff + 1]),
        short_model.predict_proba(x, [cutoff + 1]),
    )


def test_future_prices_cannot_change_resolved_outcomes():
    p = regime_market(130, 5).price
    d = np.arange(20, 90)
    y = label_events(p, d, np.ones(len(d)), np.full(len(d), 0.01), horizon=HORIZON)
    mutated = p.copy()
    mutated[91:] *= np.linspace(2, 9, len(p) - 91)
    z = label_events(
        mutated, d, np.ones(len(d)), np.full(len(d), 0.01), horizon=HORIZON
    )
    observed = (y.end >= 0) & (y.end <= 90)
    np.testing.assert_array_equal(y.end[observed], z.end[observed])
    np.testing.assert_array_equal(y.net[observed], z.net[observed])


def test_outer_holdout_cannot_choose_candidate():
    rng = np.random.default_rng(941)
    d = np.arange(ARCHIVE) * 5 + 20
    times = EventTimes(d - 16, d, d + 4)
    panel = rng.normal(size=(ARCHIVE, 8))
    later = rng.normal(size=(64, 8))
    dates = np.arange(64) * 5 + 2000
    outer = EventTimes(dates - 16, dates, dates + 4)
    a = compare_archive(times, panel, outer, later)
    b = compare_archive(times, panel, outer, -later)
    for left, right in zip(a, b, strict=True):
        assert left["votes"] == right["votes"] and left["chosen"] == right["chosen"]
        assert left["family_choices"] == right["family_choices"]
        assert left["outer_sr"] == pytest.approx(-right["outer_sr"])
        if left["method"] in ("cpcv", "purged"):
            assert left["mean_overlap"] == 0
        if left["method"] == "forward":
            assert left["mean_later_rows"] == 0
    with pytest.raises(ValueError):
        compare_archive(
            times, panel, EventTimes(dates - 2000, dates - 2000, dates - 1996), later
        )


def test_no_trade_and_drawdown_include_cash_and_initial_equity():
    flat = trade_metrics(np.array([-0.2, -0.1]), np.zeros(2))
    assert flat["sr"] is None and flat["drawdown"] == 0
    down = trade_metrics(np.array([-0.2, 0.05]), np.ones(2))
    assert down["drawdown"] == pytest.approx(0.2)


def test_optimizer_near_stationary_solution_keeps_all_replicates():
    run = market_study(np.random.SeedSequence([1729, 124, 2]), "no_edge")
    assert run["last_fit_label"] < run["fit_cutoff"] == LOOKBACK + 5 * TRAIN
    assert run["archive_last_end"] < run["outer_cutoff"]


def test_cli_report_roundtrip_and_seed_replay(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        main(["--seed", "72", "--replications", "2", "--output", str(path)])
    assert (first / "results.json").read_bytes() == (
        second / "results.json"
    ).read_bytes()
    data = json.loads((first / "results.json").read_text())
    assert data["data_origin"] == "synthetic"
    assert render(data) == (first / "report.md").read_text()
    planted = next(m for m in data["runs"][0]["markets"] if m["scenario"] == "planted")
    ledger = planted["event_ledger"]
    d = np.array(ledger["decision"])
    end = np.array(ledger["label_end"])
    np.testing.assert_array_equal(
        ledger["fit_rows"], np.flatnonzero((end >= 0) & (end < planted["fit_cutoff"]))
    )
    row_ids = np.array(ledger["predicted_rows"])
    hold = d[row_ids] >= planted["outer_cutoff"]
    weights = np.asarray(ledger["candidate_weights"])[hold]
    net = np.asarray(ledger["net"])[row_ids[hold]]
    for scheme in planted["cv"]:
        pnl = weights[:, scheme["chosen"]] * net
        assert scheme["outer_bps"] == pytest.approx(pnl.mean() * 10_000)
        assert scheme["outer_sr"] == pytest.approx(pnl.mean() / pnl.std(ddof=1))
    for rep in data["runs"]:
        for market in rep["markets"]:
            assert (
                market["last_fit_label"] < market["fit_cutoff"] < market["outer_cutoff"]
            )
            assert market["archive_last_end"] < market["outer_cutoff"]
