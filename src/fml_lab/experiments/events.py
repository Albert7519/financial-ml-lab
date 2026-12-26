"""Paired, chronological event experiments and retrospective archive comparisons."""

from dataclasses import dataclass

import numpy as np

from ..labeling import label_events, trailing_volatility
from ..meta import fit_gate_asof
from ..overfitting import cscv_pbo, rank_trial
from ..sharpe import (
    SharpeMoments,
    column_sharpes,
    deflated_sharpe,
    probabilistic_sharpe,
    sharpe,
)
from ..simulation import Market, heston_merton_prices, regime_market
from ..validation import (
    EventTimes,
    archive_splits,
    cpcv,
    purged_kfold,
    stitch_paths,
    walk_forward,
)

LOOKBACK = 16
HORIZON = 4
STRIDE = HORIZON + 1
COST = 0.0006
TRAIN, ARCHIVE, FORWARD = 256, 240, 240
OUTER_ROW = TRAIN + ARCHIVE + 1
EVENTS = OUTER_ROW + FORWARD
POLICIES = (
    "primary",
    "p40",
    "p50",
    "p60",
    "low_proxy",
    "long",
    "short",
    "momentum_agrees",
)
FAMILIES = ((0,), (1, 2, 3), (4, 7), (5, 6))


@dataclass(frozen=True)
class Design:
    decisions: np.ndarray
    sides: np.ndarray
    widths: np.ndarray
    features: np.ndarray


def design(market, decisions):
    """Use public fields at d and prices from [d-L, d]; labels have a separate API."""
    vol = trailing_volatility(market.price, LOOKBACK)[decisions]
    if np.any(~np.isfinite(vol) | (vol <= 0)):
        raise ValueError("scheduled decisions require a positive, warmed-up volatility")
    sides = market.side[decisions]
    last_move = np.log(market.price[decisions] / market.price[decisions - 1]) / vol
    x = np.column_stack([sides, last_move, market.public_proxy[decisions]])
    return Design(decisions, sides, np.expm1(vol), x)


def _outcomes(price, data, *, fixed=False):
    level = None if fixed else 1.0
    return label_events(
        price,
        data.decisions,
        data.sides,
        data.widths,
        horizon=HORIZON,
        profit=level,
        stop=level,
        cost=COST,
    )


def trade_metrics(net, weight):
    """All scheduled, nonoverlapping opportunities share the same denominator."""
    pnl = weight * net
    active = weight > 0
    positive = net > 0
    tp = (active & positive).sum()
    equity = np.r_[1.0, np.cumprod(1 + pnl)]
    return dict(
        trades=int(active.sum()),
        slots=len(pnl),
        winners=int(positive.sum()),
        tp=int(tp),
        net_bps=float(pnl.mean() * 10000),
        sr=sharpe(pnl) if np.max(pnl) != np.min(pnl) else None,
        drawdown=float(np.max(1 - equity / np.maximum.accumulate(equity))),
    )


def _gate(data, outcomes, columns):
    times = EventTimes(data.decisions - LOOKBACK, data.decisions, outcomes.end)
    x = data.features[:, columns]
    model = fit_gate_asof(x, outcomes.meta, times, int(data.decisions[TRAIN]))
    prob = model.predict_proba(x[TRAIN:], data.decisions[TRAIN:])
    return prob, model.training_rows


def _candidate_weights(data, probability):
    sides, last_move, proxy = data.features[TRAIN:].T
    indicators = [
        np.ones(len(sides)),
        probability >= 0.40,
        probability >= 0.50,
        probability >= 0.60,
        proxy < 0,
        sides > 0,
        sides < 0,
        sides * last_move > 0,
    ]
    # Floor avoids undefined Sharpe for dormant policies in small archive folds.
    return 0.25 + 0.75 * np.column_stack(indicators)


def compare_archive(times, returns, outer_times, outer_returns):
    """Select before the first lockbox decision, then score the locked policies."""
    if not len(outer_times.decision) or np.any(outer_times.end < 0):
        raise ValueError("forward scoring requires dated, resolved evaluation events")
    if returns.shape != (len(times.end), len(POLICIES)) or outer_returns.shape != (
        len(outer_times.end),
        len(POLICIES),
    ):
        raise ValueError("return panels must match their clocks and the policy ledger")
    if np.any(times.end < 0) or np.any(times.end >= outer_times.decision[0]):
        raise ValueError("the archive must be fully observed before outer selection")
    groups = 6
    starts = [part[0] for part in np.array_split(times.decision, groups)]
    edges = [*starts, int(times.decision[-1]) + 1]
    methods = {
        "blocked": archive_splits(times, groups, purge=False),
        "purged": purged_kfold(times, groups, embargo=3),
        "cpcv": cpcv(times, groups, 2, embargo=3),
        "forward": walk_forward(times, edges),
    }
    rows = []
    for name, splits in methods.items():
        winners, heldout, rank_fail, overlaps, later, train_sizes = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        family_votes = np.zeros(len(POLICIES), dtype=int)
        for fold in splits:
            train, test = fold.train, fold.test
            if len(train) == 0 and name == "forward":
                continue  # first window has no pre-archive returns from these policies
            in_scores = column_sharpes(returns[train])
            trial = rank_trial(in_scores, column_sharpes(returns[test]))
            for family in FAMILIES:
                best = np.argmax(in_scores[list(family)])
                family_votes[family[best]] += 1
            winners.append(trial.winner)
            heldout.append(returns[test, trial.winner])
            rank_fail.append(trial.logit <= 0)
            # Independent pairwise audit, on raw footprints before any embargo extension.
            collision = (times.start[train, None] <= times.end[test]) & (
                times.end[train, None] >= times.start[test]
            )
            overlaps.append(int(np.any(collision, axis=1).sum()))
            later.append(
                int(
                    np.count_nonzero(times.decision[train] > times.decision[test].min())
                )
            )
            train_sizes.append(len(train))
        votes = np.bincount(winners, minlength=returns.shape[1])
        chosen = int(np.argmax(votes))
        family_choices = [
            family[np.argmax(family_votes[list(family)])] for family in FAMILIES
        ]
        paths = (
            stitch_paths(times, groups, 2, heldout)
            if name == "cpcv"
            else np.concatenate(heldout)[None, :]
        )
        path_sr = [sharpe(path) for path in paths]
        # Test data first affect the reported return, after the voting rule has been applied.
        future = outer_returns[:, chosen]
        # A fresh four-column experiment on genuinely forward returns. This
        # second audit is performed only after the entire lockbox has matured.
        family_panel = outer_returns[:, family_choices]
        family_scores = column_sharpes(family_panel)
        best_moments = SharpeMoments.from_returns(
            family_panel[:, np.argmax(family_scores)]
        )
        rows.append(
            dict(
                method=name,
                folds=len(winners),
                paths=len(paths),
                path_slots=paths.shape[1],
                winners=winners,
                votes=votes.tolist(),
                chosen=chosen,
                mean_train_rows=float(np.mean(train_sizes)),
                mean_overlap=float(np.mean(overlaps)),
                mean_later_rows=float(np.mean(later)),
                fold_rank_failure=float(np.mean(rank_fail)),
                archive_path_srs=path_sr,
                outer_sr=sharpe(future),
                outer_bps=float(future.mean() * 10000),
                family_choices=family_choices,
                outer_family_pbo=cscv_pbo(family_panel, 8).probability,
                outer_family_psr=probabilistic_sharpe(best_moments),
                outer_family_dsr4=deflated_sharpe(
                    best_moments, family_scores.std(ddof=1), len(FAMILIES)
                ),
            )
        )
    return rows


def market_study(seed, scenario, *, include_ledger=False):
    decisions = LOOKBACK + STRIDE * np.arange(EVENTS)
    n_bars = int(decisions[-1] + STRIDE + 1)
    if scenario == "heston_merton":
        price = heston_merton_prices(n_bars, seed)
        side = np.ones(n_bars)
        side[5:] = np.where(price[5:] >= price[:-5], 1, -1)
        # Public volatility proxy, derived only from prices seen through each bar.
        vol = trailing_volatility(price, LOOKBACK)
        market = Market(price, side, np.log(vol / 0.011))
    elif scenario in ("planted", "no_edge"):
        market = regime_market(
            n_bars, seed, edge=0.006 if scenario == "planted" else 0.0
        )
    else:
        raise ValueError("unknown market scenario")
    data = design(market, decisions)
    barrier, fixed = (
        _outcomes(market.price, data),
        _outcomes(market.price, data, fixed=True),
    )
    full, fit_rows = _gate(data, barrier, slice(None))
    without_proxy, _ = _gate(data, barrier, slice(0, 2))
    fixed_prob, _ = _gate(data, fixed, slice(None))
    hold = slice(OUTER_ROW, None)
    offset = OUTER_ROW - TRAIN
    p = full[offset:]
    n = len(p)
    variants = {
        "fixed_primary": (fixed.net[hold], np.ones(n)),
        "fixed_gate": (fixed.net[hold], (fixed_prob[offset:] >= 0.5).astype(float)),
        "barrier_primary": (barrier.net[hold], np.ones(n)),
        "barrier_no_proxy": (
            barrier.net[hold],
            (without_proxy[offset:] >= 0.5).astype(float),
        ),
        "barrier_gate": (barrier.net[hold], (p >= 0.5).astype(float)),
        "barrier_sized": (barrier.net[hold], np.maximum(0, 2 * p - 1)),
    }
    evaluation = {key: trade_metrics(net, w) for key, (net, w) in variants.items()}
    weights = _candidate_weights(data, full)
    panel = weights * barrier.net[TRAIN:, None]
    a = slice(TRAIN, TRAIN + ARCHIVE)
    archive_times = EventTimes(decisions[a] - LOOKBACK, decisions[a], barrier.end[a])
    outer_times = EventTimes(
        decisions[hold] - LOOKBACK, decisions[hold], barrier.end[hold]
    )
    rows = compare_archive(archive_times, panel[:ARCHIVE], outer_times, panel[offset:])
    result = dict(
        scenario=scenario,
        fit_cutoff=int(decisions[TRAIN]),
        last_fit_label=int(barrier.end[fit_rows].max()),
        archive_last_end=int(archive_times.end.max()),
        outer_cutoff=int(decisions[OUTER_ROW]),
        outer_last_end=int(barrier.end[-1]),
        variants=evaluation,
        cv=rows,
        label_agreement=float(np.mean(barrier.meta[hold] == fixed.meta[hold])),
        touches={
            str(k): int(v)
            for k, v in zip(*np.unique(barrier.touch[hold], return_counts=True))
        },
    )
    if include_ledger:
        result["event_ledger"] = dict(
            feature_start=(decisions - LOOKBACK).tolist(),
            decision=decisions.tolist(),
            entry=barrier.entry.tolist(),
            label_end=barrier.end.tolist(),
            side=data.sides.tolist(),
            width=data.widths.tolist(),
            features=data.features.tolist(),
            touch=barrier.touch.tolist(),
            meta=barrier.meta.tolist(),
            net=barrier.net.tolist(),
            fit_rows=fit_rows.tolist(),
            predicted_rows=list(range(TRAIN, EVENTS)),
            probability=full.tolist(),
            candidate_weights=weights.tolist(),
            fixed_end=fixed.end.tolist(),
            fixed_net=fixed.net.tolist(),
        )
    return result
