"""Exercise the label, chronology and fitting APIs with a small dated synthetic sample."""

import numpy as np

from fml_lab.labeling import label_events, trailing_volatility
from fml_lab.meta import fit_gate_asof
from fml_lab.simulation import regime_market
from fml_lab.validation import EventTimes, walk_forward


def main():
    market = regime_market(320, seed=17)
    d = np.arange(16, 310, 5)
    x = np.column_stack([market.side[d], market.public_proxy[d]])
    widths = np.expm1(trailing_volatility(market.price, 16)[d])
    outcomes = label_events(
        market.price, d, market.side[d], widths, horizon=4, cost=0.0006
    )
    times = EventTimes(d - 16, d, outcomes.end)
    for left, right in [(120, 180), (180, 240), (240, 310)]:
        (fold,) = walk_forward(times, [left, right])
        gate = fit_gate_asof(x, outcomes.meta, times, left)
        np.testing.assert_array_equal(fold.train, gate.training_rows)
        prob = gate.predict_proba(x[fold.test], d[fold.test])
        print(
            f"test=[{left}, {right})  last training label={times.end[fold.train].max()}  "
            f"opportunities={len(fold.test)}  accepted={(prob >= 0.5).sum()}"
        )


if __name__ == "__main__":
    main()
