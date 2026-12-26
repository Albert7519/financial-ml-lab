"""Split discovery into selection and screening. Synthetic Gaussian returns only.

The pilot audits an existing experiment. The larger grid is exploratory: its design
was chosen after reading the pilot. Each cell uses the same latent shocks.
"""

import json
from pathlib import Path
from math import sqrt
import numpy as np
from scipy.special import ndtr
from ..sharpe import expected_max_sharpe

LENGTHS = (96, 192, 384, 768)
POOLS = (4, 16, 64)
EDGES = (0, 0.1, 0.2, 0.3)
RHO = (0.0, 0.6)
CUT = 0.95


def interval(k, n):
    """Wilson 95% limits for an independent-path proportion, not a simultaneous band."""
    if not n:
        return None
    z = 1.959963984540054
    mid = (k + z * z / 2) / (n + z * z)
    d = z * sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(max(0.0, mid - d), 6), round(min(1.0, mid + d), 6)]


def classify(values, edge):
    """One row per world. Only the first candidate may carry signal.

    Removing the known shift from *all* scores gives the matched all-noise panel.
    This counterfactual uses unavailable information in an empirical application.
    """
    b, t, n = values.shape
    if n < 2 or b < 1 or t < 4 or not np.isfinite(values).all():
        raise ValueError("Expect finite paths x time x candidates")
    sd = values.std(axis=1, ddof=1)
    if not (sd > 0).all():
        raise ValueError("Constant series")
    sr = values.mean(axis=1) / sd
    null_spread = sr.std(axis=1, ddof=1)
    sr[:, 0] += edge / sd[:, 0]
    win = sr.argmax(axis=1)
    ix = np.arange(b)
    best = sr[ix, win]
    # The mean shift leaves centred observations unchanged.
    series = values[ix, :, win]
    centred = (series - series.mean(1, keepdims=True)) / series.std(1, keepdims=True)
    skew = (centred**3).mean(1)
    kurt = (centred**4).mean(1)
    scale = np.sqrt((t - 1) / (1 - skew * best + (kurt - 1) * best**2 / 4))
    multiplier = expected_max_sharpe(1.0, n)
    bar = multiplier * sr.std(axis=1, ddof=1)
    matched = multiplier * null_spread
    return dict(
        winner=win,
        psr=ndtr(scale * best),
        dsr=ndtr(scale * (best - bar)),
        diagnostic=ndtr(scale * (best - matched)),
        bar=bar,
        matched=matched,
    )


def cell(shocks, edge):
    q = classify(shocks, edge)
    selected = (q["winner"] == 0) & (edge > 0)
    passed = q["dsr"] >= CUT
    oracle = q["diagnostic"] >= CUT
    return np.array(
        [
            selected.sum(),
            (passed & selected).sum(),
            (passed & ~selected).sum(),
            (q["psr"] >= CUT).sum(),
            (oracle & selected).sum(),
            (selected & ~passed & oracle).sum(),
            (selected & passed & ~oracle).sum(),
            q["bar"].sum(),
            q["matched"].sum(),
        ]
    )


def run(n=2048, seed=731409):
    if n < 1:
        raise ValueError("Positive replication count required")
    rng = np.random.default_rng(seed)
    totals = {
        (t, m, e, r): np.zeros(9)
        for t in LENGTHS
        for m in POOLS
        for e in EDGES
        for r in RHO
    }
    for start in range(0, n, 32):
        noise = rng.standard_normal((min(32, n - start), max(LENGTHS), max(POOLS) + 1))
        for r in RHO:
            draws = sqrt(r) * noise[:, :, :1] + sqrt(1 - r) * noise[:, :, 1:]
            for t in LENGTHS:
                for m in POOLS:
                    x = draws[:, :t, :m]
                    for e in EDGES:
                        totals[t, m, e, r] += cell(x, e)
    result = []
    for (t, m, e, r), v in totals.items():
        chosen, kept, false, psr, diag, gain, loss = map(int, v[:7])
        result.append(
            dict(
                t=t,
                m=m,
                edge=e,
                rho=r,
                selected=chosen,
                kept=kept,
                false_pass=false,
                psr_pass=psr,
                matched_kept=diag,
                restored=gain,
                removed=loss,
                bar=round(v[-2] / n, 6),
                matched_bar=round(v[-1] / n, 6),
                conditional_ci=interval(kept, chosen),
                all_ci=interval(kept if e else false, n),
            )
        )
    return dict(seed=seed, paths=n, threshold=CUT, cells=result)


def audit(ledger):
    runs = ledger["runs"]
    assert len({r["id"] for r in runs}) == len(runs)
    panel = {}
    for name in ("iid_null", "one_edge", "correlated_null", "skewed_null"):
        rows = [next(s for s in r["selection"] if s["scenario"] == name) for r in runs]
        true = [s for s in rows if name == "one_edge" and s["winner"] == 0]
        panel[name] = dict(
            paths=len(rows),
            selected=len(true),
            kept=sum(s["dsr"] >= CUT for s in true),
            dsr_pass=sum(s["dsr"] >= CUT for s in rows),
            psr_pass=sum(s["psr"] >= CUT for s in rows),
        )
    validation = {}
    for name in ("no_edge", "planted", "heston_merton"):
        cv = [
            {
                s["method"]: s
                for s in next(m for m in r["markets"] if m["scenario"] == name)["cv"]
            }
            for r in runs
        ]
        diff = np.array([m["cpcv"]["outer_sr"] - m["forward"]["outer_sr"] for m in cv])
        same = [m["cpcv"]["chosen"] == m["forward"]["chosen"] for m in cv]
        assert np.all(diff[same] == 0)
        validation[name] = dict(
            same=sum(same),
            ahead=int((diff > 0).sum()),
            behind=int((diff < 0).sum()),
            delta=round(float(diff.mean()), 7),
            mcse=round(float(diff.std(ddof=1) / sqrt(len(diff))), 7),
        )
    return dict(panels=panel, validation=validation)


if __name__ == "__main__":
    path = Path("reports")
    result = run()
    result["pilot"] = audit(json.loads((path / "results.json").read_text()))
    (path / "screen.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
