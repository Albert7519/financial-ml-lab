"""Recreate the comparison figure from the saved simulation ledger."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result, target):
    runs = result["runs"]
    names = ("iid_null", "one_edge", "correlated_null", "skewed_null")
    samples = [
        [s["pbo"] for run in runs for s in run["selection"] if s["scenario"] == name]
        for name in names
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    fig.suptitle(
        f"Synthetic validation · {len(runs)} independent paths per setting",
        fontweight="bold",
        fontsize=14,
    )
    boxes = left.boxplot(
        samples,
        patch_artist=True,
        showfliers=False,
        widths=0.56,
        medianprops={"color": "#182739", "linewidth": 1.8},
    )
    for patch, color in zip(
        boxes["boxes"], ["#bbd9e3", "#77b8ac", "#bbd9e3", "#bbd9e3"], strict=True
    ):
        patch.set_facecolor(color)
    left.axhline(0.5, color="#888888", ls=":", lw=1, zorder=0)
    left.set(
        xticks=range(1, 5),
        xticklabels=[
            "IID\nnull",
            "One skilled\ntrial",
            "Correlated\nnull",
            "Skewed\nnull",
        ],
        ylabel="CSCV probability",
        ylim=(-0.04, 1.04),
        title="Backtest overfitting",
    )
    markets = ("no_edge", "planted", "heston_merton")
    for y, name in enumerate(markets):
        rows = [
            m["variants"]
            for run in runs
            for m in run["markets"]
            if m["scenario"] == name
        ]
        delta = np.array(
            [
                v["barrier_gate"]["net_bps"] - v["barrier_no_proxy"]["net_bps"]
                for v in rows
            ]
        )
        half_ci = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        right.errorbar(
            delta.mean(), y, xerr=half_ci, fmt="o", ms=7, color="#267b72", capsize=4
        )
    right.axvline(0, color="#888888", ls=":", lw=1, zorder=0)
    right.set(
        yticks=range(3),
        yticklabels=["No edge", "Planted edge", "Heston–Merton"],
        ylim=(-0.5, 2.5),
        xlabel="Paired change in net bp per opportunity",
        title="Increment from adding the public proxy",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y" if ax is left else "x", color="#e0e6e8", lw=0.7)
        ax.set_axisbelow(True)
    fig.supxlabel(
        "Boxes show medians, IQRs and 1.5-IQR whiskers. Points show means with 95% Monte Carlo intervals.",
        fontsize=9,
        color="#4a545a",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/comparison.png"))
    args = parser.parse_args()
    plot(json.loads(args.input.read_text(encoding="utf8")), args.output)
