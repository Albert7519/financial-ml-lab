# Financial ML Lab

[Try the interactive demo](https://albert7519.github.io/projects/financial-ml/)

**How often does a winning backtest survive the search that produced it?**

[中文说明](README.zh-CN.md) · [Offline explorer](index.html) · [Study report](reports/report.md) · [Path ledger](reports/results.json) · [Method notes](docs/protocol.md)

In 2,048 simulated trials, choosing the best of 64 independent zero-skill candidates lifted the mean annualised training Sharpe to **2.36**. Scoring the same winners on independent returns gave **−0.03**. Open `index.html` locally to change the pool size and inspect Monte Carlo intervals.

![Mean Sharpe by pool size](figure.svg)

A second experiment uses 16 candidates and 128 paths. With no signal, **76 of 128** winners crossed the 0.95 probabilistic Sharpe threshold. Applying a deflated Sharpe adjustment reduced that count to **zero**. Change the data generator in the explorer to see what that correction costs when one strategy has an advantage.

![Controlled experiments across four search panels and three simulated markets](reports/comparison.png)

## Reproduce

From a fresh Python 3.12 environment, run the following from this directory. No market data feeds, accounts or downloads are needed after installation.

```sh
python -m pip install -c requirements-reproduction.txt -e '.[test,figures]'
python -m pytest -q
python examples/selection_experiment.py
python -m fml_lab.experiments --seed 1729 --replications 128 --output replay
python examples/plot_results.py --input replay/results.json --output replay/comparison.png
```

Compare the replay with the checked-in [report](reports/report.md). The JSON records runtime metadata, so checksums can vary across platforms. The first experiment runs separately, with seed 20261203. To rebuild the browser inputs, run `python examples/export_summary.py` on the saved ledger and then `python bundle.py`.

## Research map

| Question | Method | Implementation |
|---|---|---|
| Does serial correlation affect annualisation? | [Lo, 2002](docs/papers/01-aggregation.md) | [Sharpe](src/fml_lab/sharpe.py) |
| How does testing more ideas affect the threshold? | [Bailey & López de Prado, 2014](docs/papers/02-deflation.md) | [Probabilistic and deflated Sharpe](src/fml_lab/sharpe.py) |
| How often does the winner fall below the median? | [Bailey et al., 2017](docs/papers/03-pbo.md) | [CSCV](src/fml_lab/overfitting.py) |
| When may a training label be used? | [Joubert, 2022](docs/papers/04-labels.md) | [Event labels](src/fml_lab/labeling.py) |
| Does the validation ranking survive a forward window? | [Arian et al., 2024](docs/papers/05-validation.md) | [Validation](src/fml_lab/validation.py) |

The repository reproduces selected numerical examples and tests mechanisms under controlled simulations. The study notes document differences from the papers. Training uses only labels resolved by the cutoff. Historical cross-validation can use later blocks, so an independent forward interval is scored separately. All returns are simulated. No market performance is claimed.

The research library and the earlier portfolio simulation have been combined here. The explorer, packaging and additional checks were developed with AI assistance.
