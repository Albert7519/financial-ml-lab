# Financial ML Lab

[Interactive study](https://albert7519.github.io/projects/financial-ml/) · [中文说明](README.zh-CN.md) · [Full analysis](reports/screen.md) · [Code](src/fml_lab/experiments/screen.py) · [96 settings](reports/screen.json)

## The search found the signal. The screen discarded it.

Only one of 16 simulated strategies has positive expected returns. At 192 observations the right candidate wins **2,012 of 2,048** searches. Just **994** of those wins clear the deflated Sharpe ratio threshold.

The winner helps set its own hurdle. The implementation estimates dispersion from all 16 candidate Sharpe ratios, including the unusually strong one. In a paired diagnostic, removing the known shift only for that dispersion calculation lets another 575 correct selections through. The winner and its returns never change.

[Read how the hurdle moves](reports/screen.md) or [change the sample size](https://albert7519.github.io/projects/financial-ml/). The diagnostic relies on a known synthetic signal. The sensitivity grid was designed after looking at the pilot.

![Selection and screening counts across the four sample lengths](reports/screen.svg)

## Where this started

The [first simulation](examples/selection_experiment.py) gives 64 candidates independent noise. Selecting the maximum across them produces a mean annualised training Sharpe of 2.36, followed by −0.03 on a fresh sample. A second pilot, using 16 noise streams and 128 paths, finds that a conventional probabilistic Sharpe screen passes 76 winners and DSR passes zero. Introducing a real shift exposed the cost of that stricter rule.

The [original report in Chinese](reports/report.md) follows the investigation through event labels, costs and validation. In the planted-signal market, combinatorial purged cross-validation and expanding forward validation chose the same policy in 106 of 128 runs. [Recount the pairs](reports/screen.md#a-separate-audit-of-the-validation-choice) before interpreting fold rankings.

[Offline pilot](index.html) · [Pilot paths](reports/results.json) · [Experimental protocol](docs/protocol.md)

## Reproduce

From a fresh Python 3.12 environment, run the following from this directory. No market data feeds, accounts or downloads are needed after installation.

```sh
python -m pip install -c requirements-reproduction.txt -e '.[test,figures]'
python -m pytest -q
python examples/selection_experiment.py
python -m fml_lab.experiments.screen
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
