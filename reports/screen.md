# When a good strategy raises its own hurdle

[Explore all 96 settings](https://albert7519.github.io/projects/financial-ml/) · [Numbers](screen.json) · [Simulation](../src/fml_lab/experiments/screen.py) · [Scalar cross-check](../tests/test_screen.py)

In the [original experiments](report.md), the deflated Sharpe ratio (DSR) cleared 0.95 in 59 of 128 runs with one advantageous strategy. That number folds together two decisions. Did the search pick the right candidate? If it did, did the selected candidate clear the screen?

The generator identifies the first column as the only one with a positive mean. A recount of the archived [paths](results.json) gives three selection errors, 66 correct selections below the threshold, and 59 correct selections above it. The striking number is 66. The search found the signal on 125 occasions, yet the screen retained fewer than half of those wins.

## Change the length of the record

The follow-up uses a new seed and 2,048 independent simulated worlds per setting. Every return has unit population standard deviation. The signal column has a **per-period** population Sharpe of 0.30 in this slice. That deliberately large shift makes a missed selection easy to distinguish from a failed screen. The remaining 15 columns are independent standard normal noise.

| Periods | Signal wins | Wins clearing DSR | Lost at screening | Retained out of all 2,048 (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 1,742 | 233 | 1,509 | 11.4% (10.1–12.8) |
| 192 | 2,012 | 994 | 1,018 | 48.5% (46.4–50.7) |
| 384 | 2,048 | 1,918 | 130 | 93.7% (92.5–94.6) |
| 768 | 2,048 | 2,048 | 0 | 100% (99.8–100) |

At 192 periods, the selection rate is 98.2%. Screening keeps 49.4% **of correct selections**. The last column uses the larger denominator because it measures the whole pipeline. Each interval is a pointwise Wilson interval over worlds. All cells use nested samples and common innovations, so pooling the rows as independent observations would give spurious precision.

## Hold the winner fixed and move only the benchmark

Under the usual plug-in calculation, the hurdle is the product of an expected-maximum multiplier and the sample standard deviation of the candidate Sharpe ratios. The signal itself widens this spread. To isolate the effect, take the very same panel, subtract the known population shift from column zero, and recompute just the spread. Keep the original winner, its sample moments and the number of trials fixed.

| 192 periods, 16 trials | Observed spread | Spread after undoing the shift |
| --- | ---: | ---: |
| Mean benchmark in per-period Sharpe units | 0.1865 | 0.1279 |
| Correct winners above threshold | 994 | 1,569 |

575 selected signals move from below to above the threshold and zero move in the reverse direction. This is a paired diagnostic. Undoing the true shift requires knowledge of both the winning mechanism and its magnitude, information we do not have when screening real strategies. It also changes the benchmark being tested. A rejection under the original hurdle need not indicate a miscalibrated statistic.

## A negative control and a dependence check

With the shift set to zero in that same cell, 1,150 selected winners clear the unadjusted probabilistic Sharpe ratio (PSR) threshold, and none clear DSR. The upper endpoint for the latter proportion is about 0.19%. A run with zero passes leaves room for a nonzero probability.

For candidate count m and correlation ρ, the simulated return in each period is

`rⱼ = √ρ · common + √(1 − ρ) · noiseⱼ + δ · 1{j = 0}`.

Innovations are independent across periods. The design crosses 4, 16 and 64 columns with 96, 192, 384 and 768 periods, ρ in {0, 0.6}, and δ in {0, 0.1, 0.2, 0.3}. The DSR multiplier always uses m independent trials. With ρ = 0.6 this is a deliberate misspecification. The experiment measures that rule's behaviour. It does not estimate the effective number of independent strategies. See [the derivation](../docs/papers/02-deflation.md) and [Bailey and López de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

A 0.95 threshold refers to the estimated probability statistic. The frequency with which selected strategies pass it is a different quantity. Average returns from trading these selections are outside the experiment.

## A separate audit of the validation choice

The original fifth study locks one candidate by votes on archive folds and evaluates it in a common future window. The table pairs decisions on each of the original 128 paths per market. “Ahead” means strictly higher Sharpe in that window. The final column is mean paired difference ± one Monte Carlo standard error.

| Generator | Same strategy | CPCV ahead | CPCV behind | CPCV minus forward |
| --- | ---: | ---: | ---: | ---: |
| No signal | 79 | 31 | 18 | +0.00189 ± 0.00199 |
| Planted signal | 106 | 9 | 13 | +0.00126 ± 0.00186 |
| Jump diffusion | 73 | 23 | 32 | −0.00319 ± 0.00254 |

With a planted signal, CPCV wins fewer comparisons yet has a positive mean difference. The 106 identical selections contribute exactly zero. On the other 22 paths, the size of each difference matters. The sign changes across generators and the differences are small relative to their sampling uncertainty. Neither fold count nor overlap removal alone establishes a gain in future performance. [How the candidates were frozen](../docs/papers/05-validation.md)

## Recompute

Run `python -m fml_lab.experiments.screen` from the repository root with the [pinned packages](../requirements-reproduction.txt) and library installed. The command reads the archived ledger and writes `reports/screen.json`. The sweep is exploratory and was designed after inspecting the 128-path pilot. Seed 731409 drives batches of 32. The unit tests compare the vectorized probabilities against scalar calculations, including the shifted-spread diagnostic.
