"""Reproducible simulation ledger. No network access or external dataset is used."""

import platform

import numpy as np
import scipy

from .._checks import integer
from .events import (
    ARCHIVE,
    COST,
    FAMILIES,
    FORWARD,
    HORIZON,
    LOOKBACK,
    POLICIES,
    STRIDE,
    TRAIN,
    market_study,
)
from .numerics import benchmarks
from .statistics import aggregation_study, selection_study

SCENARIOS = ("no_edge", "planted", "heston_merton")


def run(seed=1729, replications=128):
    seed = integer(seed, "seed", 0)
    replications = integer(replications, "replications", 2)
    runs = []
    for replicate in range(replications):
        # Stable stream IDs let contributors add a study without renumbering existing draws.
        streams = [np.random.SeedSequence([seed, replicate, key]) for key in range(4)]
        markets = [
            market_study(
                streams[3 if name == "heston_merton" else 2],
                name,
                include_ledger=(replicate == 0 and name == "planted"),
            )
            for name in SCENARIOS
        ]
        runs.append(
            dict(
                id=replicate,
                lo=aggregation_study(streams[0]),
                selection=selection_study(streams[1]),
                markets=markets,
            )
        )
    return dict(
        schema_version=1,
        data_origin="synthetic",
        seed=seed,
        replications=replications,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            machine=platform.machine(),
            rng="PCG64",
        ),
        protocol=dict(
            lookback=LOOKBACK,
            holding_bars=HORIZON,
            stride=STRIDE,
            round_trip_cost=COST,
            fit_slots=TRAIN,
            archive_slots=ARCHIVE,
            bridge_slots=1,
            forward_slots=FORWARD,
            validation_groups=6,
            cpcv_test_groups=2,
            embargo_bars=3,
            policies=list(POLICIES),
            policy_families=[[POLICIES[i] for i in group] for group in FAMILIES],
            selection_archive=192,
            selection_forward=192,
            selection_trials=16,
            cscv_blocks=8,
            psr_dsr_cutoff=0.95,
            meta_threshold=0.5,
            aggregation_periods=12,
            aggregation_history=1440,
        ),
        benchmarks=benchmarks(),
        runs=runs,
    )
