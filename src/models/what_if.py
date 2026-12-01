"""Train and evaluate a surrogate on paired Tennessee Eastman interventions."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.features import TE_CONSTRAINTS, TE_ENERGY_VARS
from src.data.simulate_te_setpoints import (
    CONSTRAINT_COLUMNS,
    CONTROL_COLUMNS,
    CONTROL_LEVELS,
    ENERGY_COLUMNS,
    EXPERIMENT_PATH,
    QUALITY_COLUMN,
    STATE_COLUMNS,
)

CURRENT_COLUMNS = tuple(f"current_{name}" for name in STATE_COLUMNS)
FUTURE_ENERGY_COLUMNS = tuple(f"future_{name}" for name in ENERGY_COLUMNS)
OUTCOME_COLUMNS = (
    "energy_index",
    *(f"{bound}_{name}" for name in CONSTRAINT_COLUMNS for bound in ("min", "max")),
)
FEATURE_COLUMNS = (*CURRENT_COLUMNS, *CONTROL_COLUMNS)
PAIR_COLUMNS = ("seed", *CONTROL_COLUMNS)
QUALITY_TOLERANCE = 1.0


@dataclass(frozen=True)
class WhatIfModel:
    estimator: Pipeline
    energy_reference: pd.Series

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        values = self.estimator.predict(rows.loc[:, list(FEATURE_COLUMNS)])
        return pd.DataFrame(values, columns=OUTCOME_COLUMNS, index=rows.index)

    def scenario(self, state: pd.Series, temperature_delta: float, level_delta: float) -> pd.DataFrame:
        if (temperature_delta, level_delta) not in product(*CONTROL_LEVELS):
            raise ValueError("Choose setpoint changes from the simulator experiment grid.")
        current = state.loc[list(CURRENT_COLUMNS)].to_dict()
        features = pd.DataFrame([
            {**current, **dict(zip(CONTROL_COLUMNS, (0.0, 0.0)))},
            {**current, **dict(zip(CONTROL_COLUMNS, (temperature_delta, level_delta)))},
        ], index=["Baseline", "Proposed"])
        return self.predict(features)


@dataclass(frozen=True)
class Evaluation:
    model: WhatIfModel
    holdout: pd.DataFrame
    comparisons: pd.DataFrame
    limit_checks: pd.DataFrame
    metrics: dict[str, float]
    train_seeds: int
    test_seeds: int


def train_advisor(path: Path = EXPERIMENT_PATH) -> Evaluation:
    runs = pd.read_parquet(path)
    if not runs["completed"].eq(True).all():
        raise ValueError("The setpoint grid contains an incomplete simulation. Review the experimental runs.")
    if not runs[["initial_mode", "target_mode"]].eq(1).all().all():
        raise ValueError("This surrogate expects Mode 1 setpoint experiments.")
    bounds = list(OUTCOME_COLUMNS[1:])
    numeric_columns = ["seed", *FEATURE_COLUMNS, *FUTURE_ENERGY_COLUMNS, *bounds]
    if not np.isfinite(runs[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Setpoint experiments contain missing or non-finite values.")
    groups = runs.groupby("seed", sort=False)
    grid = set(product(*CONTROL_LEVELS))
    if groups.ngroups < 10 or not groups[list(CONTROL_COLUMNS)].apply(
        lambda values: len(values) == len(grid) and set(values.itertuples(index=False, name=None)) == grid
    ).all():
        raise ValueError("Each of at least 10 seeds must have one run for every setpoint combination.")
    if not groups[list(CURRENT_COLUMNS)].nunique().eq(1).all().all():
        raise ValueError("Interventions for a seed must start from the same observed state.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_index, test_index = next(splitter.split(runs, groups=runs["seed"]))
    train, holdout = runs.iloc[train_index].copy(), runs.iloc[test_index].copy()
    weights = pd.Series(TE_ENERGY_VARS)
    reference = train[list(FUTURE_ENERGY_COLUMNS)].set_axis(ENERGY_COLUMNS, axis=1).mean()
    if not reference.gt(0).all():
        raise ValueError("The energy index requires strictly positive training reference means.")
    for frame in (train, holdout):
        components = frame[list(FUTURE_ENERGY_COLUMNS)].set_axis(ENERGY_COLUMNS, axis=1)
        frame["energy_index"] = components.div(reference).mul(weights).sum(axis=1)

    estimator = make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=10.0)
    )
    estimator.fit(train[list(FEATURE_COLUMNS)], train[list(OUTCOME_COLUMNS)])
    model = WhatIfModel(estimator, reference)
    actual = holdout["energy_index"]
    forecasts = model.predict(holdout)
    predicted = forecasts["energy_index"]
    comparisons = holdout[list(PAIR_COLUMNS)].assign(observed=actual, predicted=predicted)
    unchanged = comparisons[list(CONTROL_COLUMNS)].eq(0).all(axis=1)
    baseline = comparisons.loc[unchanged].set_index("seed")
    for value_column in ("observed", "predicted"):
        comparisons[f"{value_column}_delta"] = (
            comparisons[value_column] - comparisons["seed"].map(baseline[value_column])
        )
    interventions = comparisons.loc[~unchanged]
    metrics = {
        "energy_index_mae": float(mean_absolute_error(actual, predicted)),
        "paired_delta_mae": float(mean_absolute_error(
            interventions["observed_delta"], interventions["predicted_delta"]
        )),
        "no_change_delta_mae": float(interventions["observed_delta"].abs().mean()),
    }
    quality = holdout[f"current_{QUALITY_COLUMN}"]
    limits = {
        **TE_CONSTRAINTS,
        QUALITY_COLUMN: (quality - QUALITY_TOLERANCE, quality + QUALITY_TOLERANCE),
    }
    checks = []
    for name, (lower, upper) in limits.items():
        columns = [f"min_{name}", f"max_{name}"]
        observed = holdout[columns].min(axis=1).lt(lower) | holdout[columns].max(axis=1).gt(upper)
        predicted = forecasts[columns].min(axis=1).lt(lower) | forecasts[columns].max(axis=1).gt(upper)
        checks.append({
            "signal": name,
            "observed_violations": int(observed.sum()),
            "predicted_violations": int(predicted.sum()),
            "missed_violations": int((observed & ~predicted).sum()),
        })
    return Evaluation(
        model, holdout, comparisons, pd.DataFrame(checks), metrics,
        train["seed"].nunique(), holdout["seed"].nunique(),
    )
