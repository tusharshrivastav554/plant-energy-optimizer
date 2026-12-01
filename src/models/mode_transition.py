"""Evaluate the L2 energy forecast during commanded simulator mode transitions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from src.data.simulate_te_setpoints import ENERGY_COLUMNS
from src.data.features import TE_ENERGY_VARS
from src.data.simulate_te_transitions import (
    SAMPLE_SECONDS,
    SENSOR_COLUMNS,
    SOURCE_MODE,
    TARGET_MODES,
    TRANSITION_PATH,
    VALVE_COLUMNS,
)

GROUP_COLUMNS = ["seed", "target_mode"]
HORIZON = 10  # Three-minute samples.
FEATURE_COLUMNS = [
    "target_mode", "ramp_hours", "hours", "ramp_fraction", *SENSOR_COLUMNS, *VALVE_COLUMNS,
]


@dataclass(frozen=True)
class TransitionEvaluation:
    comparison: pd.DataFrame
    by_mode: pd.DataFrame
    train_seeds: int
    test_seeds: int


def evaluate_transitions(path: Path = TRANSITION_PATH) -> TransitionEvaluation:
    data = pd.read_parquet(path).sort_values([*GROUP_COLUMNS, "hours"], ignore_index=True)
    if not data["initial_mode"].eq(SOURCE_MODE).all() or set(data["target_mode"]) != set(TARGET_MODES):
        raise ValueError("The benchmark expects Mode 1 starts and all five destination modes.")
    if not np.isfinite(data[["hours", "ramp_hours", *SENSOR_COLUMNS, *VALVE_COLUMNS]]).all().all():
        raise ValueError("Transition readings and times must be finite.")
    grouped = data.groupby(GROUP_COLUMNS)
    spacing = grouped["hours"].diff().dropna()
    if not np.isclose(spacing, SAMPLE_SECONDS / 3600).all():
        raise ValueError("Transition trajectories have missing or duplicate samples.")
    if not grouped["ramp_hours"].nunique().eq(1).all() or not data["ramp_hours"].gt(0).all():
        raise ValueError("Each trajectory must have a single positive commanded ramp duration.")
    if not data.groupby("seed")["target_mode"].nunique().eq(len(TARGET_MODES)).all():
        raise ValueError("Each simulation seed must include all five destination modes.")
    data["ramp_fraction"] = data["hours"].div(data["ramp_hours"]).clip(upper=1)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_indices, test_indices = next(splitter.split(data, groups=data["seed"]))
    train, test = data.iloc[train_indices].copy(), data.iloc[test_indices].copy()
    energy_columns = list(ENERGY_COLUMNS)
    reference = train[energy_columns].mean()
    if not reference.gt(0).all():
        raise ValueError("The training energy reference must be positive.")
    for frame in (train, test):
        frame["energy_index"] = frame[energy_columns].div(reference).mul(pd.Series(TE_ENERGY_VARS)).sum(axis=1)
        frame["future_energy_index"] = frame.groupby(GROUP_COLUMNS)["energy_index"].transform(
            lambda values: values.rolling(HORIZON).mean().shift(-HORIZON)
        )
        frame.dropna(subset=["future_energy_index"], inplace=True)

    model = XGBRegressor(
        n_estimators=180, max_depth=4, learning_rate=0.06, tree_method="hist",
        n_jobs=2, random_state=42,
    )
    model.fit(train[FEATURE_COLUMNS], train["future_energy_index"])
    test["forecast_energy_index"] = model.predict(test[FEATURE_COLUMNS])
    observed = test["future_energy_index"]
    test["forecast_absolute_error"] = (test["forecast_energy_index"] - observed).abs()
    test["persistence_absolute_error"] = (test["energy_index"] - observed).abs()
    test["within_15_percent"] = test["forecast_absolute_error"].le(0.15 * observed)
    during_ramp = test.loc[test["hours"].lt(test["ramp_hours"])]
    scores = during_ramp.groupby("target_mode").agg(
        samples=("within_15_percent", "size"),
        forecast_mae=("forecast_absolute_error", "mean"),
        persistence_mae=("persistence_absolute_error", "mean"),
        within_15_percent=("within_15_percent", "mean"),
    )
    return TransitionEvaluation(test, scores, train["seed"].nunique(), test["seed"].nunique())
