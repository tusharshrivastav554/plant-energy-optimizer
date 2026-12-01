"""Recommend studied setpoint changes and verify candidate limits in simulation."""

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from src.data.features import TE_CONSTRAINTS
from src.data.simulate_te_setpoints import CONTROL_COLUMNS, CONTROL_LEVELS, QUALITY_COLUMN
from src.models.what_if import CURRENT_COLUMNS, QUALITY_TOLERANCE, Evaluation

METHODS = ("Grid", "Bayesian", "SLSQP")
GRID = tuple(product(*CONTROL_LEVELS))
UNCHANGED = (0.0, 0.0)
ACTION_SCALE = np.array([max(values) for values in CONTROL_LEVELS])


@dataclass(frozen=True)
class Recommendation:
    changes: tuple[float, float]
    forecast_savings_percent: float
    simulator_savings_percent: float


def _limits(start: pd.Series) -> dict[str, tuple[float, float]]:
    quality = start[f"current_{QUALITY_COLUMN}"]
    return {**TE_CONSTRAINTS, QUALITY_COLUMN: (quality - QUALITY_TOLERANCE, quality + QUALITY_TOLERANCE)}


def _margins(outcome: pd.Series, limits: dict[str, tuple[float, float]]) -> np.ndarray:
    margins = []
    for name, (low, high) in limits.items():
        observed_low, observed_high = sorted(outcome[[f"min_{name}", f"max_{name}"]])
        margins.extend(((observed_low - low) / (high - low), (high - observed_high) / (high - low)))
    return np.asarray(margins)


def optimize_setpoints(evaluation: Evaluation, seed: int, method: str = "Grid") -> Recommendation | None:
    """Optimize energy under demo limits and verify the action against a paired simulator run."""
    cases = evaluation.holdout.loc[evaluation.holdout["seed"].eq(seed)].set_index(list(CONTROL_COLUMNS))
    if cases.empty:
        raise ValueError("Choose a seed from the held-out simulator runs.")
    start = cases.loc[UNCHANGED]
    current = start[list(CURRENT_COLUMNS)].to_dict()
    limits = _limits(start)

    @cache
    def forecast(action: tuple[float, float]) -> tuple[float, np.ndarray]:
        values = pd.DataFrame([{**current, **dict(zip(CONTROL_COLUMNS, action))}])
        result = evaluation.model.predict(values).iloc[0]
        return float(result["energy_index"]), _margins(result, limits)

    baseline, _ = forecast(UNCHANGED)
    if method == "Grid":
        candidates = GRID
    elif method == "Bayesian":
        tried = [UNCHANGED, GRID[0], GRID[-1]]
        while len(tried) < 6:
            remaining = [action for action in GRID if action not in tried]
            losses = []
            for action in tried:
                energy, margins = forecast(action)
                losses.append(energy + np.maximum(-margins, 0).sum())
            model = GaussianProcessRegressor(kernel=RBF(0.8), optimizer=None, alpha=1e-8, normalize_y=True)
            model.fit(np.asarray(tried) / ACTION_SCALE, losses)
            mean, std = model.predict(np.asarray(remaining) / ACTION_SCALE, return_std=True)
            gain = np.min(losses) - mean
            score = gain * norm.cdf(gain / std) + std * norm.pdf(gain / std)
            tried.append(remaining[int(score.argmax())])
        candidates = tuple(tried)
    elif method == "SLSQP":
        def objective(values: np.ndarray) -> float:
            return forecast(tuple(values * ACTION_SCALE))[0]

        def bounds(values: np.ndarray) -> np.ndarray:
            return forecast(tuple(values * ACTION_SCALE))[1]

        result = minimize(objective, np.zeros(2), method="SLSQP", bounds=[(-1, 1)] * 2,
                          constraints=[{"type": "ineq", "fun": bounds}])
        nearest = sorted(GRID, key=lambda action: np.linalg.norm(np.asarray(action) / ACTION_SCALE - result.x))
        candidates = tuple(nearest[:4]) if result.success else ()
    else:
        raise ValueError(f"Unknown optimization method {method!r}.")

    # Release a suggestion only if both the surrogate and the recorded simulator run support it.
    for action in sorted(candidates, key=lambda candidate: forecast(candidate)[0]):
        energy, margins = forecast(action)
        observed = cases.loc[action]
        if energy < baseline and margins.min() >= 0 and _margins(observed, limits).min() >= 0:
            simulator_savings = 100 * (start["energy_index"] - observed["energy_index"]) / start["energy_index"]
            if simulator_savings > 0:
                return Recommendation(action, 100 * (baseline - energy) / baseline, simulator_savings)
    return None


def compare_optimizers(evaluation: Evaluation) -> pd.DataFrame:
    records = []
    for seed, method in product(evaluation.holdout["seed"].unique(), METHODS):
        recommendation = optimize_setpoints(evaluation, int(seed), method)
        records.append({
            "seed": seed,
            "method": method,
            "recommendation": recommendation is not None,
            "simulator_savings_percent": (
                recommendation.simulator_savings_percent if recommendation else np.nan
            ),
        })
    return pd.DataFrame.from_records(records)
