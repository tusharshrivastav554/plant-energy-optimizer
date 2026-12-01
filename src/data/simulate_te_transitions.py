"""Generate closed-loop mode-transition trajectories in the revised TE simulator."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.linalg import solve_continuous_are

from src.data.simulate_te_setpoints import ROOT, SAMPLE_SECONDS, STEADY_STATE_ARCHIVE, read_steady_state_tables

if TYPE_CHECKING:
    from tep_studio.simulation.native import NativeTEPKernel

TRANSITION_PATH = ROOT / "data" / "raw" / "te" / "mode_transitions.parquet"
SOURCE_MODE = 1
TARGET_MODES = tuple(range(2, 7))
RAMP_HOURS = (16, 24, 32)
SETTLING_HOURS = 30
SENSOR_COLUMNS = tuple(f"XMEAS_{i}" for i in (7, 8, 9, 12, 15, 17, 19, 20, 40, 41))
VALVE_COLUMNS = tuple(f"XMV_{i}" for i in (9, 10, 11))
ENDPOINT_COLUMNS = ("XMEAS_7", "XMEAS_17", "XMEAS_40")
ENDPOINT_TOLERANCE = (30.0, 0.8, 1.5)


@dataclass(frozen=True)
class Transition:
    seed: int
    mode: int
    ramp_hours: int


def feedback_gain(kernel: NativeTEPKernel, point: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Linearize the simulator near a reference point and fit a stabilizing gain."""
    kernel.reset(initial_state=point, seed=42)
    valves = point[-12:]

    def derivative(state: np.ndarray) -> np.ndarray:
        # tefunc caches intermediate calculations at the same timestamp.
        kernel.outputs(0.0, state)
        return kernel.derivatives(0.0, state)

    step = 2e-5 * scale
    state_matrix = np.column_stack([
        (derivative(point + delta) - derivative(point - delta)) / (2 * step[i])
        for i, delta in enumerate(np.diag(step))
    ])
    input_columns = []
    for i, delta in enumerate(np.eye(12) * 0.001):
        high = np.clip(valves + delta, 0, 100)
        low = np.clip(valves - delta, 0, 100)
        kernel.set_inputs(high)
        upper = derivative(point)
        kernel.set_inputs(low)
        input_columns.append((upper - derivative(point)) / (high[i] - low[i]))

    state_matrix *= scale[None, :] / scale[:, None]
    input_matrix = np.column_stack(input_columns) * 100 / scale[:, None]
    cost = np.eye(12) * 0.15
    solution = solve_continuous_are(state_matrix, input_matrix, np.eye(50), cost)
    return np.linalg.solve(cost, input_matrix.T @ solution) * 100 / scale


def run_transition(
    scenario: Transition,
    points: np.ndarray,
    gains: dict[int, np.ndarray],
    published: np.ndarray,
) -> pd.DataFrame:
    from tep_studio.simulation.native import NativeTEPKernel

    start, target = points[[SOURCE_MODE, scenario.mode]]
    start_gain, target_gain = gains[SOURCE_MODE], gains[scenario.mode]
    kernel = NativeTEPKernel()
    state = kernel.reset(initial_state=start, seed=scenario.seed)
    columns = (*SENSOR_COLUMNS, *VALVE_COLUMNS)
    measurement_indices = [int(column.split("_")[1]) - 1 for column in SENSOR_COLUMNS]
    records = []
    try:
        for elapsed in range((scenario.ramp_hours + SETTLING_HOURS) * 3600 + 1):
            hours = elapsed / 3600
            if elapsed % 3 == 0:
                fraction = min(hours / scenario.ramp_hours, 1.0)
                blend = fraction * fraction * (3 - 2 * fraction)
                reference = start + blend * (target - start)
                gain = start_gain + blend * (target_gain - start_gain)
                commands = np.clip(reference[-12:] - gain @ (state - reference), 0, 100)
                kernel.set_inputs(commands)
            if elapsed % SAMPLE_SECONDS == 0:
                measured = kernel.outputs(hours, state)["measurements"]
                records.append((hours, *measured[measurement_indices], *commands[8:11]))
            derivative = kernel.derivatives(hours, state)
            state += derivative / 3600
            if not np.isfinite(state).all() or kernel.shutdown_status()[0]:
                raise RuntimeError(f"{scenario} stopped at {hours:.2f} h: {kernel.shutdown_status()[1]}")
    finally:
        kernel.close()

    result = pd.DataFrame(records, columns=("hours", *columns))
    expected = published[[6, 16, 39], scenario.mode]
    endpoint = result.loc[result["hours"] > result["hours"].max() - 2, list(ENDPOINT_COLUMNS)].mean()
    if (np.abs(endpoint.to_numpy() - expected) > ENDPOINT_TOLERANCE).any():
        raise RuntimeError(f"{scenario} missed its terminal operating point: {endpoint.to_dict()}")
    return result.assign(seed=scenario.seed, initial_mode=SOURCE_MODE, target_mode=scenario.mode,
                         ramp_hours=scenario.ramp_hours)


def generate(path: Path, archive: Path, seeds: int, workers: int) -> pd.DataFrame:
    from tep_studio.simulation.native import NativeTEPKernel

    states, published, valves = read_steady_state_tables(archive)
    points = np.column_stack((states.T, valves.T))
    scale = np.maximum(np.abs(points).max(axis=0), 0.05)
    kernel = NativeTEPKernel()
    try:
        gains = {mode: feedback_gain(kernel, points[mode], scale) for mode in (SOURCE_MODE, *TARGET_MODES)}
    finally:
        kernel.close()
    cases = [
        Transition(seed, mode, RAMP_HOURS[(seed + mode) % len(RAMP_HOURS)])
        for seed, mode in product(range(12001, 12001 + seeds), TARGET_MODES)
    ]

    if workers == 1:
        frames = [run_transition(case, points, gains, published) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            frames = []
            arguments = ([value] * len(cases) for value in (points, gains, published))
            for i, frame in enumerate(executor.map(run_transition, cases, *arguments), start=1):
                frames.append(frame)
                print(f"Validated transition {i}/{len(cases)}", flush=True)
    result = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        result.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=STEADY_STATE_ARCHIVE)
    parser.add_argument("--output", type=Path, default=TRANSITION_PATH)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1:
        parser.error("Use a positive number of seeds and workers.")
    table = generate(args.output, args.archive, args.seeds, args.workers)
    print(f"Saved {len(table):,} samples to {args.output}")


if __name__ == "__main__":
    main()
