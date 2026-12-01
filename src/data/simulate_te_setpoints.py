"""Generate paired setpoint experiments with the closed-loop Python TE simulator."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.data.features import TE_CONSTRAINTS, TE_ENERGY_VARS

if TYPE_CHECKING:
    from tep import TEPSimulator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data" / "raw" / "te" / "simulator-source"
EXPERIMENT_PATH = ROOT / "data" / "raw" / "te" / "setpoint_experiments.parquet"
STEADY_STATE_ARCHIVE = ROOT / "data" / "raw" / "te" / "ricker_steady_states.zip"
SAMPLE_SECONDS = 180
WARMUP_SAMPLES = 5
OUTCOME_SAMPLES = 10
CONTROL_COLUMNS = ("reactor_temperature_delta", "separator_level_delta")
CONTROL_LEVELS = ((-0.5, 0.0, 0.5), (-2.0, 0.0, 2.0))
ENERGY_COLUMNS = tuple(TE_ENERGY_VARS)
QUALITY_COLUMN = "product_g_share"
CONSTRAINT_COLUMNS = (*TE_CONSTRAINTS, QUALITY_COLUMN)
STATE_COLUMNS = (*ENERGY_COLUMNS, *CONSTRAINT_COLUMNS)


def read_state(simulator: TEPSimulator) -> dict[str, float]:
    """Read the energy inputs and constraint signals from a simulator sample."""
    measured = simulator.get_measurements()
    manipulated = simulator.get_manipulated_vars()
    product_g, product_h = measured[39:41]
    if product_g + product_h <= 0:
        raise ValueError("The simulator reported zero G and H product composition.")
    return {
        **{name: float(measured[int(name.split("_")[1]) - 1]) for name in TE_CONSTRAINTS},
        "XMEAS_20": float(measured[19]),
        "XMV_10": float(manipulated[9]),
        "XMV_11": float(manipulated[10]),
        "XMV_9": float(manipulated[8]),
        QUALITY_COLUMN: float(100 * product_g / (product_g + product_h)),
    }


def load_simulator(seed: int, source: Path) -> TEPSimulator:
    python_source = str(source / "src")
    if python_source not in sys.path:
        sys.path.insert(0, python_source)
    from tep import TEPSimulator

    simulator = TEPSimulator(random_seed=seed, backend="python")
    simulator.initialize()
    return simulator


def read_steady_state_tables(
    archive: Path = STEADY_STATE_ARCHIVE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read states, measurements and valve positions for the base case and six modes."""
    reader = shutil.which("7z")
    if reader is None:
        raise FileNotFoundError("7-Zip is required to read the original steady-state archive.")
    if not archive.is_file():
        raise FileNotFoundError(f"Steady-state archive is missing at {archive}.")

    tables = []
    for table_number, expected_rows in ((2, 38), (3, 41), (4, 12)):
        text = subprocess.run(
            [reader, "x", "-so", str(archive), f"tables/table{table_number}.txt"],
            check=True, capture_output=True, encoding="latin-1",
        ).stdout
        rows = [row.strip().split("\t")[-7:] for row in text.splitlines() if row.strip()]
        table = np.asarray(rows, dtype=float)
        if table.shape != (expected_rows, 7) or not np.isfinite(table).all():
            raise ValueError(f"Unexpected data in steady-state table {table_number}.")
        tables.append(table)

    states, measurements, valves = tables
    return states, measurements, valves


def compare_steady_states(
    archive: Path = STEADY_STATE_ARCHIVE, source: Path = DEFAULT_SOURCE,
) -> pd.DataFrame:
    """Reconstruct Ricker's six operating points in the Python simulator."""
    states, measurements, valves = read_steady_state_tables(archive)
    comparison_channels = [6, 8, 19, 39, 40]  # Pressure, temperature, compressor work, G, H
    records = []
    for mode in range(7):
        simulator = load_simulator(seed=42, source=source)
        positions = valves[:, mode]
        for index, position in enumerate(positions, start=1):
            simulator.process.set_xmv(index, position)
        simulator.process.evaluate(0.0, np.r_[states[:, mode], positions])
        observed = simulator.get_measurements()[comparison_channels]
        reference = measurements[comparison_channels, mode]
        if simulator.is_shutdown() or not np.allclose(observed, reference, rtol=0.002):
            raise ValueError(f"Simulator readings disagree with the published operating point {mode}.")
        records.append({"mode": mode, **read_state(simulator)})

    result = pd.DataFrame(records).set_index("mode")
    energy = result[list(ENERGY_COLUMNS)]
    result["energy_index"] = energy.div(energy.loc[0]).mul(pd.Series(TE_ENERGY_VARS)).sum(axis=1)
    return result


def run_experiments(seed: int, source: Path) -> list[dict[str, float]]:
    """Branch each intervention from the same controller and process state."""
    simulator = load_simulator(seed, source)
    if not simulator.step(SAMPLE_SECONDS * WARMUP_SAMPLES):
        raise RuntimeError(f"Baseline warm-up stopped for seed {seed}.")
    current = read_state(simulator)
    temperature = simulator.controller.ctrl18.setpoint
    separator_level = simulator.controller.ctrl7.setpoint
    records = []
    for temperature_delta, level_delta in product(*CONTROL_LEVELS):
        branch = deepcopy(simulator)
        branch.controller.ctrl18.setpoint = temperature + temperature_delta
        branch.controller.ctrl7.setpoint = separator_level + level_delta
        samples = []
        for _ in range(OUTCOME_SAMPLES):
            if not branch.step(SAMPLE_SECONDS):
                break
            samples.append(read_state(branch))
        outcome = pd.DataFrame(samples, columns=STATE_COLUMNS)
        records.append({
            "seed": seed,
            "initial_mode": 1,
            "target_mode": 1,
            "completed": len(outcome) == OUTCOME_SAMPLES,
            "sample_count": len(outcome),
            "reactor_temperature_setpoint": temperature,
            "separator_level_setpoint": separator_level,
            CONTROL_COLUMNS[0]: temperature_delta,
            CONTROL_COLUMNS[1]: level_delta,
            **{f"current_{name}": value for name, value in current.items()},
            **{f"future_{name}": outcome[name].mean() for name in ENERGY_COLUMNS},
            **{f"min_{name}": outcome[name].min() for name in CONSTRAINT_COLUMNS},
            **{f"max_{name}": outcome[name].max() for name in CONSTRAINT_COLUMNS},
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=EXPERIMENT_PATH)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    source = args.simulator_source.resolve()
    if not (source / "src" / "tep" / "simulator.py").is_file():
        parser.error("Simulator source is missing. See Tennessee Eastman Setpoint Experiments in the README.")
    if args.seeds < 10 or args.workers < 1:
        parser.error("Use at least 10 seeds and one worker.")

    rng = np.random.default_rng(42)
    seeds = rng.choice(2**31 - 2, size=args.seeds, replace=False) + 1
    def collect(results: Iterable[list[dict[str, float]]]) -> list[dict[str, float]]:
        records = []
        for i, rows in enumerate(results, start=1):
            records.extend(rows)
            print(f"Completed seed {i}/{args.seeds}", flush=True)
        return records

    if args.workers == 1:
        records = collect(run_experiments(int(seed), source) for seed in seeds)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.seeds)) as executor:
            records = collect(executor.map(run_experiments, map(int, seeds), [source] * args.seeds))
    result = pd.DataFrame.from_records(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        result.to_parquet(temporary_path, index=False)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {len(result)} runs ({result['completed'].sum()} completed) to {args.output}")


if __name__ == "__main__":
    main()
