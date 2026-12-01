"""Compare input distributions in the Tennessee Eastman training and holdout runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.data.features import TE_CONSTRAINTS, TE_ENERGY_VARS
from src.data.simulate_te_setpoints import ROOT

if TYPE_CHECKING:
    from evidently.core.report import Snapshot

FEATURE_PATH = ROOT / "data" / "processed" / "te_features.parquet"
DRIFT_PATH = ROOT / "data" / "raw" / "te" / "drift_report.html"
DRIFT_COLUMNS = list(dict.fromkeys((*TE_ENERGY_VARS, *TE_CONSTRAINTS)))


def monitor_drift(path: Path = FEATURE_PATH) -> Snapshot:
    """Run an Evidently distribution comparison on the L1 feature inputs."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    data = pd.read_parquet(path, columns=["data_split", *DRIFT_COLUMNS])
    reference = data.loc[data["data_split"].eq("train"), DRIFT_COLUMNS]
    current = data.loc[data["data_split"].eq("test"), DRIFT_COLUMNS]
    if reference.empty or current.empty:
        raise ValueError("The feature file must contain training and holdout samples.")
    reference = reference.sample(n=min(len(reference), 3000), random_state=42)
    current = current.sample(n=min(len(current), 3000), random_state=42)
    return Report([DataDriftPreset(columns=DRIFT_COLUMNS)]).run(current, reference)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--output", type=Path, default=DRIFT_PATH)
    args = parser.parse_args()
    result = monitor_drift(args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(args.output))
    print(f"Saved Evidently report to {args.output}")


if __name__ == "__main__":
    main()
