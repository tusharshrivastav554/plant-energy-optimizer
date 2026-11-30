# Plant Energy Optimizer

End-to-end ML pipeline to minimize energy usage in an industrial plant.

## Project Structure

```
data/raw/          # Untouched dataset downloads
data/processed/    # Cleaned & feature-engineered data
notebooks/         # Jupyter notebooks (EDA, modeling, optimization)
src/               # Reusable Python modules
mlruns/            # MLflow experiment tracking (local)
docs/              # Design docs and references
```

## Datasets
- **Steel Industry Energy (UCI #851)** — real plant, direct kWh target → L1 predictor
- **Reinartz Extended Tennessee Eastman** — simulated, multi-mode, setpoint transitions → L2/L3

## Phases
| Phase | Goal | Notebook |
|---|---|---|
| 1 | EDA + L1 Energy Predictor | `01_steel_eda_and_l1.ipynb` |
| 2 | Tennessee Eastman Deep Dive | `02_te_eda_energy_proxy.ipynb` |
| 3 | L2 What-If Advisor | `03_whats_if_advisor.ipynb` |
| 4 | L3 Setpoint Optimizer | `04_setpoint_optimizer.ipynb` |

## Setup

```bash
pip install -e ".[dev]"
```

## Run experiments
```bash
mlflow ui   # View tracked experiments at http://localhost:5000
```
