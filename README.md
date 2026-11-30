# Plant Energy Optimizer

End-to-end ML pipeline to model, explain, and minimize energy usage in an industrial plant.

## Project Structure

```text
plant-energy-optimizer/
├── data/
│   ├── raw/                  # Untouched downloads (steel CSV tracked; te/ gitignored)
│   └── processed/            # Feature-engineered parquet files
├── docs/                     # Design docs and references
├── notebooks/
│   ├── 01_steel_eda_and_l1.ipynb      # Phase 1: Steel EDA + L1 predictor
│   └── 02_te_eda_energy_proxy.ipynb   # Phase 2: Tennessee Eastman EDA + energy proxy
├── src/
│   ├── data/
│   │   ├── download.py                # Dataset download helpers
│   │   ├── convert_te_rdata.py        # Convert TE .RData files to CSV
│   │   └── features.py                # TE variable catalogue & feature helpers
│   ├── models/               # L1 / L2 modeling modules (upcoming)
│   └── optimization/         # L3 setpoint optimization modules (upcoming)
├── tests/                    # Unit tests
├── .gitignore
├── .gitattributes
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Datasets

- **Steel Industry Energy Consumption (UCI #851)** — real plant data with direct `Usage_kWh` target for the L1 predictor.
  - Included directly at `data/raw/steel_energy_raw.csv` (and processed `data/processed/steel_features.parquet`).
  - Can also be re-fetched via `python src/data/download.py --dataset steel`.
- **Tennessee Eastman Process (TEP)** — multi-variable chemical process simulation used for the composite energy proxy and L2/L3 modeling.
  - Raw TE files (`data/raw/te/`) and `data/processed/te_features.parquet` are excluded from Git because individual CSVs exceed GitHub's 100 MB limit (`fault_free_testing.csv` is ~173 MB).
  - See [Dataset Setup](#tennessee-eastman-dataset-setup) below to download and convert them locally.

## Phases

| Phase | Goal | Notebook | Status |
|---|---|---|---|
| 1 | EDA + L1 Energy Predictor (Steel) | `notebooks/01_steel_eda_and_l1.ipynb` | Done |
| 2 | Tennessee Eastman EDA & Energy Proxy | `notebooks/02_te_eda_energy_proxy.ipynb` | Done |
| 3 | L2 What-If Advisor | `notebooks/03_whats_if_advisor.ipynb` | Planned |
| 4 | L3 Setpoint Optimizer | `notebooks/04_setpoint_optimizer.ipynb` | Planned |

## Setup

**Prerequisites:** Python `>=3.10`

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/tusharshrivastav554/plant-energy-optimizer.git
cd plant-energy-optimizer

python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Windows (CMD):** `.venv\Scripts\activate.bat`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install dependencies

Using `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Or install as an editable package with dev tools (`pytest`, `black`, `ruff`):

```bash
pip install -e ".[dev]"
```

### 3. Register Jupyter kernel (optional)

```bash
python -m ipykernel install --user --name intern-env --display-name "Python (intern-env)"
```

## Tennessee Eastman Dataset Setup

To run `notebooks/02_te_eda_energy_proxy.ipynb` on real TE data instead of the synthetic fallback:

1. View download instructions:
   ```bash
   python src/data/download.py --dataset te
   ```
2. Download `TEP_FaultFree_Training.RData` and `TEP_FaultFree_Testing.RData` from Harvard Dataverse (`doi:10.7910/DVN/6C3JR1`) — or Reinartz Extended TE (`doi:10.1016/j.compchemeng.2021.107441`) — and place them in `data/raw/te/`.
3. Convert `.RData` files to CSV:
   ```bash
   python src/data/convert_te_rdata.py
   ```
   This creates `data/raw/te/fault_free_training.csv` and `data/raw/te/fault_free_testing.csv`.

## Run Experiments (MLflow UI)

Notebook 02 logs runs to a local SQLite tracking database (`mlflow.db`):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://localhost:5000 in your browser. (For legacy file-store runs under `mlruns/`, run `mlflow ui`.)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
