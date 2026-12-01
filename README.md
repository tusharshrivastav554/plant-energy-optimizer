# Plant Energy Optimizer

This project uses machine learning to estimate industrial energy use and compare small changes to process settings. Start with the [seven-slide PowerPoint guide](docs/plant-energy-optimizer-guide.pptx), then try the dashboard.

## What the project does

| Stage | Question it answers |
|---|---|
| **Predict** | How much electricity does a steel plant use in this interval? How might the simulated Tennessee Eastman process's energy index change over the next 30 minutes? |
| **Compare** | If I change the reactor temperature target or the separator level target, what does the model expect to happen to the energy index and operating limits? |
| **Optimize** | Which tested changes are predicted to save energy and also pass the simulated operating and product-quality checks? |
| **Monitor** | Do the model inputs look different from the inputs used in training? |

A **setpoint** is the target value a controller tries to maintain, such as a reactor temperature. The What-If Advisor compares a proposed change with a **baseline**, the same simulated starting state with both targets unchanged. A **held-out** run is reserved for testing and kept out of training.

## Run the dashboard on Windows

### If you already have this workspace

Open PowerShell and run:

```powershell
Set-Location E:\intern
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

Open the URL printed by Streamlit, usually [http://localhost:8501](http://localhost:8501). This calls the virtual environment's Python directly. Press **Ctrl+C** in PowerShell to stop the server.

### If you are starting from a fresh GitHub clone

Install **Git** and **Python 3.11**, the Python version used to verify the project. From PowerShell:

```powershell
git clone https://github.com/tusharshrivastav554/plant-energy-optimizer.git
Set-Location plant-energy-optimizer
py -3.11 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install -r requirements.txt
```

Download the open simulator and generate the experiments used by the Advisor and Optimizer. Run these commands once from the repository root:

```powershell
New-Item -ItemType Directory -Force data/raw/te | Out-Null
git clone https://github.com/jkitchin/tennessee-eastman-profbraatz.git data/raw/te/simulator-source
git -C data/raw/te/simulator-source checkout --detach 9a6c8e5fcef4a2850778704e7793c87b0a187005
& $projectPython -m src.data.simulate_te_setpoints
& $projectPython -m streamlit run src/dashboard/app.py
```

Wait for the generation command to write `data/raw/te/setpoint_experiments.parquet`. The command generates 216 runs and can take several minutes. If the simulator checkout already exists, start from the checkout command. Use `--workers 1` if your environment restricts parallel processes. MATLAB and a MathWorks account are unnecessary.

On macOS or Linux, create and activate the environment with `python3.11 -m venv .venv` and `source .venv/bin/activate`. Use `python` in place of `& $projectPython` and `mkdir -p data/raw/te` to create the directory.

## Use the dashboard

| Study | What to do | How to read the result |
|---|---|---|
| **Setpoint changes** | Choose a held-out starting state. Leave both sliders at zero for the baseline, then try a temperature or separator level change. | A negative **Relative change** means the model expects a lower 30-minute energy index. Check **Status** for any predicted or recorded limit violation. |
| **Optimizer** | Choose a held-out state and select **Grid**, **Bayesian**, or **SLSQP**. Start with Grid to evaluate every tested combination. | A suggestion includes the two setpoint changes and the recorded simulator reduction. If the app finds no eligible change, it withholds a suggestion. |
| **Mode transitions** | Select a held-out seed, target mode, and time in the simulated run. | Compare the 30-minute forecast with the recorded simulator result. Check pressure warnings for the full selected trajectory. |
| **Monitoring** | Open the view and download the Evidently report. | Drift means an input distribution shifted relative to the training sample. The report shows the individual scores and distributions. |

The Advisor and Optimizer use the simulated 30-minute response in the original Tennessee Eastman base case. The energy index is unitless. It combines normalized compressor power (50%), the reactor and condenser cooling valve openings (20% each), and the steam valve opening (10%). A percentage change in this index describes the simulated proxy. The project does not connect to a live plant.

## Set up the other studies

Keep running commands from the repository root with the same virtual environment.

```powershell
$projectPython = ".\.venv\Scripts\python.exe"
```

### Mode transitions and six steady-state operating points

Install **7-Zip** and make `7z` available on your PATH. Download [Ricker's steady-state archive](https://depts.washington.edu/control/LARRY/TE/tables.zip) to `data/raw/te/ricker_steady_states.zip`, then run:

```powershell
& $projectPython -m pip install -e ".[transitions]"
& $projectPython -m src.data.simulate_te_transitions
```

The transition generator uses TEP Studio to create 60 runs from Mode 1 to Modes 2–6. It checks each run's final pressure, product composition, and throughput against the published operating point. The output is `data/raw/te/mode_transitions.parquet`. Notebook 02 uses the same archive alongside the Python simulator to compare the six steady-state points.

### Fixed-setpoint forecast and monitoring

1. Download `TEP_FaultFree_Training.RData` and `TEP_FaultFree_Testing.RData` from [Rieth et al. on Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi%3A10.7910%2FDVN%2F6C3JR1) into `data/raw/te/`.
2. Convert the files and execute notebook 02:

   ```powershell
   & $projectPython -m src.data.convert_te_rdata
   & $projectPython -m nbconvert --to notebook --execute --output-dir data/raw/te --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 notebooks/02_te_eda_energy_proxy.ipynb
   ```

3. Open **Monitoring** in the dashboard. To generate the standalone HTML report too, run:

   ```powershell
   & $projectPython -m src.models.monitor_drift
   ```

Notebook 02 writes `data/processed/te_features.parquet`. The standalone report is `data/raw/te/drift_report.html`.

## Follow the notebooks

| Notebook | What you will see |
|---|---|
| [01 · Steel energy](notebooks/01_steel_eda_and_l1.ipynb) | Load the bundled UCI data, build calendar and recent-usage features, compare regressors, and explain the selected model with SHAP. |
| [02 · Tennessee Eastman](notebooks/02_te_eda_energy_proxy.ipynb) | Construct the energy index, forecast it 10 samples ahead, and compare the six steady-state operating points if the archive is present. |
| [03 · What-If Advisor](notebooks/03_whats_if_advisor.ipynb) | Evaluate changes against matched baseline runs and compare predicted and recorded energy during mode transitions. |
| [04 · Setpoint optimizer](notebooks/04_setpoint_optimizer.ipynb) | Compare three search methods and check each suggestion against the simulator's recorded results. |

Run `python -m notebook` from the activated environment to open the notebooks interactively. Choose the Python kernel from that environment. With GNU Make installed and the input datasets in place, `make all` executes all four notebooks, regenerates the experiments, and writes the drift report. `make dashboard` starts Streamlit. `make all WORKERS=6` uses six simulator workers.

Notebooks 01 and 02 log their experiments to the local `mlflow.db`. To browse the runs, use `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the activated environment and open [http://localhost:5000](http://localhost:5000).

## Final evaluation

| Study | Held-out result |
|---|---|
| Steel energy estimate | Time-series cross-validation R² of 0.9957. Test MAE of 0.828 kWh, or 3.28% of the mean measured usage. The model uses same-interval electrical readings. |
| TE fixed-setpoint forecast | Ridge MAE of 0.01317 versus 0.01882 for carrying the current index forward. Held-out R² was 0.149. |
| TE setpoint changes | Mean absolute error of 0.00029 for predicted changes versus 0.00509 for a zero-change baseline. |
| TE mode transitions | 7,036 of 7,040 held-out ramp forecasts were within 15% of the simulator. Four misses occurred near the start of Mode 5 ramps. |
| Constrained optimization | All three search methods found simulator-checked suggestions in four of six held-out states. The best index reduction was 0.122%, below the 5% goal. |
| Input drift | Evidently flagged 0 of 9 monitored inputs in the fixed-setpoint holdout. |

All 60 transition runs reached the terminal tolerance for pressure, product composition, and throughput. Thirty-two crossed the project's demonstration pressure band at least once during the transition. The optimizer evaluates two controls and verifies limits at the stored sample times.

## Repository and GitHub

- `src/data/` prepares data and runs the simulators. `src/models/` fits and evaluates the forecasts. `src/optimization/` implements the constrained searches.
- `src/dashboard/app.py` is the Streamlit entry point. `pyproject.toml` declares package dependencies and `requirements.txt` installs the project in editable mode.
- The repository includes the Steel CSV, its processed features, the notebooks, source, and the PowerPoint guide. Tennessee Eastman downloads, generated datasets, MLflow runs, the virtual environment, and local ZIP bundles are ignored by Git and recreated with the steps above.

To publish your local changes after reviewing them, stage the project files and check the staged summary before committing:

```powershell
git status --short
git add .gitattributes .gitignore README.md Makefile pyproject.toml requirements.txt docs/plant-energy-optimizer-guide.pptx notebooks src
git diff --cached --stat
git commit -m "Complete plant energy optimizer prototype and user guide"
git push origin main
```

## Data credits and license

The project code uses the [MIT License](LICENSE).

- **Steel data.** Sathishkumar V E, Changsun Shin, and Yongyun Cho (2021). The repository includes a CSV export of their data and a derived Parquet file with engineered features. Both are based on the [UCI Steel Industry Energy Consumption dataset](https://doi.org/10.24432/C52G8C), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Tennessee Eastman references.** The fixed-setpoint forecast uses [Rieth et al.'s fault-free simulation data](https://doi.org/10.7910/DVN/6C3JR1). Steady-state and transition comparisons use [Ricker's published operating points](https://depts.washington.edu/control/LARRY/TE/download.html). The project generates transition data locally as an alternative to downloading the [Reinartz extended benchmark](https://doi.org/10.11583/DTU.13385936).
