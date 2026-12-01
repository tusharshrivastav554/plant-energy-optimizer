PYTHON ?= python
WORKERS ?= 1
EXECUTE = $(PYTHON) -m nbconvert --to notebook --execute --output-dir data/raw/te --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600

.PHONY: all evaluate steel te-forecast setpoint-data transition-data advisor optimizer drift dashboard

all: evaluate drift

evaluate: steel te-forecast advisor optimizer

steel:
	$(EXECUTE) notebooks/01_steel_eda_and_l1.ipynb

te-forecast:
	$(EXECUTE) notebooks/02_te_eda_energy_proxy.ipynb

setpoint-data:
	$(PYTHON) -m src.data.simulate_te_setpoints --workers $(WORKERS)

transition-data:
	$(PYTHON) -m src.data.simulate_te_transitions --workers $(WORKERS)

advisor: setpoint-data transition-data
	$(EXECUTE) notebooks/03_whats_if_advisor.ipynb

optimizer: setpoint-data
	$(EXECUTE) notebooks/04_setpoint_optimizer.ipynb

drift: te-forecast
	$(PYTHON) -m src.models.monitor_drift

dashboard:
	$(PYTHON) -m streamlit run src/dashboard/app.py
