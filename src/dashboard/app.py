"""Streamlit interface for the Tennessee Eastman What-If Advisor."""

import pandas as pd
import streamlit as st

from src.data.features import TE_CONSTRAINTS, TE_VARIABLE_NAMES
from src.data.simulate_te_setpoints import (
    CONTROL_COLUMNS,
    CONTROL_LEVELS,
    EXPERIMENT_PATH,
    QUALITY_COLUMN,
)
from src.data.simulate_te_transitions import TRANSITION_PATH
from src.models.mode_transition import TransitionEvaluation, evaluate_transitions
from src.models.monitor_drift import DRIFT_COLUMNS, FEATURE_PATH, monitor_drift
from src.models.what_if import QUALITY_TOLERANCE, Evaluation, train_advisor
from src.optimization.setpoints import METHODS, optimize_setpoints


@st.cache_resource
def load_advisor(data_version: int) -> Evaluation:
    return train_advisor()


def show_setpoints() -> None:
    st.caption("Mode 1 simulation · 30-minute response · dimensionless energy index")
    if not EXPERIMENT_PATH.is_file():
        st.info("Generate the setpoint experiments from the project root to load this advisor.")
        st.code("python -m src.data.simulate_te_setpoints", language="powershell")
        return
    try:
        evaluation = load_advisor(EXPERIMENT_PATH.stat().st_mtime_ns)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load the setpoint experiments. {error}")
        return

    cases = evaluation.holdout.drop_duplicates("seed").set_index("seed")
    controls, results = st.columns([1, 2], gap="large")
    with controls:
        seed = st.selectbox("Held-out starting state", cases.index, format_func=lambda seed: f"Run {seed}")
        current = cases.loc[seed]
        st.caption(
            f"Observed reactor pressure {current['current_XMEAS_7']:.1f} kPa · "
            f"temperature {current['current_XMEAS_9']:.2f} °C"
        )
        temperature = st.select_slider("Reactor temperature change (°C)", CONTROL_LEVELS[0], value=0.0)
        level = st.select_slider("Separator level change (percentage points)", CONTROL_LEVELS[1], value=0.0)
        st.caption(
            f"Proposed targets {current['reactor_temperature_setpoint'] + temperature:.2f} °C "
            f"and {current['separator_level_setpoint'] + level:.1f}%"
        )

    with results:
        forecast = evaluation.model.scenario(current, temperature, level)
        recorded = evaluation.holdout.loc[
            evaluation.holdout["seed"].eq(seed)
            & evaluation.holdout[CONTROL_COLUMNS[0]].eq(temperature)
            & evaluation.holdout[CONTROL_COLUMNS[1]].eq(level)
        ].iloc[0]
        baseline, proposed = forecast["energy_index"]
        change = 100 * (proposed - baseline) / baseline
        before, after, delta = st.columns(3)
        before.metric("Baseline index", f"{baseline:.4f}")
        after.metric("Proposed index", f"{proposed:.4f}")
        delta.metric("Relative change", f"{change:+.2f}%")

        st.subheader("Constraint checks")
        quality = current[f"current_{QUALITY_COLUMN}"]
        limits = {
            **TE_CONSTRAINTS,
            QUALITY_COLUMN: (quality - QUALITY_TOLERANCE, quality + QUALITY_TOLERANCE),
        }
        rows = []
        for name, (lower, upper) in limits.items():
            columns = [f"min_{name}", f"max_{name}"]
            low, high = sorted(forecast.loc["Proposed", columns])
            observed_low, observed_high = recorded[columns]
            if observed_low < lower or observed_high > upper:
                status = "Simulator violation"
            elif low < lower or high > upper:
                status = "Predicted violation"
            else:
                status = "Within limits"
            rows.append({
                "Signal": TE_VARIABLE_NAMES.get(name, "Product G share (%)"),
                "Predicted range": f"{low:.2f} to {high:.2f}",
                "Simulator range": f"{observed_low:.2f} to {observed_high:.2f}",
                "Demo limits": f"{lower:.2f} to {upper:.2f}",
                "Status": status,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            f"The product G share check uses a demonstration band of ±{QUALITY_TOLERANCE:g} percentage point "
            "around the observed starting value."
        )
        if any(row["Status"] != "Within limits" for row in rows):
            st.warning("The simulator or surrogate flagged a limit violation for this scenario.")


@st.cache_resource
def load_transitions(data_version: int) -> TransitionEvaluation:
    return evaluate_transitions()


def show_transitions() -> None:
    st.caption("Mode 1 start · 30-minute mean energy index · held-out simulator trajectories")
    if not TRANSITION_PATH.is_file():
        st.info("Generate the mode-transition runs to load this study.")
        st.code("python -m src.data.simulate_te_transitions")
        return
    evaluation = load_transitions(TRANSITION_PATH.stat().st_mtime_ns)
    samples = evaluation.comparison
    selectors = st.columns(3)
    seed = selectors[0].selectbox("Held-out run seed", sorted(samples["seed"].unique()), key="transition_seed")
    mode = selectors[1].selectbox("Target mode", sorted(samples["target_mode"].unique()))
    run = samples.loc[samples["seed"].eq(seed) & samples["target_mode"].eq(mode)]
    hours = selectors[2].selectbox("Hours into run", run["hours"], format_func=lambda value: f"{value:.2f} h")
    row = run.loc[run["hours"].eq(hours)].iloc[0]

    current, forecast, observed = st.columns(3)
    current.metric("Current index", f"{row['energy_index']:.4f}")
    forecast.metric("Forecast mean index", f"{row['forecast_energy_index']:.4f}")
    observed.metric("Simulator mean index", f"{row['future_energy_index']:.4f}")
    st.caption(f"Commanded ramp duration {row['ramp_hours']:.0f} hours")
    st.line_chart(run.set_index("hours")[["forecast_energy_index", "future_energy_index"]].rename(
        columns={"forecast_energy_index": "Forecast", "future_energy_index": "Simulator"}
    ), x_label="Hours", y_label="30-minute mean energy index")
    lower, upper = TE_CONSTRAINTS["XMEAS_7"]
    outside = (~run["XMEAS_7"].between(lower, upper)).sum()
    if outside:
        st.warning(f"Reactor pressure crossed the demo limits in {outside} recorded samples.")


def show_optimizer() -> None:
    st.caption("Mode 1 simulation · paired 30-minute runs · two studied setpoints")
    if not EXPERIMENT_PATH.is_file():
        st.info("Generate the setpoint experiments to load this study.")
        st.code("python -m src.data.simulate_te_setpoints")
        return
    evaluation = load_advisor(EXPERIMENT_PATH.stat().st_mtime_ns)
    selectors = st.columns(2)
    seed = selectors[0].selectbox("Held-out state", sorted(evaluation.holdout["seed"].unique()),
                                 key="optimizer_seed")
    method = selectors[1].selectbox("Search method", METHODS)
    recommendation = optimize_setpoints(evaluation, seed, method)
    if recommendation is None:
        st.info("This search found no energy-saving change that passed the simulator checks.")
        return
    temperature, level = recommendation.changes
    reactor, separator, savings = st.columns(3)
    reactor.metric("Reactor temperature change", f"{temperature:+.1f} °C")
    separator.metric("Separator level change", f"{level:+.1f} pp")
    savings.metric("Simulator index reduction", f"{recommendation.simulator_savings_percent:.3f}%")
    st.caption(f"Surrogate estimate {recommendation.forecast_savings_percent:.3f}% reduction.")


@st.cache_data
def load_drift(data_version: int) -> tuple[int, str]:
    snapshot = monitor_drift()
    summary = next(
        metric["value"] for metric in snapshot.dict()["metrics"]
        if metric["metric_name"].startswith("DriftedColumnsCount(")
    )
    return int(summary["count"]), snapshot.get_html_str(as_iframe=False)


def show_monitoring() -> None:
    st.caption("Evidently input drift · Rieth training runs compared with held-out runs")
    if not FEATURE_PATH.is_file():
        st.info("Run notebook 02 to produce the forecast data for monitoring.")
        return
    try:
        count, report = load_drift(FEATURE_PATH.stat().st_mtime_ns)
    except (ImportError, ValueError) as error:
        st.error(f"Could not evaluate drift. {error}")
        return
    st.metric("Inputs flagged for drift", f"{count} of {len(DRIFT_COLUMNS)}")
    st.write("The report compares up to 3,000 samples per split and includes each signal's score and distribution.")
    st.download_button("Download Evidently report", data=report, file_name="te_drift_report.html", mime="text/html")


def main() -> None:
    st.set_page_config(page_title="Tennessee Eastman What-If Advisor", layout="wide")
    st.title("Tennessee Eastman What-If Advisor")
    studies = {
        "Setpoint changes": show_setpoints,
        "Mode transitions": show_transitions,
        "Optimizer": show_optimizer,
        "Monitoring": show_monitoring,
    }
    study = st.radio("Study", studies, horizontal=True)
    studies[study]()


if __name__ == "__main__":
    main()
