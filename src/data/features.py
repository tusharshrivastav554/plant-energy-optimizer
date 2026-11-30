"""
src/data/features.py — Shared feature engineering utilities
"""
import numpy as np
import pandas as pd


# ── Tennessee Eastman variable catalogue ───────────────────────────────────
TE_VARIABLE_NAMES = {
    **{f"XMEAS_{i}": name for i, name in enumerate([
        "A Feed (stream 1)",       # 1
        "D Feed (stream 2)",       # 2
        "E Feed (stream 3)",       # 3
        "Total feed (stream 4)",   # 4
        "Recycle flow (stream 8)", # 5
        "Reactor feed rate",       # 6
        "Reactor pressure",        # 7
        "Reactor level",           # 8
        "Reactor temperature",     # 9
        "Purge rate (stream 9)",   # 10
        "Product sep temp",        # 11
        "Product sep level",       # 12
        "Product sep pressure",    # 13
        "Product sep underflow",   # 14
        "Stripper level",          # 15
        "Stripper pressure",       # 16
        "Stripper underflow",      # 17
        "Stripper temperature",    # 18
        "Stripper steam flow",     # 19
        "Compressor work (kW)",    # 20  ← energy proxy!
        "Reactor CW outlet temp",  # 21
        "Separator CW outlet temp",# 22
        "Component A (stream 6)",  # 23
        "Component B (stream 6)",  # 24
        "Component C (stream 6)",  # 25
        "Component D (stream 6)",  # 26
        "Component E (stream 6)",  # 27
        "Component F (stream 6)",  # 28
        "Component D (stream 9)",  # 29
        "Component E (stream 9)",  # 30
        "Component F (stream 9)",  # 31
        "Component G (stream 9)",  # 32
        "Component H (stream 9)",  # 33
        "Component D (stream 11)", # 34
        "Component E (stream 11)", # 35
        "Component F (stream 11)", # 36
        "Component G (stream 11)", # 37
        "Component H (stream 11)", # 38
        "D Feed flow (stream 1)",  # 39
        "E Feed flow (stream 2)",  # 40
        "A Feed flow (stream 3)",  # 41
    ], start=1)},
    **{f"XMV_{i}": name for i, name in enumerate([
        "D feed flow valve",       # 1
        "E feed flow valve",       # 2
        "A feed flow valve",       # 3
        "Total feed flow valve",   # 4
        "Compressor recycle valve",# 5
        "Purge valve",             # 6
        "Separator liquid valve",  # 7
        "Stripper liquid valve",   # 8
        "Stripper steam valve",    # 9  ← cooling proxy
        "Reactor CW flow valve",   # 10 ← cooling proxy
        "Condenser CW flow valve", # 11 ← cooling proxy
    ], start=1)},
}

# Variables most relevant for energy optimisation
TE_ENERGY_VARS = {
    "XMEAS_20": 0.50,  # Compressor work — direct energy
    "XMV_10":   0.20,  # Reactor cooling water
    "XMV_11":   0.20,  # Condenser cooling
    "XMV_9":    0.10,  # Stripper steam
}

# TE safety constraints (approximate, from literature)
TE_CONSTRAINTS = {
    "XMEAS_7":  (2700, 2900),   # Reactor pressure (kPa) — do NOT exceed 3000
    "XMEAS_9":  (100, 150),     # Reactor temperature (°C)
    "XMEAS_8":  (50, 100),      # Reactor level (%)
    "XMEAS_12": (30, 100),      # Sep level (%)
    "XMEAS_15": (30, 100),      # Stripper level (%)
}


def build_energy_index(df: pd.DataFrame, weights: dict = None) -> pd.Series:
    """
    Build a composite energy index from TE variables.

    Args:
        df: DataFrame with XMEAS_* and XMV_* columns
        weights: dict of {col: weight}. Defaults to TE_ENERGY_VARS.

    Returns:
        Series of normalised energy index values in [0, 1].
    """
    if weights is None:
        weights = TE_ENERGY_VARS

    normed = pd.DataFrame(index=df.index)
    for col, w in weights.items():
        if col in df.columns:
            mn, mx = df[col].min(), df[col].max()
            normed[col] = (df[col] - mn) / (mx - mn + 1e-9) * w
        else:
            print(f"  Warning: {col} not found, skipping")

    return normed.sum(axis=1)


def add_lag_features(df: pd.DataFrame, target_col: str,
                     lags=(1, 3, 10), windows=(5, 20),
                     group_col: str = None) -> pd.DataFrame:
    """
    Add lag and rolling-window features, respecting run boundaries.

    Args:
        df: input DataFrame (sorted by time within each run)
        target_col: column to lag
        lags: iterable of lag steps
        windows: iterable of rolling window sizes
        group_col: if set, lags are computed within each group (run)

    Returns:
        DataFrame with new columns appended.
    """
    df = df.copy()
    if group_col and group_col in df.columns:
        g = df.groupby(group_col)[target_col]
        for lag in lags:
            df[f"{target_col}_lag{lag}"] = g.transform(lambda s: s.shift(lag))
        for w in windows:
            df[f"{target_col}_rm{w}"] = g.transform(lambda s: s.shift(1).rolling(w).mean())
    else:
        for lag in lags:
            df[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)
        for w in windows:
            df[f"{target_col}_rm{w}"] = df[target_col].shift(1).rolling(w).mean()
    return df


def add_cyclical_time(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    """Add sine/cosine-encoded hour, day-of-week, and month features."""
    df = df.copy()
    ts = df[timestamp_col]
    df["hour"]     = ts.dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
    df["month_sin"]= np.sin(2 * np.pi * ts.dt.month / 12)
    df["month_cos"]= np.cos(2 * np.pi * ts.dt.month / 12)
    df["is_weekend"]= (ts.dt.dayofweek >= 5).astype(int)
    return df
