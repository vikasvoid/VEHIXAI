"""OWNER: Srujan V Gowda  |  Branch: feature/real-datasets
TASK: Load public benchmark data so the pipeline is not synthetic-only (Phase 2).

TODO (tick each when done):
[ ] 1. Download NASA C-MAPSS (FD001) into data/ (do NOT commit large files; data/ is git-ignored)
[ ] 2. Implement load_cmapss(path) -> DataFrame with unit, cycle, sensors, RUL column
[ ] 3. Implement make_windows(df, n=30) -> sliding windows per engine (split BY UNIT, never random)
[ ] 4. Do the same for a Li-ion battery-ageing dataset (capacity fade)
[ ] 5. Write docs/datasets.md explaining sources, licence and how to download
"""
import pandas as pd


def load_cmapss(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)

    df.columns = (
        ["unit", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    max_cycles = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycles - df["cycle"]

    return df
def load_battery(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df = df.rename(columns={
        "cell": "unit",
        "discharge_ah": "capacity"
    })

    df = df[[
        "unit",
        "cycle",
        "capacity",
        "charge_ah",
        "coulombic_efficiency",
        "v_max",
        "v_min",
        "duration_s"
    ]]

    df = df.sort_values(
        ["unit", "cycle"]
    ).reset_index(drop=True)

    return df
def make_battery_windows(df: pd.DataFrame, n: int = 30):
    import numpy as np

    windows = []
    labels = []

    feature_cols = [
        "capacity",
        "charge_ah",
        "v_max",
        "v_min",
        "duration_s"
    ]

    for unit in df["unit"].unique():
        battery = df[df["unit"] == unit].sort_values("cycle")

        values = battery[feature_cols].to_numpy()
        capacity = battery["capacity"].to_numpy()

        for i in range(len(battery) - n):
            windows.append(values[i:i+n])
            labels.append(capacity[i+n])

    return np.array(windows), np.array(labels)
def make_windows(df: pd.DataFrame, n: int = 30):
    import numpy as np

    windows = []
    labels = []

    feature_cols = [
        col for col in df.columns
        if col.startswith("sensor_")
    ]

    for unit in df["unit"].unique():
        engine = df[df["unit"] == unit].sort_values("cycle")

        values = engine[feature_cols].to_numpy()
        rul = engine["RUL"].to_numpy()

        for i in range(len(engine) - n + 1):
            windows.append(values[i:i+n])
            labels.append(rul[i+n-1])

    return np.array(windows), np.array(labels)

def split_by_unit(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    from sklearn.model_selection import train_test_split

    units = df["unit"].unique()

    train_units, test_units = train_test_split(
        units,
        test_size=test_frac,
        random_state=seed
    )

    train_df = df[df["unit"].isin(train_units)].copy()
    test_df = df[df["unit"].isin(test_units)].copy()

    return train_df, test_df
