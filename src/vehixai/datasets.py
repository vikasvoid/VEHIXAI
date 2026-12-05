"""Load and prepare NASA PCoE engine and battery benchmark datasets.

Raw benchmark files are intentionally kept outside the repository. See
``docs/datasets.md`` for source, expected columns, and access notes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


CMAPSS_COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
BATTERY_COLUMNS = {
    "unit": "cell",
    "cycle": "cycle",
    "capacity": "discharge_ah",
    "charge_ah": "charge_ah",
    "coulombic_efficiency": "coulombic_efficiency",
    "v_max": "v_max",
    "v_min": "v_min",
    "duration_s": "duration_s",
}
BATTERY_FEATURES = ["capacity", "charge_ah", "v_max", "v_min", "duration_s"]


def _validate_window_length(n: int) -> None:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")


def _clean_cycle_data(df: pd.DataFrame, required_columns: list[str]) -> pd.DataFrame:
    """Drop exact duplicate and incomplete records; reject ambiguous cycles."""
    missing_columns = set(required_columns).difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    clean = df.loc[:, required_columns].copy()
    for column in required_columns:
        if column != "unit":
            clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean["unit"] = clean["unit"].astype("string").str.strip()
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(subset=required_columns)
    clean = clean[clean["unit"] != ""]
    clean = clean.drop_duplicates()
    if clean.empty:
        raise ValueError("Dataset contains no complete records")
    if (clean["cycle"] <= 0).any():
        raise ValueError("cycle values must be positive")

    duplicate_cycles = clean.duplicated(["unit", "cycle"], keep=False)
    if duplicate_cycles.any():
        raise ValueError("Dataset contains conflicting records for the same unit and cycle")
    return clean.sort_values(["unit", "cycle"], kind="stable").reset_index(drop=True)


def load_cmapss(path: str | Path) -> pd.DataFrame:
    """Load a whitespace-separated C-MAPSS FD001 file and calculate RUL.

    Incomplete rows and exact duplicate records are removed. RUL is measured
    in cycles remaining until the last retained record for each engine.
    """
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    if raw.shape[1] != len(CMAPSS_COLUMNS):
        raise ValueError(
            f"Expected {len(CMAPSS_COLUMNS)} C-MAPSS columns, found {raw.shape[1]}"
        )
    raw.columns = CMAPSS_COLUMNS
    df = _clean_cycle_data(raw, CMAPSS_COLUMNS)
    max_cycles = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycles - df["cycle"]
    return df


def load_battery(path: str | Path) -> pd.DataFrame:
    """Load the documented NASA PCoE-derived cycle CSV.

    The CSV must provide the source fields ``cell``, ``cycle``,
    ``discharge_ah``, ``charge_ah``, ``coulombic_efficiency``, ``v_max``,
    ``v_min``, and ``duration_s``. Incomplete and exact duplicate records are
    removed; ambiguous duplicate cell/cycle records raise ``ValueError``.
    """
    raw = pd.read_csv(path)
    missing = set(BATTERY_COLUMNS.values()).difference(raw.columns)
    if missing:
        raise ValueError(f"Battery dataset is missing required columns: {sorted(missing)}")
    df = raw.rename(columns={source: target for target, source in BATTERY_COLUMNS.items()})
    return _clean_cycle_data(df, list(BATTERY_COLUMNS))


def _window_sequences(
    df: pd.DataFrame,
    n: int,
    feature_columns: list[str],
    label_column: str,
    predict_next: bool,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_window_length(n)
    if not feature_columns:
        raise ValueError("At least one feature column is required")
    needed = {"unit", "cycle", label_column, *feature_columns}
    missing = needed.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    windows: list[np.ndarray] = []
    labels: list[float] = []
    offset = 1 if predict_next else 0
    for _, sequence in df.groupby("unit", sort=False):
        sequence = sequence.sort_values("cycle", kind="stable")
        values = sequence[feature_columns].to_numpy(dtype=float)
        targets = sequence[label_column].to_numpy(dtype=float)
        cycles = sequence["cycle"].to_numpy(dtype=float)
        last_start = len(sequence) - n - offset
        for start in range(max(0, last_start + 1)):
            end = start + n
            if not np.all(np.diff(cycles[start:end + offset]) == 1):
                continue
            windows.append(values[start:end])
            labels.append(targets[end] if predict_next else targets[end - 1])

    return (
        np.stack(windows) if windows else np.empty((0, n, len(feature_columns))),
        np.asarray(labels, dtype=float),
    )


def make_windows(df: pd.DataFrame, n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Create sensor windows per engine, labeled with the window-end RUL."""
    return _window_sequences(
        df,
        n,
        [column for column in df.columns if column.startswith("sensor_")],
        "RUL",
        predict_next=False,
    )


def make_battery_windows(
    df: pd.DataFrame, n: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    """Create battery windows labeled with the following cycle's capacity."""
    return _window_sequences(
        df,
        n,
        BATTERY_FEATURES,
        "capacity",
        predict_next=True,
    )


def split_by_unit(
    df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cycle records by asset so no unit occurs in both partitions."""
    if (
        isinstance(test_frac, (bool, np.bool_))
        or not isinstance(test_frac, (int, float, np.number))
        or not np.isfinite(test_frac)
        or not 0 < test_frac < 1
    ):
        raise ValueError("test_frac must be between 0 and 1")
    if "unit" not in df.columns:
        raise ValueError("Dataset must contain a 'unit' column")
    units = df["unit"].dropna().unique().tolist()
    if len(units) < 2:
        raise ValueError("At least two units are required for a train/test split")

    test_count = int(np.ceil(len(units) * test_frac))
    if test_count >= len(units):
        raise ValueError("test_frac leaves no units for training")
    train_units, test_units = train_test_split(
        units, test_size=test_frac, random_state=seed
    )
    return (
        df[df["unit"].isin(train_units)].copy().reset_index(drop=True),
        df[df["unit"].isin(test_units)].copy().reset_index(drop=True),
    )
