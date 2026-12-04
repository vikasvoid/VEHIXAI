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
    raise NotImplementedError("TODO: read train_FD001.txt, name columns, add RUL = max_cycle - cycle")


def make_windows(df: pd.DataFrame, n: int = 30):
    raise NotImplementedError("TODO: sliding windows grouped by engine unit")


def split_by_unit(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    raise NotImplementedError("TODO: train/test split by engine unit (no leakage)")
