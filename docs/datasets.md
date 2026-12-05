# Dataset sources and loaders

The repository contains loader code, not the full benchmark files. Download
datasets yourself and keep them under the ignored `data/` directory. The
repository has no dataset license or permission grant, and no raw dataset was
present during implementation; verify the terms attached to the exact source
and version before use or redistribution.

## NASA C-MAPSS FD001

C-MAPSS is a simulated turbofan-engine degradation benchmark associated with
NASA's Prognostics Center of Excellence. The historical NASA PCoE repository
address is <https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>;
it currently redirects to a general NASA division page, so the file's current
availability and terms could not be confirmed here. Do not treat this reference
as a license statement.

Download the FD001 files from an authorized source. For the training file:

```python
from vehixai.datasets import load_cmapss, make_windows, split_by_unit

records = load_cmapss("data/train_FD001.txt")
train_records, test_records = split_by_unit(records, test_frac=0.2, seed=42)
X_train, y_train = make_windows(train_records, n=30)
X_test, y_test = make_windows(test_records, n=30)
```

The whitespace-delimited input must have 26 fields: `unit`, `cycle`,
`setting_1`–`setting_3`, and `sensor_1`–`sensor_21`. RUL is the last retained
cycle for that engine minus the row's cycle. The loader removes incomplete
records and exact duplicate records, and rejects conflicting records for the
same engine and cycle. Window features are the 21 sensors, and the window-end
RUL is the target.

## NASA PCoE-derived battery cycles

The currently documented processed CSV endpoint is
<https://lemonergy.com/data/ageing/nasa-pcoe/cycles.csv>. The endpoint returned
a CSV with fields including `cell`, `cycle`, `charge_ah`, `discharge_ah`,
`coulombic_efficiency`, `v_max`, `v_min`, and `duration_s` when checked. This
confirms the endpoint's current schema, not the dataset's full provenance or
the processor's right to redistribute it. NASA's original source does not
provide an explicit open-source license in the evidence available here; obtain
and review applicable terms before using or redistributing either original or
processed files.

Save an authorized copy as `data/NASA_batteries/cycles.csv`:

```python
from vehixai.datasets import load_battery, make_battery_windows, split_by_unit

records = load_battery("data/NASA_batteries/cycles.csv")
train_records, test_records = split_by_unit(records, test_frac=0.2, seed=42)
X_train, y_train = make_battery_windows(train_records, n=30)
X_test, y_test = make_battery_windows(test_records, n=30)
```

Required source fields are `cell`, `cycle`, `discharge_ah`, `charge_ah`,
`coulombic_efficiency`, `v_max`, `v_min`, and `duration_s`. They are returned
as `unit`, `cycle`, `capacity`, `charge_ah`, `coulombic_efficiency`, `v_max`,
`v_min`, and `duration_s`. Incomplete and exact duplicate records are removed;
conflicting records for a cell and cycle are rejected. The five input
measurements are `capacity`, `charge_ah`, `v_max`, `v_min`, and `duration_s`;
the target is capacity at the cycle immediately after each window.

## Cleaning, splits, and model feature schema

Split cycle records by `unit` **before** making windows. This prevents windows
from the same engine or battery appearing in both partitions. Windows never
span asset boundaries or gaps in cycle numbering. `split_by_unit` requires at
least two units and returns independent copies; pass the same seed to
reproduce the split.

Both diagnosis estimators consume the 15 named signal features declared in
`vehixai.features.FEATURE_NAMES`. `make_feature_dataset(windows, labels)`
returns a DataFrame in that exact order and a target Series;
`load_feature_csv(path)` enforces the same schema for saved feature datasets.
Incomplete feature rows and exact duplicate rows are discarded. Unknown
feature columns are ignored, and missing required feature columns are an error.
This keeps Random Forest and XGBoost input structure consistent without
changing either model.

## Reproducible small demo input

The deterministic signal generator supplies a small raw-window sample without
downloading a large benchmark:

```python
from vehixai.data import make_sample_dataset, make_feature_dataset

windows, labels = make_sample_dataset(seed=42)
features, targets = make_feature_dataset(windows, labels)
```

The returned sample is generated at runtime (ten signal windows across the
four demo labels); it is not represented as a real-world benchmark or a
replacement for validating on authorized C-MAPSS or battery data.
Demo class IDs follow `vehixai.data.CLASSES`: `0` healthy, `1` bearing wear,
`2` overheating, and `3` electrical fault.
