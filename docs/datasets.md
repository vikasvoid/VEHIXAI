# Public Benchmark Datasets

VEHIXAI uses public datasets to evaluate vehicle and battery health monitoring models using real-world degradation measurements.

## 1. NASA C-MAPSS Turbofan Engine Dataset

**Source:** NASA Prognostics Center of Excellence (PCoE)  
**Dataset:** Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)  
**Subset used:** FD001  
**File:** `train_FD001.txt`

### Description

C-MAPSS contains simulated turbofan engine degradation data. FD001 contains multiple engine units, each with measurements recorded over successive operating cycles.

The dataset includes:
- Engine unit identifier
- Operating cycle
- Three operating settings
- 21 sensor measurements
- Remaining Useful Life (RUL), calculated from the final observed cycle

### Download

1. Visit the [NASA C-MAPSS dataset page](https://data.nasa.gov/).
2. Search for the NASA C-MAPSS turbofan engine degradation dataset.
3. Download and extract the dataset.
4. Place `train_FD001.txt` inside `data/`.

### Processing

The `load_cmapss()` function reads the whitespace-separated file, assigns column names and calculates RUL for each engine unit.

The `make_windows()` function generates sliding windows of 30 consecutive cycles using the 21 sensor measurements.

The `split_by_unit()` function separates training and testing data by engine unit to prevent data leakage.

## 2. NASA PCoE Li-ion Battery Ageing Dataset

**Source:** NASA Prognostics Center of Excellence (PCoE)  
**Dataset:** Li-ion Battery Ageing Dataset  
**Processed file used:** `cycles.csv`

### Description

The dataset contains battery ageing measurements across 34 battery cells and 2,825 cycle records.

Relevant measurements include:
- Battery identifier
- Cycle number
- Discharge capacity (Ah)
- Charge capacity (Ah)
- Coulombic efficiency
- Maximum and minimum voltage
- Test duration

Discharge capacity is used as the primary indicator of battery degradation.

### Download

The processed cycle-level CSV was obtained from:

[Lemonergy – NASA PCoE Battery Ageing Data](https://lemonergy.com/data/ageing/nasa-pcoe/cycles.csv)

Place the downloaded file inside:

`data/NASA_batteries/cycles.csv`

**Note:** This is a processed dataset derived from NASA PCoE battery measurements, not the original NASA `.mat` files. The original NASA record does not specify an explicit open-source licence. Users should verify the source terms before redistribution.

### Processing

The `load_battery()` function loads the CSV, renames the battery identifier to `unit`, and maps discharge capacity to `capacity`.

The `make_battery_windows()` function generates windows of 30 consecutive cycles using five features:
- Discharge capacity
- Charge capacity
- Maximum voltage
- Minimum voltage
- Test duration

The label is the discharge capacity at the next cycle, allowing the model to learn future capacity degradation.

## 3. Data Storage and Version Control

Downloaded datasets are stored locally in the `data/` directory.

Large raw and processed datasets should not be committed to Git. The project uses Git ignore rules to exclude local dataset files.

Expected directory structure:

```text
VEHIXAI/
├── data/
│   ├── train_FD001.txt
│   └── NASA_batteries/
│       └── cycles.csv
├── docs/
│   └── datasets.md
└── src/
    └── vehixai/
        └── datasets.py
```