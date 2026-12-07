"""
Task 1: Dataset Generation and Versioning
Generates V1 (800 records, seed=42) and V2 (400 records, seed=43)
for peak net electrical demand forecasting in a university microgrid.
"""

import numpy as np
import pandas as pd
import os
import hashlib
import json
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def generate_dataset(n_records: int, seed: int, version: str) -> pd.DataFrame:
    """
    Generate a synthetic dataset for the microgrid peak demand scenario.

    Parameters
    ----------
    n_records : int   Number of records to generate.
    seed      : int   Random seed for reproducibility.
    version   : str   'V1' or 'V2' – controls the input distributions.

    Returns
    -------
    pd.DataFrame with record_id, raw features and peak_net_demand_kw.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1.  Draw normalised inputs from U(0,1) or the V2 override ranges
    # ------------------------------------------------------------------
    if version == "V1":
        a_norm = rng.uniform(0.0, 1.0, n_records)   # building_occupancy
        b_norm = rng.uniform(0.0, 1.0, n_records)   # laboratory_utilization
        c_norm = rng.uniform(0.0, 1.0, n_records)   # ambient_temperature
        d_norm = rng.uniform(0.0, 1.0, n_records)   # ac_utilization
        e_norm = rng.uniform(0.0, 1.0, n_records)   # server_load
        f_norm = rng.uniform(0.0, 1.0, n_records)   # expected_solar_output
        g_norm = rng.uniform(0.0, 1.0, n_records)   # battery_discharge_plan
    else:  # V2: summer examination conditions
        a_norm = rng.uniform(0.25, 1.0,  n_records)  # higher occupancy
        b_norm = rng.uniform(0.0,  1.0,  n_records)
        c_norm = rng.uniform(0.25, 1.0,  n_records)  # hotter
        d_norm = rng.uniform(0.25, 1.0,  n_records)  # more AC
        e_norm = rng.uniform(0.0,  1.0,  n_records)
        f_norm = rng.uniform(0.0,  0.75, n_records)  # weaker solar
        g_norm = rng.uniform(0.0,  1.0,  n_records)

    # Binary: working_day ~ Bernoulli(0.5), same for both versions
    h = rng.integers(0, 2, n_records).astype(float)   # 0 or 1

    # ------------------------------------------------------------------
    # 2.  Map normalised values → physical ranges
    # ------------------------------------------------------------------
    building_occupancy      = np.round(10  + a_norm * (100 - 10))   # 10–100 %
    laboratory_utilization  = np.round(0   + b_norm * 100)          # 0–100 %
    ambient_temperature     = 18 + c_norm * (46 - 18)               # 18–46 °C
    ac_utilization          = np.round(0   + d_norm * 100)          # 0–100 %
    server_load             = np.round(20  + e_norm * (100 - 20))   # 20–100 %
    expected_solar_output   = 0   + f_norm * 200                    # 0–200 kW
    battery_discharge_plan  = 0   + g_norm * 100                    # 0–100 kW
    working_day             = h

    # ------------------------------------------------------------------
    # 3.  Recompute normalised values from physical values
    #     (integer rounding means they may differ slightly from original draws)
    # ------------------------------------------------------------------
    a = (building_occupancy - 10)  / (100 - 10)
    b = laboratory_utilization     / 100.0
    c = (ambient_temperature - 18) / (46 - 18)
    d = ac_utilization             / 100.0
    e = (server_load - 20)         / (100 - 20)
    f = expected_solar_output      / 200.0
    g = battery_discharge_plan     / 100.0

    # ------------------------------------------------------------------
    # 4.  Compute mean response using normalised values
    # ------------------------------------------------------------------
    mean_response = (
        80
        + 105 * a
        + 95  * b
        + 45  * c
        + 110 * d
        + 75  * e
        - 100 * f
        - 55  * g
        + 35  * working_day
        + 90  * c * d
        + 35  * a * b
    )

    # ------------------------------------------------------------------
    # 5.  Add independent Gaussian noise and apply floor
    # ------------------------------------------------------------------
    noise = rng.normal(0, 18, n_records)
    peak_net_demand_kw = np.maximum(10.0, mean_response + noise)

    # ------------------------------------------------------------------
    # 6.  Assemble DataFrame
    # ------------------------------------------------------------------
    record_ids = [f"{version}_{i+1:04d}" for i in range(n_records)]

    df = pd.DataFrame({
        "record_id":               record_ids,
        "building_occupancy":      building_occupancy,
        "laboratory_utilization":  laboratory_utilization,
        "ambient_temperature":     ambient_temperature,
        "ac_utilization":          ac_utilization,
        "server_load":             server_load,
        "expected_solar_output":   expected_solar_output,
        "battery_discharge_plan":  battery_discharge_plan,
        "working_day":             working_day.astype(int),
        "peak_net_demand_kw":      np.round(peak_net_demand_kw, 4),
    })
    return df


def save_with_metadata(df: pd.DataFrame, version: str) -> dict:
    """Save CSV and generate a versioning metadata sidecar."""
    csv_path = RAW_DIR / f"dataset_{version}.csv"
    df.to_csv(csv_path, index=False)

    # Compute SHA-256 checksum
    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    meta = {
        "version":    version,
        "n_records":  len(df),
        "columns":    list(df.columns),
        "sha256":     sha256,
        "csv_path":   str(csv_path),
        "stats": {
            col: {
                "mean": float(df[col].mean()),
                "std":  float(df[col].std()),
                "min":  float(df[col].min()),
                "max":  float(df[col].max()),
            }
            for col in df.select_dtypes(include="number").columns
        },
    }

    meta_path = RAW_DIR / f"dataset_{version}_meta.json"
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[{version}] Saved {len(df)} records → {csv_path}")
    print(f"[{version}] SHA-256: {sha256}")
    print(f"[{version}] peak_net_demand_kw  "
          f"mean={df['peak_net_demand_kw'].mean():.2f}  "
          f"std={df['peak_net_demand_kw'].std():.2f}  "
          f"min={df['peak_net_demand_kw'].min():.2f}  "
          f"max={df['peak_net_demand_kw'].max():.2f}")
    return meta


def split_dataset(df: pd.DataFrame, version: str, seed: int = 21) -> dict:
    """
    Split into 60% train / 20% validation / 20% test using seed=21.
    Saves each split to data/processed/.
    """
    processed_dir = Path(__file__).parent.parent / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))

    n_train = int(0.6 * len(df))
    n_val   = int(0.2 * len(df))

    train_idx = idx[:n_train]
    val_idx   = idx[n_train:n_train + n_val]
    test_idx  = idx[n_train + n_val:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df   = df.iloc[val_idx].reset_index(drop=True)
    test_df  = df.iloc[test_idx].reset_index(drop=True)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = processed_dir / f"dataset_{version}_{split_name}.csv"
        split_df.to_csv(path, index=False)
        print(f"[{version}] {split_name:5s}: {len(split_df)} records → {path}")

    return {"train": train_df, "val": val_df, "test": test_df}


if __name__ == "__main__":
    print("=" * 60)
    print("Generating V1 (800 records, seed=42) ...")
    print("=" * 60)
    df_v1 = generate_dataset(800, seed=42, version="V1")
    save_with_metadata(df_v1, "V1")
    split_dataset(df_v1, "V1")

    print()
    print("=" * 60)
    print("Generating V2 (400 records, seed=43) ...")
    print("=" * 60)
    df_v2 = generate_dataset(400, seed=43, version="V2")
    save_with_metadata(df_v2, "V2")
    split_dataset(df_v2, "V2")

    print("\nDataset generation complete.")
