"""
Task 5: predict.py – CLI batch prediction script
Usage:
    python predict.py --input <input_csv> --output <output_csv>

The input CSV must contain the eight feature columns (record_id is optional).
The output CSV contains record_id and prediction columns.

The final model is frozen at submission time; this script loads from models/.
"""

import argparse
import sys
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

# Ensure src is on the path so the pipeline's pickled transformer can be unpickled
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

RAW_FEATURES = [
    "building_occupancy",
    "laboratory_utilization",
    "ambient_temperature",
    "ac_utilization",
    "server_load",
    "expected_solar_output",
    "battery_discharge_plan",
    "working_day",
]


def validate_inputs(df: pd.DataFrame):
    """Raise ValueError for any invalid input rows, reporting all violations."""
    errors = []

    checks = [
        ("building_occupancy",     lambda x: (x >= 10)  & (x <= 100),  "must be in [10, 100]"),
        ("laboratory_utilization", lambda x: (x >= 0)   & (x <= 100),  "must be in [0, 100]"),
        ("ambient_temperature",    lambda x: (x >= 18)  & (x <= 46),   "must be in [18, 46]"),
        ("ac_utilization",         lambda x: (x >= 0)   & (x <= 100),  "must be in [0, 100]"),
        ("server_load",            lambda x: (x >= 20)  & (x <= 100),  "must be in [20, 100]"),
        ("expected_solar_output",  lambda x: (x >= 0)   & (x <= 200),  "must be in [0, 200]"),
        ("battery_discharge_plan", lambda x: x >= 0,                   "must be >= 0 (no negative discharge)"),
        ("working_day",            lambda x: x.isin([0, 1]),            "must be 0 or 1"),
    ]

    for col, rule, msg in checks:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
            continue
        bad = ~rule(df[col])
        if bad.any():
            bad_ids = df.index[bad].tolist()[:5]
            errors.append(f"Column '{col}' {msg} (first bad rows: {bad_ids})")

    if errors:
        raise ValueError("Input validation failed:\n" + "\n".join(f"  - {e}" for e in errors))


def load_artefacts():
    prep_path  = MODELS_DIR / "preprocessing_pipeline.joblib"
    model_path = MODELS_DIR / "final_model.joblib"

    missing = [p for p in [prep_path, model_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artefacts: {missing}\n"
            "Run the training pipeline first (python src/pipeline.py)."
        )

    preprocessing = joblib.load(prep_path)
    model         = joblib.load(model_path)
    return preprocessing, model


def run_predictions(input_path: str, output_path: str):
    print(f"Loading input  : {input_path}")
    df = pd.read_csv(input_path)

    # Keep record_id if present
    if "record_id" in df.columns:
        record_ids = df["record_id"].astype(str).tolist()
    else:
        record_ids = [f"row_{i+1}" for i in range(len(df))]

    # Validate
    validate_inputs(df)

    # Load artefacts
    preprocessing, model = load_artefacts()

    # Transform and predict
    X     = preprocessing.transform(df[RAW_FEATURES])
    preds = model.predict(X)
    preds = np.maximum(10.0, preds)   # floor consistent with DGP

    # Build output
    out_df = pd.DataFrame({
        "record_id":  record_ids,
        "prediction": np.round(preds, 4),
    })

    out_df.to_csv(output_path, index=False)
    print(f"Predictions saved: {output_path}  ({len(out_df)} records)")
    print(f"  mean={preds.mean():.2f}  std={preds.std():.2f}  "
          f"min={preds.min():.2f}  max={preds.max():.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="Microgrid peak demand batch predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --input data/raw/dataset_V1.csv --output predictions_V1.csv
  python predict.py --input data/raw/dataset_V2.csv --output predictions_V2.csv
        """,
    )
    parser.add_argument("--input",  required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    try:
        run_predictions(args.input, args.output)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
