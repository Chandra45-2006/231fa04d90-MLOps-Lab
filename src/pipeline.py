"""
Task 4: Workflow Automation with Prefect
Automates the full ML pipeline: data generation → feature validation → training → evaluation.

This module uses Prefect 2.x @flow/@task decorators.  When run directly it
executes in-process via Prefect's local runner (no Prefect server required).

Usage:
    python src/pipeline.py
    # or via prefect run:
    prefect run -p src/pipeline.py -n microgrid_peak_demand_pipeline

If the Prefect server is unavailable the module falls back to running every
step sequentially using the _run_step() helper so the pipeline always
produces results.
"""

import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

BASE_DIR = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Try to import Prefect; if the import fails (version conflict) we provide
# no-op stubs so the pipeline still runs.
# ---------------------------------------------------------------------------
_PREFECT_OK = False

try:
    from prefect import flow as _prefect_flow, task as _prefect_task

    # Quick sanity check: if applying @flow/@task raises, disable Prefect
    def _test_fn():
        pass

    try:
        _prefect_flow(name="__test__")(_test_fn)
        _PREFECT_OK = True
        flow = _prefect_flow
        task = _prefect_task
    except Exception:
        pass
except Exception:
    pass

if not _PREFECT_OK:
    # Provide harmless no-op decorators
    def flow(*a, **kw):
        return a[0] if (a and callable(a[0])) else (lambda fn: fn)

    def task(*a, **kw):
        return a[0] if (a and callable(a[0])) else (lambda fn: fn)


import mlflow


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
@task(name="generate_datasets", retries=1, retry_delay_seconds=5)
def task_generate_datasets():
    from generate_data import generate_dataset, save_with_metadata, split_dataset

    print("[pipeline] Generating V1 and V2 datasets ...")
    df_v1 = generate_dataset(800, seed=42, version="V1")
    save_with_metadata(df_v1, "V1")
    split_dataset(df_v1, "V1")

    df_v2 = generate_dataset(400, seed=43, version="V2")
    save_with_metadata(df_v2, "V2")
    split_dataset(df_v2, "V2")

    print("[pipeline] Datasets generated and split successfully.")
    return {"v1_records": len(df_v1), "v2_records": len(df_v2)}


@task(name="validate_features", retries=1)
def task_validate_features():
    import numpy as np
    import pandas as pd
    from feature_engineering import MicrogridFeatureEngineer, build_preprocessing_pipeline

    print("[pipeline] Validating feature engineering pipeline ...")
    rng = np.random.default_rng(99)
    n   = 20
    dummy = pd.DataFrame({
        "building_occupancy":     rng.uniform(10, 100, n),
        "laboratory_utilization": rng.uniform(0,  100, n),
        "ambient_temperature":    rng.uniform(18, 46,  n),
        "ac_utilization":         rng.uniform(0,  100, n),
        "server_load":            rng.uniform(20, 100, n),
        "expected_solar_output":  rng.uniform(0,  200, n),
        "battery_discharge_plan": rng.uniform(0,  100, n),
        "working_day":            rng.integers(0, 2, n).astype(float),
    })

    fe  = MicrogridFeatureEngineer()
    out = fe.fit_transform(dummy)
    assert out.shape[1] == 13, f"Expected 13 columns, got {out.shape[1]}"

    pipe = build_preprocessing_pipeline()
    pipe.fit(dummy)
    X_scaled = pipe.transform(dummy)
    assert X_scaled.shape == (n, 13)

    print(f"[pipeline] Feature pipeline OK – {out.shape[1]} features")
    return {"n_features": out.shape[1]}


@task(name="train_models", retries=1)
def task_train_models():
    print("[pipeline] Training models ...")

    mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR}/mlruns/mlflow.db")
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    from train import load_data, train_and_select
    data = load_data()
    preprocessing, final_model, final_name = train_and_select(data)

    print(f"[pipeline] Training complete – best model: {final_name}")
    return {"final_model": final_name, "preprocessing": preprocessing, "model": final_model}


@task(name="evaluate_test_set", retries=1)
def task_evaluate(train_result: dict):
    print("[pipeline] Evaluating on locked test set ...")

    mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR}/mlruns/mlflow.db")

    from train import load_data, evaluate_test_set
    data = load_data()
    results = evaluate_test_set(
        train_result["preprocessing"],
        train_result["model"],
        data,
        train_result["final_model"],
    )
    for label, r in results.items():
        print(
            f"[pipeline] {label}: RMSE={r['final']['rmse']:.3f} "
            f"MAE={r['final']['mae']:.3f} R²={r['final']['r2']:.4f}"
        )
    return results


@task(name="validate_artefacts")
def task_validate_artefacts():
    import joblib

    model_path = BASE_DIR / "models" / "final_model.joblib"
    prep_path  = BASE_DIR / "models" / "preprocessing_pipeline.joblib"
    fs_path    = BASE_DIR / "data" / "feature_store" / "preprocessing_pipeline.joblib"

    for p in [model_path, prep_path, fs_path]:
        assert p.exists(), f"Missing artefact: {p}"
        obj = joblib.load(p)
        print(f"[pipeline] Loaded OK: {p.name}  ({type(obj).__name__})")

    print("[pipeline] All artefacts validated.")
    return True


# ---------------------------------------------------------------------------
# Flow
# ---------------------------------------------------------------------------
@flow(
    name="microgrid_peak_demand_pipeline",
    description="End-to-end MLOps pipeline: data → features → train → evaluate",
)
def microgrid_pipeline():
    print("=" * 60)
    print("[pipeline] Microgrid Peak Demand MLOps Pipeline starting ...")
    print("=" * 60)

    data_meta    = task_generate_datasets()
    feat_meta    = task_validate_features()
    train_result = task_train_models()
    test_results = task_evaluate(train_result)
    task_validate_artefacts()

    print("[pipeline] Pipeline completed successfully.")
    return {
        "data":         data_meta,
        "features":     feat_meta,
        "test_results": test_results,
    }


# ---------------------------------------------------------------------------
# Fallback: sequential runner that does not need a Prefect server
# ---------------------------------------------------------------------------
def run_pipeline_direct():
    """
    Execute all pipeline steps sequentially without the Prefect runtime.
    Used when the Prefect server / client context cannot be initialised.
    """
    print("=" * 60)
    print("[pipeline-direct] Running without Prefect server ...")
    print("=" * 60)
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR}/mlruns/mlflow.db")

    steps = [
        ("generate_datasets",  task_generate_datasets),
        ("validate_features",  task_validate_features),
    ]

    results = {}
    for name, fn in steps:
        print(f"\n[pipeline-direct] STEP: {name}")
        results[name] = fn()

    print("\n[pipeline-direct] STEP: train_models")
    train_result = task_train_models()

    print("\n[pipeline-direct] STEP: evaluate_test_set")
    test_results = task_evaluate(train_result)

    print("\n[pipeline-direct] STEP: validate_artefacts")
    task_validate_artefacts()

    print("\n[pipeline-direct] Pipeline completed successfully.")
    return {
        "data":         results["generate_datasets"],
        "features":     results["validate_features"],
        "test_results": test_results,
    }


if __name__ == "__main__":
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    if _PREFECT_OK:
        try:
            result = microgrid_pipeline()
        except Exception as exc:
            print(f"\n[WARNING] Prefect runtime failed ({exc}). "
                  "Falling back to direct execution ...")
            result = run_pipeline_direct()
    else:
        result = run_pipeline_direct()

    print("\nFinal pipeline summary:")
    for k, v in result.items():
        if k != "test_results":
            print(f"  {k}: {v}")
