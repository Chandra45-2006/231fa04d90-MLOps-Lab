"""
Task 3: Model Development and Performance Optimization
Trains Ridge Regression, Random Forest, Gradient Boosting, and XGBoost.
Tunes the best candidate, tracks all runs in MLflow, selects and registers
the best model, then evaluates on the locked test set.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------------------------
# Trust all sklearn / xgboost / numpy types when logging to MLflow
# (models are created locally so this is safe)
# ---------------------------------------------------------------------------
_SKOPS_TRUSTED = [
    "sklearn.tree._tree.Tree",
    "sklearn.tree._classes.DecisionTreeRegressor",
    "sklearn.ensemble._forest.RandomForestRegressor",
    "sklearn.ensemble._gb.GradientBoostingRegressor",
    "sklearn.linear_model._ridge.Ridge",
    "sklearn.preprocessing._data.StandardScaler",
    "sklearn.pipeline.Pipeline",
    "numpy.ndarray",
    "numpy.dtype",
    "builtins.float",
    "builtins.int",
    "builtins.str",
    "builtins.bool",
    "builtins.NoneType",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBRegressor",
]


def _log_model_safe(model, artifact_path, registered_model_name=None):
    """Wrapper around mlflow.sklearn.log_model that passes trusted types."""
    kwargs = dict(artifact_path=artifact_path, skops_trusted_types=_SKOPS_TRUSTED)
    if registered_model_name:
        kwargs["registered_model_name"] = registered_model_name
    mlflow.sklearn.log_model(model, **kwargs)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR          = Path(__file__).parent.parent
PROCESSED_DIR     = BASE_DIR / "data" / "processed"
FEATURE_STORE_DIR = BASE_DIR / "data" / "feature_store"
MODELS_DIR        = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering import (
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_SETS,
    build_preprocessing_pipeline,
    save_feature_store,
)

TARGET = "peak_net_demand_kw"
MLFLOW_EXPERIMENT = "microgrid_peak_demand"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_split(version: str, split: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"dataset_{version}_{split}.csv"
    return pd.read_csv(path)


def compute_metrics(y_true, y_pred) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def print_metrics(label: str, metrics: dict):
    print(f"  {label:30s}  RMSE={metrics['rmse']:7.3f}  "
          f"MAE={metrics['mae']:7.3f}  R²={metrics['r2']:.4f}")


# ---------------------------------------------------------------------------
# 1. Load and pool data
# ---------------------------------------------------------------------------
def load_data():
    # V1
    v1_train = load_split("V1", "train")
    v1_val   = load_split("V1", "val")
    v1_test  = load_split("V1", "test")

    # V2
    v2_train = load_split("V2", "train")
    v2_val   = load_split("V2", "val")
    v2_test  = load_split("V2", "test")

    # Pooled (for multi-condition robustness)
    pool_train = pd.concat([v1_train, v2_train], ignore_index=True)
    pool_val   = pd.concat([v1_val,   v2_val],   ignore_index=True)
    pool_test  = pd.concat([v1_test,  v2_test],  ignore_index=True)

    return {
        "v1":   {"train": v1_train,   "val": v1_val,   "test": v1_test},
        "v2":   {"train": v2_train,   "val": v2_val,   "test": v2_test},
        "pool": {"train": pool_train, "val": pool_val, "test": pool_test},
    }


# ---------------------------------------------------------------------------
# 2. Fit preprocessing on POOLED training data
# ---------------------------------------------------------------------------
def fit_preprocessing(train_df: pd.DataFrame) -> object:
    pipeline = build_preprocessing_pipeline()
    pipeline.fit(train_df[RAW_FEATURES])
    return pipeline


# ---------------------------------------------------------------------------
# 3. Transform splits
# ---------------------------------------------------------------------------
def transform(df: pd.DataFrame, pipeline) -> np.ndarray:
    return pipeline.transform(df[RAW_FEATURES])


# ---------------------------------------------------------------------------
# 4. Candidate models
# ---------------------------------------------------------------------------
def get_candidates():
    return {
        "Ridge_baseline": Ridge(alpha=1.0),
        "RandomForest":   RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42,
        ),
    }


# ---------------------------------------------------------------------------
# 5. Try importing XGBoost (optional but preferred)
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False
    print("XGBoost not installed – will use GradientBoosting as the tuned candidate.")


# ---------------------------------------------------------------------------
# 6. Main training routine
# ---------------------------------------------------------------------------
def train_and_select(data: dict):
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    pool_train = data["pool"]["train"]
    pool_val   = data["pool"]["val"]

    # Fit preprocessing on pooled training data only
    preprocessing = fit_preprocessing(pool_train)

    X_train = transform(pool_train, preprocessing)
    y_train = pool_train[TARGET].values
    X_val   = transform(pool_val,   preprocessing)
    y_val   = pool_val[TARGET].values

    candidates = get_candidates()

    if _HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0,
        )

    val_results = {}

    print("\n" + "=" * 65)
    print("STEP 1 – Initial training of all candidates on pooled data")
    print("=" * 65)

    for name, model in candidates.items():
        with mlflow.start_run(run_name=f"{name}_initial"):
            model.fit(X_train, y_train)
            preds_val = model.predict(X_val)
            m = compute_metrics(y_val, preds_val)
            val_results[name] = m

            mlflow.log_params({"model": name, "data_version": "pooled_V1_V2"})
            if hasattr(model, "get_params"):
                mlflow.log_params(
                    {k: v for k, v in model.get_params().items()
                     if isinstance(v, (int, float, str, bool))}
                )
            mlflow.log_metrics(m)
            _log_model_safe(model, artifact_path="model")

        print_metrics(name, m)

    # Identify the best non-baseline model for hyperparameter tuning
    non_ridge = {k: v for k, v in val_results.items() if k != "Ridge_baseline"}
    best_name = min(non_ridge, key=lambda k: non_ridge[k]["rmse"])
    print(f"\nBest initial candidate (non-Ridge): {best_name}  "
          f"RMSE={val_results[best_name]['rmse']:.3f}")

    # ------------------------------------------------------------------
    # 7. Hyperparameter tuning of the best candidate
    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print(f"STEP 2 – Tuning {best_name}")
    print("=" * 65)

    if best_name == "GradientBoosting" or best_name == "XGBoost":
        if best_name == "GradientBoosting":
            param_grid = {
                "n_estimators":  [200, 300, 400],
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth":     [4, 5, 6],
            }
            tuning_model = GradientBoostingRegressor(subsample=0.8, random_state=42)
        else:
            param_grid = {
                "n_estimators":  [300, 400, 500],
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth":     [5, 6, 7],
            }
            tuning_model = XGBRegressor(
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, n_jobs=-1, verbosity=0,
            )
    elif best_name == "RandomForest":
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth":    [None, 10, 20],
            "min_samples_split": [2, 5],
        }
        tuning_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    else:
        param_grid   = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
        tuning_model = Ridge()

    gs = GridSearchCV(
        tuning_model,
        param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_train, y_train)

    tuned_model = gs.best_estimator_
    preds_tuned = tuned_model.predict(X_val)
    m_tuned     = compute_metrics(y_val, preds_tuned)

    print(f"  Best params: {gs.best_params_}")
    print_metrics(f"{best_name}_tuned", m_tuned)

    with mlflow.start_run(run_name=f"{best_name}_tuned"):
        mlflow.log_params({"model": f"{best_name}_tuned", "data_version": "pooled_V1_V2"})
        mlflow.log_params(gs.best_params_)
        mlflow.log_metrics(m_tuned)
        _log_model_safe(tuned_model, artifact_path="model")

    # ------------------------------------------------------------------
    # 8. Also tune Ridge for a fair baseline comparison
    # ------------------------------------------------------------------
    print("\nTuning Ridge baseline ...")
    ridge_gs = GridSearchCV(
        Ridge(),
        {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    ridge_gs.fit(X_train, y_train)
    ridge_tuned   = ridge_gs.best_estimator_
    preds_ridge   = ridge_tuned.predict(X_val)
    m_ridge_tuned = compute_metrics(y_val, preds_ridge)
    print_metrics("Ridge_tuned", m_ridge_tuned)

    with mlflow.start_run(run_name="Ridge_tuned"):
        mlflow.log_params({"model": "Ridge_tuned", "data_version": "pooled_V1_V2"})
        mlflow.log_params(ridge_gs.best_params_)
        mlflow.log_metrics(m_ridge_tuned)
        _log_model_safe(ridge_tuned, artifact_path="model")

    # ------------------------------------------------------------------
    # 9. Select the final model using VALIDATION RMSE only
    # ------------------------------------------------------------------
    all_tuned = {
        "Ridge_tuned":          (ridge_tuned,  m_ridge_tuned),
        f"{best_name}_tuned":   (tuned_model,  m_tuned),
    }
    # Also add the untuned candidates
    for n, mdl in candidates.items():
        all_tuned[n] = (mdl, val_results[n])

    final_name, (final_model, final_m) = min(
        all_tuned.items(), key=lambda x: x[1][1]["rmse"]
    )
    print(f"\n→ SELECTED MODEL: {final_name}  val_RMSE={final_m['rmse']:.3f}")

    # ------------------------------------------------------------------
    # 10. Save preprocessing + model to feature store / models
    # ------------------------------------------------------------------
    save_feature_store(
        preprocessing,
        feature_names=ENGINEERED_FEATURES,
        metadata={"fitted_on": "pooled_V1_V2_train"},
    )

    model_path = MODELS_DIR / "final_model.joblib"
    joblib.dump(final_model, model_path)
    prep_path  = MODELS_DIR / "preprocessing_pipeline.joblib"
    joblib.dump(preprocessing, prep_path)
    print(f"Model saved → {model_path}")
    print(f"Pipeline saved → {prep_path}")

    # Save model metadata
    model_meta = {
        "model_name":   final_name,
        "val_metrics":  final_m,
        "feature_set":  ENGINEERED_FEATURES,
        "target":       TARGET,
    }
    with open(MODELS_DIR / "model_meta.json", "w") as fh:
        json.dump(model_meta, fh, indent=2)

    # ------------------------------------------------------------------
    # 11. Register best model in MLflow Model Registry
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name="FINAL_registered_model"):
        mlflow.log_params({"model": final_name, "data_version": "pooled_V1_V2"})
        mlflow.log_metrics(final_m)
        _log_model_safe(
            final_model,
            artifact_path="model",
            registered_model_name="microgrid_peak_demand_model",
        )
    print("Model registered in MLflow Model Registry as 'microgrid_peak_demand_model'")

    return preprocessing, final_model, final_name


# ---------------------------------------------------------------------------
# 12. Test-set evaluation (locked test set only after model selection)
# ---------------------------------------------------------------------------
def evaluate_test_set(preprocessing, final_model, data: dict, final_name: str):
    print("\n" + "=" * 65)
    print("STEP 3 – Locked test-set evaluation")
    print("=" * 65)

    # Ridge baseline for comparison
    pool_train  = data["pool"]["train"]
    X_train_all = transform(pool_train, preprocessing)
    y_train_all = pool_train[TARGET].values
    ridge_base  = Ridge(alpha=1.0)
    ridge_base.fit(X_train_all, y_train_all)

    results = {}

    for label, version_key in [("V1 test", "v1"), ("V2 test", "v2"), ("Pooled test", "pool")]:
        test_df  = data[version_key]["test"]
        X_test   = transform(test_df, preprocessing)
        y_test   = test_df[TARGET].values

        m_final  = compute_metrics(y_test, final_model.predict(X_test))
        m_ridge  = compute_metrics(y_test, ridge_base.predict(X_test))

        results[label] = {"final": m_final, "ridge_baseline": m_ridge}

        print(f"\n  {label}")
        print_metrics(f"  {final_name}", m_final)
        print_metrics("  Ridge_baseline (alpha=1)", m_ridge)

    # Save test results
    with open(MODELS_DIR / "test_results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    with mlflow.start_run(run_name="test_set_evaluation"):
        for label, r in results.items():
            prefix = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
            mlflow.log_metrics({f"{prefix}_rmse": r["final"]["rmse"],
                                 f"{prefix}_mae":  r["final"]["mae"],
                                 f"{prefix}_r2":   r["final"]["r2"]})
    print(f"\nTest results saved → {MODELS_DIR}/test_results.json")
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR}/mlruns/mlflow.db")
    data = load_data()
    preprocessing, final_model, final_name = train_and_select(data)
    evaluate_test_set(preprocessing, final_model, data, final_name)
    print("\nTraining pipeline complete.")
