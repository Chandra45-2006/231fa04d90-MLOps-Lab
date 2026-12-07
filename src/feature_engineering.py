"""
Task 2: Feature Engineering and Feature Store
Derives useful features, compares feature sets, and saves a reusable
feature file so training and inference use identical transformations.
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_STORE_DIR = Path(__file__).parent.parent / "data" / "feature_store"
FEATURE_STORE_DIR.mkdir(parents=True, exist_ok=True)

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

# Physical-range boundaries (used for normalisation inside the transformer)
FEATURE_RANGES = {
    "building_occupancy":     (10,  100),
    "laboratory_utilization": (0,   100),
    "ambient_temperature":    (18,  46),
    "ac_utilization":         (0,   100),
    "server_load":            (20,  100),
    "expected_solar_output":  (0,   200),
    "battery_discharge_plan": (0,   100),
    "working_day":            (0,   1),
}


class MicrogridFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless transformer that creates derived features from the raw
    physical-unit inputs.  It is fitted on training data only (via the
    enclosing Pipeline), so training and inference transformations are
    guaranteed to be identical.

    Derived features added
    ----------------------
    1. thermal_ac_load   : normalised(ambient_temperature) × normalised(ac_utilization)
                           Interaction between hot weather and cooling demand –
                           the dominant non-linear driver of peak demand.

    2. net_generation    : expected_solar_output − battery_discharge_plan  (kW)
                           Combined on-site supply that offsets grid draw.

    3. occupancy_lab_load: normalised(building_occupancy) × normalised(laboratory_utilization)
                           Captures the joint occupancy-and-equipment effect.

    4. high_demand_flag  : 1 when both building_occupancy > 70 % and
                           ac_utilization > 70 %; captures extreme peak events.

    5. server_solar_ratio: server_load / (expected_solar_output + 1)
                           High server draw versus low solar → large net draw.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # --- normalised helpers (physical → 0-1) ---
        a = (df["building_occupancy"]     - 10)  / (100 - 10)
        b = df["laboratory_utilization"]         / 100.0
        c = (df["ambient_temperature"]    - 18)  / (46  - 18)
        d = df["ac_utilization"]                 / 100.0
        e = (df["server_load"]            - 20)  / (100 - 20)
        f = df["expected_solar_output"]          / 200.0
        g = df["battery_discharge_plan"]         / 100.0

        # 1. Thermal × AC interaction (mirrors 90·c·d term in the DGP)
        df["thermal_ac_load"] = c * d

        # 2. Net on-site generation offset
        df["net_generation"] = (
            df["expected_solar_output"] - df["battery_discharge_plan"]
        )

        # 3. Occupancy × lab utilisation interaction (mirrors 35·a·b term)
        df["occupancy_lab_load"] = a * b

        # 4. Extreme-peak binary flag
        df["high_demand_flag"] = (
            (df["building_occupancy"] > 70) & (df["ac_utilization"] > 70)
        ).astype(int)

        # 5. Server-to-solar ratio
        df["server_solar_ratio"] = (
            df["server_load"] / (df["expected_solar_output"] + 1.0)
        )

        return df

    def get_feature_names_out(self, input_features=None):
        derived = [
            "thermal_ac_load",
            "net_generation",
            "occupancy_lab_load",
            "high_demand_flag",
            "server_solar_ratio",
        ]
        base = list(input_features) if input_features is not None else RAW_FEATURES
        return base + derived


# ---------------------------------------------------------------------------
# Full feature set after engineering
# ---------------------------------------------------------------------------
ENGINEERED_FEATURES = RAW_FEATURES + [
    "thermal_ac_load",
    "net_generation",
    "occupancy_lab_load",
    "high_demand_flag",
    "server_solar_ratio",
]

# Alternative feature subsets for comparison experiments
FEATURE_SETS = {
    "raw_only":          RAW_FEATURES,
    "with_interactions": RAW_FEATURES + ["thermal_ac_load", "occupancy_lab_load"],
    "full_engineered":   ENGINEERED_FEATURES,
    "no_binary":         [f for f in ENGINEERED_FEATURES if f != "high_demand_flag"],
}


def build_preprocessing_pipeline() -> Pipeline:
    """
    Returns a scikit-learn Pipeline:
      1. MicrogridFeatureEngineer  – derives new features (stateless)
      2. StandardScaler            – fitted on training data only

    This single pipeline object is saved to the feature store and reused
    identically at inference time.
    """
    return Pipeline([
        ("feature_engineer", MicrogridFeatureEngineer()),
        ("scaler",           StandardScaler()),
    ])


def save_feature_store(pipeline: Pipeline, feature_names: list, metadata: dict = None):
    """Persist the fitted pipeline and feature catalogue to the feature store."""
    joblib.dump(pipeline, FEATURE_STORE_DIR / "preprocessing_pipeline.joblib")

    catalogue = {
        "raw_features":        RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "feature_sets":        FEATURE_SETS,
        "scaled_features":     feature_names,
        "metadata":            metadata or {},
    }
    with open(FEATURE_STORE_DIR / "feature_catalogue.json", "w") as fh:
        json.dump(catalogue, fh, indent=2)

    print(f"Feature store saved → {FEATURE_STORE_DIR}")
    print(f"  Pipeline:   preprocessing_pipeline.joblib")
    print(f"  Catalogue:  feature_catalogue.json")


def load_feature_store():
    """Load and return the fitted pipeline from the feature store."""
    path = FEATURE_STORE_DIR / "preprocessing_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature store not found at {path}. "
            "Run the training pipeline first."
        )
    return joblib.load(path)


def apply_features(df: pd.DataFrame, pipeline: Pipeline) -> np.ndarray:
    """
    Apply the fitted preprocessing pipeline to a DataFrame.
    record_id is excluded automatically.
    """
    X = df[RAW_FEATURES].copy()
    return pipeline.transform(X)


if __name__ == "__main__":
    # Quick smoke-test: create a tiny dummy frame and verify shapes
    rng = np.random.default_rng(0)
    n = 10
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

    fe = MicrogridFeatureEngineer()
    out = fe.fit_transform(dummy)
    print("Feature engineer output shape:", out.shape)
    print("Columns:", list(out.columns))

    pipe = build_preprocessing_pipeline()
    pipe.fit(dummy)
    X_scaled = pipe.transform(dummy)
    print("Scaled array shape:", X_scaled.shape)
    print("Feature engineering smoke-test passed.")
