"""
Unit and integration tests for the data pipeline and feature engineering.
Run with: pytest tests/test_pipeline.py -v
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from generate_data import generate_dataset
from feature_engineering import (
    MicrogridFeatureEngineer,
    build_preprocessing_pipeline,
    RAW_FEATURES,
    ENGINEERED_FEATURES,
)


# ---------------------------------------------------------------------------
# Dataset generation tests
# ---------------------------------------------------------------------------
class TestDatasetGeneration:
    def test_v1_shape(self):
        df = generate_dataset(800, seed=42, version="V1")
        assert df.shape == (800, 10), f"V1 shape mismatch: {df.shape}"

    def test_v2_shape(self):
        df = generate_dataset(400, seed=43, version="V2")
        assert df.shape == (400, 10), f"V2 shape mismatch: {df.shape}"

    def test_required_columns(self):
        df = generate_dataset(50, seed=42, version="V1")
        required = [
            "record_id", "building_occupancy", "laboratory_utilization",
            "ambient_temperature", "ac_utilization", "server_load",
            "expected_solar_output", "battery_discharge_plan",
            "working_day", "peak_net_demand_kw",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_physical_ranges_v1(self):
        df = generate_dataset(800, seed=42, version="V1")
        assert df["building_occupancy"].between(10, 100).all()
        assert df["laboratory_utilization"].between(0, 100).all()
        assert df["ambient_temperature"].between(18, 46).all()
        assert df["ac_utilization"].between(0, 100).all()
        assert df["server_load"].between(20, 100).all()
        assert df["expected_solar_output"].between(0, 200).all()
        assert df["battery_discharge_plan"].between(0, 100).all()
        assert df["working_day"].isin([0, 1]).all()

    def test_target_floor(self):
        """peak_net_demand_kw must always be ≥ 10 kW."""
        for version, seed, n in [("V1", 42, 800), ("V2", 43, 400)]:
            df = generate_dataset(n, seed=seed, version=version)
            assert (df["peak_net_demand_kw"] >= 10).all(), (
                f"{version}: some values below 10 kW"
            )

    def test_v2_higher_temperature(self):
        """V2 ambient_temperature should be stochastically higher than V1."""
        df_v1 = generate_dataset(800, seed=42, version="V1")
        df_v2 = generate_dataset(400, seed=43, version="V2")
        # With U(0.25,1) vs U(0,1) the mean should be higher in V2
        assert df_v2["ambient_temperature"].mean() > df_v1["ambient_temperature"].mean()

    def test_v2_lower_solar(self):
        """V2 expected_solar_output should be stochastically lower than V1."""
        df_v1 = generate_dataset(800, seed=42, version="V1")
        df_v2 = generate_dataset(400, seed=43, version="V2")
        assert df_v2["expected_solar_output"].mean() < df_v1["expected_solar_output"].mean()

    def test_reproducibility(self):
        """Same seed produces identical datasets."""
        df1 = generate_dataset(100, seed=42, version="V1")
        df2 = generate_dataset(100, seed=42, version="V1")
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = generate_dataset(100, seed=42, version="V1")
        df2 = generate_dataset(100, seed=99, version="V1")
        assert not df1["peak_net_demand_kw"].equals(df2["peak_net_demand_kw"])


# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------
class TestFeatureEngineering:
    @pytest.fixture
    def sample_df(self):
        rng = np.random.default_rng(7)
        n   = 50
        return pd.DataFrame({
            "building_occupancy":     rng.uniform(10, 100, n),
            "laboratory_utilization": rng.uniform(0,  100, n),
            "ambient_temperature":    rng.uniform(18, 46,  n),
            "ac_utilization":         rng.uniform(0,  100, n),
            "server_load":            rng.uniform(20, 100, n),
            "expected_solar_output":  rng.uniform(0,  200, n),
            "battery_discharge_plan": rng.uniform(0,  100, n),
            "working_day":            rng.integers(0, 2, n).astype(float),
        })

    def test_output_has_correct_columns(self, sample_df):
        fe  = MicrogridFeatureEngineer()
        out = fe.fit_transform(sample_df)
        derived = ["thermal_ac_load", "net_generation", "occupancy_lab_load",
                   "high_demand_flag", "server_solar_ratio"]
        for col in derived:
            assert col in out.columns, f"Missing derived feature: {col}"

    def test_total_column_count(self, sample_df):
        fe  = MicrogridFeatureEngineer()
        out = fe.fit_transform(sample_df)
        assert out.shape[1] == 13  # 8 raw + 5 derived

    def test_net_generation_values(self, sample_df):
        fe  = MicrogridFeatureEngineer()
        out = fe.fit_transform(sample_df)
        expected = sample_df["expected_solar_output"] - sample_df["battery_discharge_plan"]
        pd.testing.assert_series_equal(
            out["net_generation"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_high_demand_flag_binary(self, sample_df):
        fe  = MicrogridFeatureEngineer()
        out = fe.fit_transform(sample_df)
        assert out["high_demand_flag"].isin([0, 1]).all()

    def test_pipeline_scaled_shape(self, sample_df):
        pipe = build_preprocessing_pipeline()
        pipe.fit(sample_df)
        X = pipe.transform(sample_df)
        assert X.shape == (len(sample_df), 13)

    def test_pipeline_fitted_only_on_train(self, sample_df):
        """Scaler parameters must come only from fitting on train data."""
        train = sample_df.iloc[:40]
        test  = sample_df.iloc[40:]

        pipe = build_preprocessing_pipeline()
        pipe.fit(train)

        # Applying to test must not raise
        X_test = pipe.transform(test)
        assert X_test.shape == (len(test), 13)

    def test_thermal_ac_load_range(self, sample_df):
        """thermal_ac_load = norm_c × norm_d, so must be in [0, 1]."""
        fe  = MicrogridFeatureEngineer()
        out = fe.fit_transform(sample_df)
        assert (out["thermal_ac_load"] >= 0).all()
        assert (out["thermal_ac_load"] <= 1).all()


# ---------------------------------------------------------------------------
# Prediction script tests (predict.py)
# ---------------------------------------------------------------------------
class TestPredictScript:
    def test_validate_inputs_valid(self):
        """validate_inputs should not raise for valid data."""
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from predict import validate_inputs

        rng = np.random.default_rng(42)
        df  = pd.DataFrame({
            "building_occupancy":     rng.uniform(10, 100, 10),
            "laboratory_utilization": rng.uniform(0,  100, 10),
            "ambient_temperature":    rng.uniform(18, 46,  10),
            "ac_utilization":         rng.uniform(0,  100, 10),
            "server_load":            rng.uniform(20, 100, 10),
            "expected_solar_output":  rng.uniform(0,  200, 10),
            "battery_discharge_plan": rng.uniform(0,  100, 10),
            "working_day":            pd.Series([0, 1] * 5),
        })
        validate_inputs(df)   # must not raise

    def test_validate_inputs_invalid_utilization(self):
        """ac_utilization > 100 must raise ValueError."""
        from predict import validate_inputs

        df = pd.DataFrame({
            "building_occupancy":     [75.0],
            "laboratory_utilization": [60.0],
            "ambient_temperature":    [30.0],
            "ac_utilization":         [150.0],   # invalid
            "server_load":            [65.0],
            "expected_solar_output":  [90.0],
            "battery_discharge_plan": [20.0],
            "working_day":            [1],
        })
        with pytest.raises(ValueError, match="ac_utilization"):
            validate_inputs(df)

    def test_validate_inputs_invalid_battery(self):
        """Negative battery_discharge_plan must raise ValueError."""
        from predict import validate_inputs

        df = pd.DataFrame({
            "building_occupancy":     [75.0],
            "laboratory_utilization": [60.0],
            "ambient_temperature":    [30.0],
            "ac_utilization":         [80.0],
            "server_load":            [65.0],
            "expected_solar_output":  [90.0],
            "battery_discharge_plan": [-5.0],    # invalid
            "working_day":            [1],
        })
        with pytest.raises(ValueError, match="battery_discharge_plan"):
            validate_inputs(df)
