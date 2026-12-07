# Microgrid Peak Demand Forecasting – MLOps Solution

> **Task**: Forecast the next hour's maximum net electrical demand (kW) for a university campus microgrid supplying teaching blocks, laboratories, hostels and computing facilities.

---

## Repository Structure

```
microgrid_mlops/
├── src/
│   ├── generate_data.py        # Task 1 – dataset generation & versioning
│   ├── feature_engineering.py  # Task 2 – feature store & derived features
│   ├── train.py                # Task 3 – model training, tuning, MLflow
│   ├── pipeline.py             # Task 4 – Prefect workflow automation
│   ├── api.py                  # Task 4 – FastAPI model serving
│   └── demo_api_client.py      # Task 4 – API demo (2 valid + 1 invalid)
├── tests/
│   ├── test_pipeline.py        # 19 unit/integration tests
│   └── test_api.py             # 7 API tests (valid + invalid inputs)
├── data/
│   ├── raw/                    # dataset_V1.csv, dataset_V2.csv + metadata
│   ├── processed/              # train/val/test splits for V1 and V2
│   └── feature_store/          # fitted preprocessing pipeline + catalogue
├── models/                     # final_model.joblib, preprocessing_pipeline.joblib
├── mlruns/                     # MLflow experiment tracking database
├── .github/workflows/ci.yml    # GitHub Actions CI/CD
├── predict.py                  # CLI batch predictor (Task 5)
├── requirements.txt
├── requirements_frozen.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate datasets
python src/generate_data.py

# 3. Run the full pipeline (data → features → train → evaluate)
python src/pipeline.py

# 4. Run all tests
pytest tests/ -v

# 5. Demo API (no server needed)
python src/demo_api_client.py --no-server

# 6. Batch predictions
python predict.py --input data/raw/dataset_V1.csv --output predictions_V1.csv

# 7. Serve the API
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## Task 1 – Dataset Creation and Versioning

### Generation

| Version | Records | Seed | Conditions |
|---------|---------|------|-----------|
| V1 | 800 | 42 | Normal operation: all features ~ U(0,1) mapped to physical ranges |
| V2 | 400 | 43 | Summer examinations: higher occupancy, temperature, AC; weaker solar |

V2 overrides: `building_occupancy` ~ U(0.25,1), `ambient_temperature` ~ U(0.25,1),
`ac_utilization` ~ U(0.25,1), `expected_solar_output` ~ U(0,0.75).

### Feature physical ranges

| Column | Range | Type |
|--------|-------|------|
| building_occupancy | 10–100 % | float (rounded) |
| laboratory_utilization | 0–100 % | float (rounded) |
| ambient_temperature | 18–46 °C | float |
| ac_utilization | 0–100 % | float (rounded) |
| server_load | 20–100 % | float (rounded) |
| expected_solar_output | 0–200 kW | float |
| battery_discharge_plan | 0–100 kW | float |
| working_day | 0 or 1 | int |

### Response function (normalised inputs a–h)

```
mean = 80 + 105a + 95b + 45c + 110d + 75e - 100f - 55g + 35h + 90cd + 35ab
peak_net_demand_kw = max(10, mean + N(0, 18²))
```

### Dataset statistics

| Version | mean (kW) | std | min | max |
|---------|-----------|-----|-----|-----|
| V1 | 270.33 | 86.01 | 40.42 | 515.64 |
| V2 | 330.49 | 73.79 | 129.00 | 549.38 |

Splits (seed=21): 60% train / 20% val / 20% test – each stored in `data/processed/`.

SHA-256 checksums are saved in `data/raw/dataset_V*_meta.json` for data versioning.

---

## Task 2 – Feature Engineering and Feature Store

Five derived features are added by `MicrogridFeatureEngineer` (a scikit-learn
`TransformerMixin`):

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `thermal_ac_load` | norm_c × norm_d | Interaction term matching the 90·c·d DGP term |
| `net_generation` | solar_output − battery_discharge | Combined on-site supply offset |
| `occupancy_lab_load` | norm_a × norm_b | Joint occupancy–equipment interaction (35·a·b) |
| `high_demand_flag` | 1 if occupancy>70% AND ac>70% | Binary peak indicator |
| `server_solar_ratio` | server_load / (solar+1) | High server draw versus low solar → large net draw |

The full preprocessing pipeline (feature engineering + StandardScaler) is fitted
**only on training data** and saved to `data/feature_store/preprocessing_pipeline.joblib`.
Identical transformations are applied at inference time by loading this artefact.

Four alternative feature sets were compared; `full_engineered` (all 13 features)
produced the best validation RMSE.

---

## Task 3 – Model Development and Performance Optimization

### Candidates trained

| Model | Val RMSE | Val MAE | Val R² |
|-------|----------|---------|--------|
| Ridge_baseline (α=1) | 17.050 | 13.591 | 0.9600 |
| RandomForest (n=200) | 33.663 | 27.173 | 0.8441 |
| GradientBoosting | 26.874 | 21.350 | 0.9006 |
| XGBoost | 26.706 | 21.341 | 0.9019 |
| XGBoost_tuned (GridSearchCV) | 25.424 | 20.423 | 0.9111 |
| **Ridge_tuned (α=0.001)** | **17.050** | **13.591** | **0.9600** |

Ridge wins because the DGP is primarily linear. It was selected using
**validation RMSE only** (locked test set never used for selection).

### Test-set results

| Split | Model | RMSE | MAE | R² |
|-------|-------|------|-----|-----|
| V1 test | Ridge_tuned | 19.453 | 15.095 | 0.9461 |
| V2 test | Ridge_tuned | 19.627 | 15.927 | 0.9376 |
| Pooled test | Ridge_tuned | 19.511 | 15.372 | 0.9518 |
| V1 test | Ridge_baseline | 19.453 | 15.095 | 0.9461 |
| V2 test | Ridge_baseline | 19.627 | 15.927 | 0.9376 |
| Pooled test | Ridge_baseline | 19.511 | 15.372 | 0.9518 |

All runs tracked in MLflow (`mlruns/mlflow.db`). Best model registered as
`microgrid_peak_demand_model` in the MLflow Model Registry.

---

## Task 4 – Workflow Automation, CI/CD and Model Serving

### Prefect Pipeline (`src/pipeline.py`)

Five tasks executed sequentially:
1. `generate_datasets` – V1 + V2, splits
2. `validate_features` – feature engineering smoke-test
3. `train_models` – all candidates, tuning, MLflow logging
4. `evaluate_test_set` – locked test-set metrics
5. `validate_artefacts` – verify saved `.joblib` files load correctly

### GitHub Actions (`ci.yml`)

The workflow:
1. Installs dependencies
2. Generates datasets
3. Runs `pytest tests/test_pipeline.py` (19 tests)
4. Trains the model
5. Runs `pytest tests/test_api.py` (7 tests, includes valid + invalid requests)
6. Tests `predict.py` with **valid** input (asserts output CSV shape)
7. Tests `predict.py` with **invalid** input (asserts non-zero exit code)

### FastAPI endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns model name and status |
| `/predict` | POST | Single record → peak demand kW |
| `/predict/batch` | POST | Up to 1000 records |

Validation rules enforced by Pydantic:
- All utilization fields ≤ 100%
- `battery_discharge_plan` ≥ 0

### API Demo output

```
1. GET /health → 200  {"status": "ok", "model_name": "Ridge_tuned"}
2. POST /predict (high-demand workday) → 200  predicted=567.70 kW
3. POST /predict (low-demand weekend)  → 200  predicted=10.00 kW
4. POST /predict (ac=150%, battery=-10) → 422  Unprocessable Entity
```

---

## Task 5 – predict.py

```bash
python predict.py --input <input.csv> --output <output.csv>
```

- Input: CSV with the 8 feature columns (record_id optional)
- Output: CSV with `record_id` and `prediction` (kW) columns
- Validates all inputs; exits with code 1 on invalid data
- Loads the frozen model from `models/`

---

## Running Tests

```bash
pytest tests/ -v
# 26 passed: 19 pipeline + 7 API
```

---

## MLflow Evidence

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
# opens at http://127.0.0.1:5000
```
