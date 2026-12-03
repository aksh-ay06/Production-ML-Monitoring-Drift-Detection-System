# ML monitoring and drift detection

[![CI](https://github.com/aksh-ay06/Production-ML-Monitoring-Drift-Detection-System/workflows/CI/badge.svg)](https://github.com/aksh-ay06/Production-ML-Monitoring-Drift-Detection-System/actions)

A fare-prediction model and the system around it. It is trained with PySpark, served with FastAPI from the MLflow registry, and monitored for input drift with PSI. When drift is detected a new model is trained, and it replaces the current one only if it is better.

## Data and model

The data is NYC TLC yellow taxi trips from January and February 2023 ([source](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)), about 500K rows after sampling and filtering. PySpark reads the raw Parquet files, adds time features, maps location IDs to boroughs and removes outliers.

The model is a PySpark `GBTRegressor` that predicts `fare_amount` ($2.50 to $200) from 12 features: `trip_distance`, `passenger_count`, `pickup_hour`, `pickup_day_of_week`, `pickup_month`, `trip_duration_minutes`, `is_weekend`, `is_rush_hour`, `RatecodeID`, `payment_type`, `pickup_borough` and `dropoff_borough`.

## Architecture

```
client -> FastAPI /predict <-> MLflow registry
               |
               v
      prediction log (PostgreSQL) -> PSI per feature -> drift ?
                                                          | yes
                                                          v
                                      train challenger -> beats champion ? -> promote
```

PostgreSQL stores the prediction logs, drift metrics and promotion decisions. MLflow stores experiments and the model registry, and Prefect runs the training, monitoring and retraining flows. Prometheus collects metrics, and logs are structured JSON.

## Quick start

```bash
git clone https://github.com/aksh-ay06/Production-ML-Monitoring-Drift-Detection-System.git
cd Production-ML-Monitoring-Drift-Detection-System/infra/compose
docker compose up -d

make download-data   # download TLC Parquet files and process them with PySpark
make train           # train the GBTRegressor and register it in MLflow
```

Then make a prediction:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"trip_distance": 3.5, "passenger_count": 2, "pickup_hour": 14,
       "pickup_day_of_week": 3, "pickup_month": 1, "trip_duration_minutes": 15.0,
       "is_weekend": 0, "is_rush_hour": 0, "RatecodeID": 1, "payment_type": 1,
       "pickup_borough": "Manhattan", "dropoff_borough": "Brooklyn"}}'
```

The response includes the predicted fare, the model name and version, a request ID and the latency. MLflow's UI is at http://localhost:5000.

## Input validation

Every request is checked before prediction, and a bad request gets a 422. All 12 features must be present, extra fields are rejected, boroughs and category codes must be valid (`RatecodeID` 1–6, `payment_type` 1–4), and numeric features must be in range:

| Feature | Min | Max |
|---|---|---|
| trip_distance | 0.1 | 100.0 |
| passenger_count | 1 | 9 |
| pickup_hour | 0 | 23 |
| pickup_day_of_week | 1 | 7 |
| pickup_month | 1 | 12 |
| trip_duration_minutes | 1.0 | 180.0 |
| fare_amount (target) | 2.5 | 200.0 |

The same checks run on the training data.

## Drift detection

The monitor compares recent inputs with the reference data of the model currently in production. Each training run logs its own reference sample to MLflow, and `data/processed/reference.csv` is used if it is missing. Only predictions made by the production model version are used, and a feature that wasn't logged is left out of the check instead of being filled in.

PSI is computed per feature with 20 bins. Drift is flagged when at least 3 features have PSI ≥ 0.2. There is also a separate check on the predictions themselves: live predictions are compared with the same model's predictions on the reference data, with a 0.15 threshold. KL and JS divergence are computed as well.

| Setting | Default | Meaning |
|---|---|---|
| `PMMDS_DRIFT_PSI_THRESHOLD` | 0.2 | PSI threshold per feature |
| `PMMDS_DRIFT_MIN_DRIFT_FEATURES` | 3 | features over the threshold needed for an alert |
| `PMMDS_DRIFT_CURRENT_WINDOW_HOURS` | 24 | window of recent predictions |
| `PMMDS_DRIFT_MIN_SAMPLES_REQUIRED` | 100 | minimum predictions in the window |

```bash
make seed-traffic                                    # normal traffic
python scripts/seed_traffic.py --drift --count 200   # drifted traffic
make monitor                                         # run the drift check
```

## Retraining

Live predictions don't have labels, since the real fare isn't known when the prediction is made, so retraining needs newer labeled TLC data. Each training run logs a fingerprint of its data. If a drift-triggered retrain would use the same data as the current model, it is skipped and the decision is recorded. To retrain on newer months:

```bash
python scripts/download_data.py --months 2023-03 2023-04 --force
make retrain
```

A new model is promoted only if it passes data validation, its RMSE is at least 0.5 lower than the current model's, and its latency is no more than 20% higher. MAE, R² and MAPE are also compared. After a promotion the retrain job calls the API's `POST /model/reload`. If the reload fails, the API keeps serving the model it has.

A challenger is promoted automatically without comparison only when there is no production model yet. If the current model can't be loaded, the run fails instead of skipping the checks. At startup the API can fall back to a dummy model (`PMMDS_MODEL_FALLBACK_TO_DUMMY`), which should be set to `false` in production.

```bash
make retrain                           # check for drift and retrain if needed
python scripts/retrain.py --force      # retrain anyway
python scripts/retrain.py --decisions  # show recent decisions
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/predict` | POST | fare prediction |
| `/healthz` | GET | health check, including the database |
| `/ready` | GET | readiness probe |
| `/model` | GET | current model info |
| `/model/reload` | POST | load the current production model |
| `/metrics` | GET | Prometheus metrics |
| `/metrics/json` | GET | the same metrics as JSON |
| `/docs` | GET | OpenAPI docs |

The main metrics are `pmmds_predictions_total`, `pmmds_prediction_latency_seconds`, `pmmds_drift_events_total` and `pmmds_retraining_runs_total`.

## Layout

```
apps/api/           FastAPI service (model loading, routes, schemas, database models)
apps/monitor/       drift monitoring
pipelines/train/    PySpark preprocessing and GBTRegressor training with MLflow logging
pipelines/retrain/  champion/challenger comparison
shared/             config, data utilities, drift metrics, logging, validation
scripts/            download, train, seed traffic, monitor, retrain
infra/              Dockerfiles, Docker Compose, SQL migrations
tests/
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
black .
mypy apps shared pipelines
make up / make down / make logs
```

## License

MIT
