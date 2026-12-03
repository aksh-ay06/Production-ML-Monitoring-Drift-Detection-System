"""/metrics exports drift and retraining state from Postgres (#15).

The monitor and retrain jobs run in other processes, so their in-memory
counters never reached the API. The API now derives these metrics from the
tables those jobs write.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

import apps.monitor.db  # noqa: F401  (registers monitor tables on Base)
from apps.monitor.db import DriftAlertDB, DriftMetricDB
from pipelines.retrain.db import PromotionBase, PromotionDecisionDB, RetrainingRunDB


def _drift_row(run_id: str, ts: datetime, max_psi: float, detected: bool) -> Any:
    return DriftMetricDB(
        run_id=run_id,
        timestamp=ts,
        model_name="nyc-taxi-fare",
        model_version="3",
        reference_window_start=ts - timedelta(days=30),
        reference_window_end=ts - timedelta(days=1),
        current_window_start=ts - timedelta(hours=24),
        current_window_end=ts,
        reference_sample_count=10000,
        current_sample_count=500,
        max_psi=max_psi,
        avg_psi=max_psi / 2,
        drift_detected=detected,
        features_with_drift=["trip_distance"] if detected else [],
        drift_count=4 if detected else 0,
        feature_drift_details={},
        prediction_psi=0.05,
        prediction_drift_detected=False,
    )


async def _seed(db: AsyncSession) -> None:
    conn = await db.connection()
    await conn.run_sync(PromotionBase.metadata.create_all)

    now = datetime.now(UTC)
    db.add_all(
        [
            _drift_row("r1", now - timedelta(hours=2), 0.05, False),
            _drift_row("r2", now, 0.31, True),
            DriftAlertDB(
                drift_metric_id=2,
                created_at=now,
                severity="high",
                message="drift",
                features_affected=["trip_distance"],
            ),
            RetrainingRunDB(
                run_id="rt1", timestamp=now, trigger_type="drift", status="completed"
            ),
            PromotionDecisionDB(
                decision_id="d1",
                timestamp=now,
                trigger_type="drift",
                champion_model_name="nyc-taxi-fare",
                champion_model_version="3",
                champion_metrics={},
                challenger_model_name="nyc-taxi-fare",
                challenger_model_version="4",
                challenger_mlflow_run_id="abc",
                challenger_metrics={},
                validation_passed=True,
                metric_improvement=False,
                latency_acceptable=True,
                primary_metric_name="rmse",
                primary_metric_improvement=0.1,
                promoted=False,
                promotion_reason="rejected",
            ),
        ]
    )
    await db.commit()


@pytest.mark.asyncio
async def test_metrics_export_drift_and_retraining_from_db(
    client: AsyncClient, test_db: AsyncSession
) -> None:
    await _seed(test_db)

    body = (await client.get("/metrics")).text

    assert 'pmmds_drift_checks{model_name="nyc-taxi-fare"} 2.0' in body
    assert 'pmmds_drift_checks_with_drift{model_name="nyc-taxi-fare"} 1.0' in body
    # Latest run wins
    assert (
        'pmmds_drift_last_max_psi{model_name="nyc-taxi-fare",model_version="3"} 0.31'
        in body
    )
    assert (
        'pmmds_drift_last_detected{model_name="nyc-taxi-fare",model_version="3"} 1.0'
        in body
    )
    assert 'pmmds_drift_alerts_unacknowledged{severity="high"} 1.0' in body
    assert 'pmmds_retraining_runs{trigger_type="drift",status="completed"} 1.0' in body
    assert 'pmmds_promotion_decisions{outcome="rejected"} 1.0' in body
    assert "pmmds_operational_metrics_up 1.0" in body


@pytest.mark.asyncio
async def test_metrics_json_includes_operational_metrics(
    client: AsyncClient, test_db: AsyncSession
) -> None:
    await _seed(test_db)

    data = (await client.get("/metrics/json")).json()

    assert data["available"] is True
    assert data["drift"]["checks"][0]["value"] == 2.0
    assert data["retraining"]["runs"][0]["labels"]["status"] == "completed"
    assert "requests" in data


@pytest.mark.asyncio
async def test_metrics_survive_missing_tables(client: AsyncClient) -> None:
    # Retraining tables are not created in the test DB: those queries fail,
    # but the endpoint still serves everything else
    response = await client.get("/metrics")

    assert response.status_code == 200
    assert "pmmds_requests_total" in response.text
    assert "pmmds_operational_metrics_up 0.0" in response.text
