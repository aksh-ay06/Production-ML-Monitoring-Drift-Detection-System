"""Tests for the monitor -> retrain -> promote loop.

Covers drift counting, the logged inference features the monitor reads,
safe champion lookup and promotion, version lookup, the no-new-data guard,
and model reload behavior.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from httpx import AsyncClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST
from sqlalchemy.orm import Session

from apps.api.db.models import PredictionLogDB
from apps.api.models.loader import DummyModel, ModelLoader
from apps.api.routes.predict import _compute_numeric_stats
from shared.drift.metrics import DriftMetrics

# ---------------------------------------------------------------------------
# Drift counting
# ---------------------------------------------------------------------------


def _frames(n_drifted: int, n_total: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build reference/current frames where the first n_drifted columns shift."""
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({f"f{i}": rng.normal(0, 1, 2000) for i in range(n_total)})
    cur = pd.DataFrame(
        {
            f"f{i}": rng.normal(5 if i < n_drifted else 0, 1, 2000)
            for i in range(n_total)
        }
    )
    return ref, cur


def _metrics() -> DriftMetrics:
    return DriftMetrics(
        numeric_features=[f"f{i}" for i in range(5)], min_drift_features=3
    )


def test_prediction_drift_does_not_count_toward_feature_threshold() -> None:
    """Two drifted features plus prediction drift is not 'three drifted features'."""
    ref, cur = _frames(n_drifted=2)
    rng = np.random.default_rng(1)
    same_preds = rng.normal(15, 3, 2000)

    result = _metrics().detect_drift(
        ref,
        cur,
        reference_predictions=same_preds,
        current_predictions=same_preds.copy(),
    )

    assert "prediction" not in result.features_with_drift
    assert len(result.features_with_drift) == 2
    assert result.drift_detected is False


def test_three_drifted_features_trigger_drift() -> None:
    ref, cur = _frames(n_drifted=3)
    result = _metrics().detect_drift(ref, cur)
    assert result.drift_detected is True
    assert result.prediction_drift_detected is False


def test_prediction_drift_alone_is_its_own_trigger() -> None:
    ref, cur = _frames(n_drifted=0)
    rng = np.random.default_rng(2)
    result = _metrics().detect_drift(
        ref,
        cur,
        reference_predictions=rng.normal(15, 3, 2000),
        current_predictions=rng.normal(40, 3, 2000),
    )
    assert result.features_with_drift == []
    assert result.prediction_drift_detected is True
    assert result.drift_detected is True


# ---------------------------------------------------------------------------
# Logged inference features
# ---------------------------------------------------------------------------


def test_prediction_log_includes_raw_time_features(
    sample_features: dict[str, Any],
) -> None:
    stats = _compute_numeric_stats(sample_features)
    assert stats["pickup_hour"] == sample_features["pickup_hour"]
    assert stats["pickup_day_of_week"] == sample_features["pickup_day_of_week"]
    assert stats["pickup_month"] == sample_features["pickup_month"]


def test_monitor_reads_logged_values_without_stand_ins(
    tmp_path: Any, sample_features: dict[str, Any]
) -> None:
    """The monitor must use logged values, and NaN (never a constant) for gaps."""
    from apps.monitor.service import DriftMonitorService

    service = DriftMonitorService(db_url=f"sqlite:///{tmp_path / 'monitor.db'}")
    now = datetime.now(UTC) - timedelta(minutes=1)

    new_row = dict(sample_features, pickup_hour=22, pickup_day_of_week=6)
    old_row = _compute_numeric_stats(sample_features)
    del old_row["pickup_hour"]  # simulates rows logged before the fix

    with Session(service.engine) as session:
        for i, (stats, version) in enumerate(
            [(_compute_numeric_stats(new_row), "2"), (old_row, "2"), (old_row, "1")]
        ):
            session.add(
                PredictionLogDB(
                    request_id=f"00000000-0000-0000-0000-00000000000{i}",
                    timestamp=now,
                    model_name="nyc-taxi-fare",
                    model_version=version,
                    predicted_fare=12.5,
                    latency_ms=1.0,
                    feature_hash="x",
                    numeric_feature_stats=stats,
                )
            )
        session.commit()

    df, meta = service.fetch_recent_inference_data(
        model_name="nyc-taxi-fare", model_version="2"
    )

    assert meta["sample_count"] == 2  # version 1 row excluded
    assert sorted(df["pickup_day_of_week"].tolist()) == [3, 6]
    hours = df["pickup_hour"].tolist()
    assert 22 in hours
    assert any(np.isnan(h) for h in hours)
    assert 12 not in hours


def test_monitor_skips_prediction_drift_without_model_version() -> None:
    from apps.monitor.service import DriftMonitorService

    service = DriftMonitorService.__new__(DriftMonitorService)
    assert service.compute_reference_predictions(pd.DataFrame(), "m", None) is None


# ---------------------------------------------------------------------------
# Model loader / reload
# ---------------------------------------------------------------------------


class _FakeRealModel:
    name = "nyc-taxi-fare"
    version = "7"

    def predict(self, features: dict[str, Any]) -> float:
        return 10.0


def test_loader_honors_fallback_setting() -> None:
    with patch("apps.api.models.loader.settings.model_fallback_to_dummy", False):
        loader = ModelLoader(tracking_uri="http://unused")
    assert loader._fallback_to_dummy is False

    with (
        patch.object(loader, "_load_from_mlflow", return_value=None),
        pytest.raises(RuntimeError),
    ):
        loader.get_current()


def test_failed_reload_keeps_current_model() -> None:
    loader = ModelLoader(tracking_uri="http://unused", fallback_to_dummy=True)
    real = _FakeRealModel()
    loader._cached_model = real

    with (
        patch.object(loader, "_load_from_mlflow", return_value=None),
        pytest.raises(RuntimeError),
    ):
        loader.reload()

    assert loader.get_current() is real
    assert not isinstance(loader.get_current(), DummyModel)
    assert loader.is_fallback is False


@pytest.mark.asyncio
async def test_reload_endpoint_returns_503_on_failure(client: AsyncClient) -> None:
    from pydantic import SecretStr

    from apps.api.models import loader as loader_module
    from apps.api.routes import health

    current = loader_module._model_loader
    with (
        patch.object(health.settings, "admin_token", SecretStr("test-token")),
        patch.object(current, "_load_from_mlflow", return_value=None),
    ):
        response = await client.post(
            "/model/reload", headers={"X-Admin-Token": "test-token"}
        )

    assert response.status_code == 503
    assert isinstance(current.get_current(), DummyModel)


# ---------------------------------------------------------------------------
# Retraining service
# ---------------------------------------------------------------------------


@pytest.fixture
def retrain_service() -> Any:
    from pipelines.retrain.service import RetrainingConfig, RetrainingService

    service = RetrainingService.__new__(RetrainingService)
    service.config = RetrainingConfig()
    service.comparator = MagicMock()
    return service


def _client_with(**attrs: Any) -> MagicMock:
    client = MagicMock()
    for name, value in attrs.items():
        setattr(client, name, value)
    return client


def test_no_registered_model_means_no_champion(retrain_service: Any) -> None:
    client = _client_with(
        get_registered_model=MagicMock(
            side_effect=MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
        )
    )
    with patch("pipelines.retrain.service.mlflow.MlflowClient", return_value=client):
        assert retrain_service._get_champion_version() is None


def test_missing_alias_means_no_champion(retrain_service: Any) -> None:
    client = _client_with(
        get_registered_model=MagicMock(return_value=SimpleNamespace(aliases={}))
    )
    with patch("pipelines.retrain.service.mlflow.MlflowClient", return_value=client):
        assert retrain_service._get_champion_version() is None


def test_registry_error_never_auto_promotes(retrain_service: Any) -> None:
    """A transient registry failure must fail the run, not skip the gates."""
    client = _client_with(
        get_registered_model=MagicMock(
            side_effect=MlflowException("unavailable", error_code=INTERNAL_ERROR)
        )
    )
    test_df = pd.DataFrame({"fare_amount": [10.0], "trip_distance": [1.0]})
    with (
        patch("pipelines.retrain.service.mlflow.MlflowClient", return_value=client),
        patch("pipelines.retrain.service.load_dataset", return_value=test_df),
        pytest.raises(MlflowException),
    ):
        retrain_service.compare_and_promote("3", MagicMock(rmse=1.0, mae=1.0, r2=0.9))

    retrain_service.comparator.promote_challenger.assert_not_called()


def test_challenger_version_comes_from_its_run(retrain_service: Any) -> None:
    trainer = MagicMock()
    trainer.train.return_value = (None, MagicMock(rmse=1.0, r2=0.9), "run-abc")
    client = _client_with(
        search_model_versions=MagicMock(
            return_value=[SimpleNamespace(name="nyc-taxi-fare", version="10")]
        )
    )
    with (
        patch("pipelines.retrain.service.TaxiFareTrainer", return_value=trainer),
        patch("pipelines.retrain.service.mlflow.MlflowClient", return_value=client),
    ):
        _, run_id, version = retrain_service.train_challenger(run_id="r1")

    assert run_id == "run-abc"
    assert version == "10"
    client.search_model_versions.assert_called_once_with("run_id='run-abc'")


def test_unchanged_training_data_is_detected(
    retrain_service: Any, tmp_path: Any
) -> None:
    from shared.data.dataset import compute_file_fingerprint

    train = tmp_path / "train.parquet"
    train.write_bytes(b"same data")
    retrain_service.config.train_data_path = str(train)
    fingerprint = compute_file_fingerprint(train)

    champion = SimpleNamespace(run_id="champ-run", version="4")
    client = _client_with(
        get_run=MagicMock(
            return_value=SimpleNamespace(
                data=SimpleNamespace(params={"train_data_fingerprint": fingerprint})
            )
        )
    )
    with (
        patch.object(retrain_service, "_get_champion_version", return_value=champion),
        patch("pipelines.retrain.service.mlflow.MlflowClient", return_value=client),
    ):
        has_new, current, champ = retrain_service.check_new_training_data()

    assert has_new is False
    assert current == champ == fingerprint


def test_drift_retrain_skips_without_new_data(retrain_service: Any) -> None:
    with (
        patch.object(
            retrain_service,
            "check_drift_trigger",
            return_value=(True, {"run_id": "d1"}),
        ),
        patch.object(
            retrain_service, "check_new_training_data", return_value=(False, "aa", "aa")
        ),
        patch.object(retrain_service, "record_retraining_run") as record,
        patch.object(retrain_service, "train_challenger") as train,
    ):
        result = retrain_service.run_retraining(trigger_type="drift")

    assert result["status"] == "skipped"
    assert "No new labeled training data" in result["reason"]
    train.assert_not_called()
    assert record.call_args.kwargs["status"] == "skipped"


# ---------------------------------------------------------------------------
# PMMDS_DRIFT_* settings drive both the monitor and the retrain decision
# ---------------------------------------------------------------------------


def test_drift_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.monitor.config import get_drift_config

    monkeypatch.setenv("PMMDS_DRIFT_PSI_THRESHOLD", "0.3")
    monkeypatch.setenv("PMMDS_DRIFT_MIN_DRIFT_FEATURES", "5")
    monkeypatch.setenv("PMMDS_DRIFT_CURRENT_WINDOW_HOURS", "6")
    monkeypatch.setenv("PMMDS_DRIFT_MIN_SAMPLES_REQUIRED", "50")
    monkeypatch.setenv("PMMDS_DRIFT_PREDICTION_PSI_THRESHOLD", "0.25")

    config = get_drift_config()

    assert config.psi_threshold_critical == 0.3
    assert config.min_features_for_retrain == 5
    assert config.window_hours == 6
    assert config.min_samples == 50
    assert config.prediction_psi_threshold == 0.25


def test_drift_env_defaults_match_claude_md() -> None:
    from apps.monitor.config import get_drift_config

    config = get_drift_config()
    assert config.psi_threshold_critical == 0.2
    assert config.min_features_for_retrain == 3
