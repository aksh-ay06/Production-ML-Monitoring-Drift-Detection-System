"""Tests for API hardening: reload auth and locking, off-loop inference,
prediction-log rollback, and error responses that don't leak internals."""

import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.models import loader as loader_module
from apps.api.models.loader import DummyModel
from apps.api.routes import health

TOKEN = "test-admin-token"


class _FakeModel:
    name = "nyc-taxi-fare"
    version = "9"

    def predict(self, features: dict[str, Any]) -> float:
        return 12.34


@pytest.fixture
def admin_token() -> Iterator[None]:
    with patch.object(health.settings, "admin_token", SecretStr(TOKEN)):
        yield


# ---------------------------------------------------------------------------
# POST /model/reload: auth (#9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reload_disabled_without_configured_token(client: AsyncClient) -> None:
    with patch.object(health.settings, "admin_token", None):
        response = await client.post("/model/reload", headers={"X-Admin-Token": "x"})
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_reload_disabled_with_empty_token(client: AsyncClient) -> None:
    with patch.object(health.settings, "admin_token", SecretStr("")):
        response = await client.post("/model/reload", headers={"X-Admin-Token": ""})
    assert response.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"X-Admin-Token": "wrong"}])
async def test_reload_rejects_missing_or_wrong_token(
    client: AsyncClient, admin_token: None, headers: dict[str, str]
) -> None:
    current = loader_module._model_loader
    with patch.object(current, "_load_from_mlflow") as load:
        response = await client.post("/model/reload", headers=headers)

    assert response.status_code == 401
    load.assert_not_called()


@pytest.mark.asyncio
async def test_reload_with_valid_token(client: AsyncClient, admin_token: None) -> None:
    current = loader_module._model_loader
    with patch.object(current, "_load_from_mlflow", return_value=_FakeModel()):
        response = await client.post("/model/reload", headers={"X-Admin-Token": TOKEN})

    assert response.status_code == 200
    assert response.json()["current_version"] == "9"


# ---------------------------------------------------------------------------
# POST /model/reload: locking and off-loop loading (#9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_reload_returns_409(
    client: AsyncClient, admin_token: None
) -> None:
    current = loader_module._model_loader
    current._load_lock.acquire()  # simulate a reload already running
    try:
        with patch.object(current, "_load_from_mlflow") as load:
            response = await client.post(
                "/model/reload", headers={"X-Admin-Token": TOKEN}
            )
    finally:
        current._load_lock.release()

    assert response.status_code == 409
    load.assert_not_called()
    assert isinstance(current.get_current(), DummyModel)


@pytest.mark.asyncio
async def test_reload_loads_model_off_the_event_loop(
    client: AsyncClient, admin_token: None
) -> None:
    loop_thread = threading.get_ident()
    load_threads: list[int] = []

    def fake_load() -> _FakeModel:
        load_threads.append(threading.get_ident())
        return _FakeModel()

    current = loader_module._model_loader
    with patch.object(current, "_load_from_mlflow", side_effect=fake_load):
        response = await client.post("/model/reload", headers={"X-Admin-Token": TOKEN})

    assert response.status_code == 200
    assert load_threads and load_threads[0] != loop_thread


# ---------------------------------------------------------------------------
# POST /api/v1/predict (#10, #12, #13)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inference_runs_off_the_event_loop(
    client: AsyncClient, sample_features: dict[str, Any]
) -> None:
    loop_thread = threading.get_ident()
    predict_threads: list[int] = []
    original = DummyModel.predict

    def tracking_predict(self: DummyModel, features: dict[str, Any]) -> float:
        predict_threads.append(threading.get_ident())
        return original(self, features)

    with patch.object(DummyModel, "predict", tracking_predict):
        response = await client.post(
            "/api/v1/predict", json={"features": sample_features}
        )

    assert response.status_code == 200
    assert predict_threads and predict_threads[0] != loop_thread


@pytest.mark.asyncio
async def test_failed_prediction_log_is_rolled_back(
    client: AsyncClient, test_db: AsyncSession, sample_features: dict[str, Any]
) -> None:
    rollback = AsyncMock()
    with (
        patch.object(test_db, "commit", AsyncMock(side_effect=RuntimeError("db down"))),
        patch.object(test_db, "rollback", rollback),
    ):
        response = await client.post(
            "/api/v1/predict", json={"features": sample_features}
        )

    # Logging is best-effort: the prediction still succeeds...
    assert response.status_code == 200
    assert "predicted_fare" in response.json()
    # ...and the failed transaction is rolled back, leaving the session usable
    rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_prediction_error_does_not_leak_internals(
    client: AsyncClient, sample_features: dict[str, Any]
) -> None:
    request_id = "3f2c8a6e-1b7d-4c5e-9a0f-2d4b6c8e0a1b"
    secret_detail = "connect to 10.0.0.5 failed: password authentication"

    with patch.object(
        DummyModel, "predict", MagicMock(side_effect=RuntimeError(secret_detail))
    ):
        response = await client.post(
            "/api/v1/predict",
            json={"request_id": request_id, "features": sample_features},
        )

    assert response.status_code == 500
    body = response.text
    assert "10.0.0.5" not in body
    assert "password" not in body
    assert "RuntimeError" not in body
    assert response.json()["detail"] == {
        "message": "Prediction failed",
        "request_id": request_id,
    }


# ---------------------------------------------------------------------------
# Retraining -> API reload uses the admin token
# ---------------------------------------------------------------------------


def _bare_retraining_service() -> Any:
    from pipelines.retrain.service import RetrainingService

    return RetrainingService.__new__(RetrainingService)


def test_retrain_skips_reload_without_token() -> None:
    from pipelines.retrain import service as retrain_module

    with (
        patch.object(retrain_module.settings, "admin_token", None),
        patch.object(retrain_module.httpx, "post") as post,
    ):
        assert _bare_retraining_service().notify_api_reload() is False
    post.assert_not_called()


def test_retrain_sends_admin_token_on_reload() -> None:
    from pipelines.retrain import service as retrain_module

    response = MagicMock()
    response.json.return_value = {"status": "reloaded"}
    with (
        patch.object(retrain_module.settings, "admin_token", SecretStr(TOKEN)),
        patch.object(retrain_module.httpx, "post", return_value=response) as post,
    ):
        assert _bare_retraining_service().notify_api_reload() is True

    assert post.call_args.kwargs["headers"] == {"X-Admin-Token": TOKEN}
