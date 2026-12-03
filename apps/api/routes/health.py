"""Health check endpoints."""

import secrets
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from apps.api.db import async_engine
from shared.config import get_settings
from shared.utils import get_logger, get_metrics

logger = get_logger(__name__)
router = APIRouter(tags=["health"])
settings = get_settings()
metrics = get_metrics()


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    timestamp: str
    version: str
    database: str


@router.get(
    "/healthz",
    response_model=HealthResponse,
    responses={
        200: {"description": "Service is healthy"},
        503: {"description": "Service is unhealthy"},
    },
)
async def health_check(response: Response) -> HealthResponse:
    """Check service health.

    Verifies:
    - API is responding
    - Database connection is alive
    """
    db_status = "healthy"

    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as e:
        logger.error("health_check_db_failed", error=str(e))
        db_status = "unhealthy"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    health_status = "healthy" if db_status == "healthy" else "degraded"

    return HealthResponse(
        status=health_status,
        timestamp=datetime.now(UTC).isoformat(),
        version=settings.api_version,
        database=db_status,
    )


@router.get("/ready", status_code=status.HTTP_200_OK)
async def readiness_check() -> dict[str, str]:
    """Kubernetes readiness probe.

    Simple check that the API can serve requests.
    """
    return {"status": "ready"}


@router.get("/model", status_code=status.HTTP_200_OK)
async def model_info() -> dict[str, Any]:
    """Get information about the currently loaded model.

    Returns model name, version, and source.
    """
    from apps.api.models import get_model_loader

    loader = get_model_loader()
    return await run_in_threadpool(loader.get_model_info)


def require_admin_token(
    x_admin_token: str | None = Header(default=None),
) -> None:
    """Authorize admin endpoints with the shared PMMDS_ADMIN_TOKEN secret.

    Raises:
        HTTPException: 403 if no token is configured (endpoint disabled),
            401 if the header is missing or wrong.
    """
    expected = settings.admin_token.get_secret_value() if settings.admin_token else ""
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "message": "Admin endpoints are disabled: set PMMDS_ADMIN_TOKEN to enable them"
            },
        )
    if x_admin_token is None or not secrets.compare_digest(
        x_admin_token.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"message": "Missing or invalid X-Admin-Token header"},
        )


@router.post(
    "/model/reload",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_admin_token)],
    responses={
        401: {"description": "Missing or invalid X-Admin-Token"},
        403: {"description": "Admin endpoints disabled (no PMMDS_ADMIN_TOKEN)"},
        409: {"description": "A reload is already in progress"},
        503: {"description": "Reload failed; the current model is still served"},
    },
)
async def reload_model() -> dict[str, Any]:
    """Reload model from MLflow registry.

    Forces the API to fetch the latest production model.
    Useful after a model promotion. Requires the X-Admin-Token header.

    Returns:
        New model information.
    """
    from apps.api.models import get_model_loader
    from apps.api.models.loader import ModelReloadInProgressError

    loader = get_model_loader()
    old_info = await run_in_threadpool(loader.get_model_info)
    old_version = old_info.get("version", "unknown")

    # Loading is slow and blocking, so it runs in a worker thread while the
    # current model keeps serving. On failure the loader keeps the current model.
    try:
        await run_in_threadpool(loader.reload)
    except ModelReloadInProgressError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "A model reload is already in progress"},
        ) from e
    except RuntimeError as e:
        logger.error("model_reload_failed", error=str(e), current_version=old_version)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"message": "Model reload failed", "current_version": old_version},
        ) from e

    new_info = await run_in_threadpool(loader.get_model_info)

    # Record metrics
    metrics.record_model_reload(model_name=new_info.get("name", "unknown"))
    metrics.set_current_model(
        model_name=new_info.get("name", "unknown"),
        model_version=new_info.get("version", "unknown"),
    )

    logger.info(
        "model_reloaded",
        old_version=old_version,
        new_version=new_info.get("version", "unknown"),
        model_name=new_info.get("name"),
    )

    return {
        "status": "reloaded",
        "previous_version": old_version,
        "current_version": new_info.get("version", "unknown"),
        "model": new_info,
    }
