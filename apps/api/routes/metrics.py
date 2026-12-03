"""Metrics endpoints for observability."""

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.db import get_db_session
from apps.api.db_metrics import collect_operational_metrics
from shared.utils.metrics import get_metrics

router = APIRouter(tags=["observability"])


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    responses={
        200: {
            "description": "Prometheus-formatted metrics",
            "content": {"text/plain": {"example": "# HELP pmmds_requests_total ..."}},
        },
    },
)
async def metrics_prometheus(
    db: AsyncSession = Depends(get_db_session),
) -> PlainTextResponse:
    """Prometheus metrics endpoint.

    Request/prediction metrics are this worker's in-process counters (the
    API image runs a single uvicorn worker). Drift, retraining and promotion
    metrics are read from Postgres, where the monitor and retrain jobs
    record them.

    Returns:
        Prometheus-formatted metrics text.
    """
    operational = await collect_operational_metrics(db)
    return PlainTextResponse(
        content=get_metrics().to_prometheus() + "\n" + operational.to_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/metrics/json",
    responses={
        200: {
            "description": "JSON-formatted metrics",
        },
    },
)
async def metrics_json(db: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    """JSON metrics endpoint.

    Same data as /metrics, for programmatic consumption and debugging.

    Returns:
        Dictionary with all metrics.
    """
    operational = await collect_operational_metrics(db)
    return {**get_metrics().to_dict(), **operational.to_dict()}
