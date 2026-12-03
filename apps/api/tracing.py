"""MLflow tracing setup for the inference API.

Off by default. With PMMDS_TRACING_ENABLED=true and
PMMDS_TRACING_EXPERIMENT_ID set, each /predict request becomes one trace
in that experiment on PMMDS_MLFLOW_TRACKING_URI. Set
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=true in deployments so trace export never
adds latency to a request.
"""

import mlflow

from shared.config import get_settings
from shared.utils import get_logger

logger = get_logger(__name__)


def configure_tracing() -> bool:
    """Point tracing at the configured server/experiment, or turn it off.

    Returns:
        Whether tracing is enabled.
    """
    settings = get_settings()

    if not settings.tracing_enabled:
        # Without a destination MLflow would write traces to a local ./mlruns
        mlflow.tracing.disable()
        return False

    if not settings.tracing_experiment_id:
        logger.warning(
            "tracing_disabled",
            reason="PMMDS_TRACING_ENABLED is set but PMMDS_TRACING_EXPERIMENT_ID is not",
        )
        mlflow.tracing.disable()
        return False

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    # experiment_id only selects an existing experiment; it never creates one
    mlflow.set_experiment(experiment_id=settings.tracing_experiment_id)
    mlflow.tracing.enable()
    logger.info(
        "tracing_enabled",
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_id=settings.tracing_experiment_id,
    )
    return True


def flush_traces() -> None:
    """Export queued traces before shutdown (async trace logging)."""
    try:
        mlflow.flush_trace_async_logging()
    except Exception as e:  # never block shutdown on tracing
        logger.warning("trace_flush_failed", error=str(e))
