"""Drift monitoring service.

Compares reference data distribution against recent inference data
to detect feature and prediction drift for NYC Yellow Taxi fare prediction.
"""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from apps.monitor.config import DriftConfig, get_drift_config
from apps.monitor.db import DriftAlertDB, DriftMetricDB, MonitorBase
from shared.config import get_settings
from shared.data.dataset import ALL_FEATURES, load_dataset
from shared.drift.metrics import DriftMetrics, DriftResult, DriftSeverity
from shared.utils import get_logger, get_metrics

logger = get_logger(__name__)
app_metrics = get_metrics()


class DriftMonitorService:
    """Service for monitoring feature and prediction drift.

    Compares reference data (training) against recent inference data
    from the prediction logs table.
    """

    def __init__(
        self,
        config: DriftConfig | None = None,
        db_url: str | None = None,
    ):
        """Initialize drift monitor service.

        Args:
            config: Drift monitoring configuration.
            db_url: Database URL. Defaults to settings.
        """
        self.config = config or get_drift_config()
        settings = get_settings()

        # Use sync URL for the monitoring service
        self.db_url = db_url or settings.database_url_sync
        self.engine = create_engine(self.db_url, echo=False)

        # Initialize drift metrics calculator
        self.drift_calculator = DriftMetrics(
            numeric_features=self.config.numeric_features,
            categorical_features=self.config.categorical_features,
            psi_threshold=self.config.psi_threshold_critical,
            min_drift_features=self.config.min_features_for_retrain,
            prediction_psi_threshold=self.config.prediction_psi_threshold,
        )

        # Ensure monitoring tables exist
        self._init_db()

        logger.info(
            "drift_monitor_initialized",
            psi_threshold=self.config.psi_threshold_critical,
            min_drift_features=self.config.min_features_for_retrain,
            numeric_features=len(self.config.numeric_features),
            categorical_features=len(self.config.categorical_features),
        )

    def _init_db(self) -> None:
        """Initialize monitoring database tables."""
        MonitorBase.metadata.create_all(self.engine)
        logger.info("monitoring_tables_initialized")

    def _generate_run_id(self) -> str:
        """Generate unique run ID for this monitoring run."""
        timestamp = datetime.now(UTC).isoformat()
        return hashlib.sha256(timestamp.encode()).hexdigest()[:16]

    def _severity_from_psi(self, max_psi: float) -> DriftSeverity:
        """Derive overall severity from max PSI."""
        if max_psi >= 0.25:
            return DriftSeverity.HIGH
        elif max_psi >= 0.2:
            return DriftSeverity.MEDIUM
        return DriftSeverity.LOW

    def resolve_model_version(
        self,
        model_name: str,
        model_version: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve the model version to monitor and its MLflow run ID.

        Args:
            model_name: Registered model name.
            model_version: Explicit version, or None for the production alias.

        Returns:
            Tuple of (version, run_id). Either may be None when the registry
            is unreachable or the model is not registered (e.g. dummy model).
        """
        try:
            import mlflow

            settings = get_settings()
            client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
            if model_version is None:
                mv = client.get_model_version_by_alias(
                    name=model_name, alias=settings.model_alias
                )
            else:
                mv = client.get_model_version(name=model_name, version=model_version)
            return str(mv.version), mv.run_id
        except Exception as e:
            logger.warning(
                "model_version_resolution_failed",
                model_name=model_name,
                model_version=model_version,
                error=str(e),
            )
            return model_version, None

    def _reference_path_for_run(self, run_id: str | None) -> Path:
        """Get the reference dataset belonging to the model's training run.

        Each training run logs the reference sample it was trained on, so the
        drift baseline follows the champion. Falls back to the local file.
        """
        if run_id:
            try:
                import mlflow

                cache_dir = Path(self.config.reference_cache_dir) / run_id
                cached = cache_dir / "reference.csv"
                if not cached.exists():
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    local = mlflow.artifacts.download_artifacts(
                        run_id=run_id,
                        artifact_path="reference/reference.csv",
                        dst_path=str(cache_dir),
                    )
                    Path(local).replace(cached)
                return cached
            except Exception as e:
                logger.warning(
                    "reference_artifact_unavailable",
                    run_id=run_id,
                    error=str(e),
                    fallback=self.config.reference_data_path,
                )
        return Path(self.config.reference_data_path)

    def load_reference_data(self, run_id: str | None = None) -> pd.DataFrame:
        """Load the full reference dataset for comparison.

        Args:
            run_id: MLflow run of the monitored model, used to fetch the
                reference sample logged at training time.

        Returns:
            Reference DataFrame (all columns).

        Raises:
            FileNotFoundError: If reference data not found.
        """
        ref_path = self._reference_path_for_run(run_id)

        if not ref_path.exists():
            raise FileNotFoundError(
                f"Reference dataset not found: {ref_path}. "
                "Run 'make download-data' first."
            )

        df = load_dataset(ref_path)

        logger.info(
            "reference_data_loaded",
            path=str(ref_path),
            total_rows=len(df),
        )

        return df

    def compute_reference_predictions(
        self,
        reference_df: pd.DataFrame,
        model_name: str,
        model_version: str | None,
    ) -> np.ndarray | None:
        """Score the reference data with the monitored model.

        Prediction drift must compare the model's live predictions against the
        same model's predictions on the reference data, not against the
        ground-truth target (a regression model's outputs are narrower than
        its labels, so that comparison drifts by construction).

        Results are cached on disk per model version.

        Returns:
            Reference predictions, or None if the model cannot be loaded.
        """
        if model_version is None:
            logger.warning("prediction_drift_skipped", reason="model version unknown")
            return None

        missing = [f for f in ALL_FEATURES if f not in reference_df.columns]
        if missing:
            logger.warning(
                "prediction_drift_skipped", reason="missing features", missing=missing
            )
            return None

        cache_path = (
            Path(self.config.reference_cache_dir)
            / f"{model_name}_v{model_version}_reference_predictions.npy"
        )
        if cache_path.exists():
            cached: np.ndarray = np.load(cache_path)
            return cached

        try:
            import mlflow

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")

            X = reference_df[ALL_FEATURES].copy()
            X["RatecodeID"] = X["RatecodeID"].astype(str)
            X["payment_type"] = X["payment_type"].astype(str)

            # Same floor the API applies to served predictions
            preds: np.ndarray = np.maximum(
                np.asarray(model.predict(X), dtype=float), 2.50
            )
        except Exception as e:
            logger.warning(
                "prediction_drift_skipped",
                reason="could not score reference data",
                model_version=model_version,
                error=str(e),
            )
            return None

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, preds)
        return preds

    def fetch_recent_inference_data(
        self,
        window_hours: int | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch recent inference data from prediction logs.

        Reconstructs feature distributions from the logged numeric_feature_stats.

        Args:
            window_hours: Hours of data to fetch.
            model_name: Filter by model name.
            model_version: Filter by model version (None = all versions).

        Returns:
            Tuple of (DataFrame with reconstructed features, window metadata).
        """
        window_hours = window_hours or self.config.window_hours
        settings = get_settings()
        model_name = model_name or settings.model_name

        end_time = datetime.now(UTC)
        start_time = end_time - timedelta(hours=window_hours)

        query = text("""
            SELECT
                timestamp,
                model_name,
                model_version,
                predicted_fare,
                numeric_feature_stats
            FROM prediction_logs
            WHERE timestamp >= :start_time
              AND timestamp <= :end_time
              AND model_name = :model_name
              AND (CAST(:model_version AS VARCHAR) IS NULL
                   OR model_version = :model_version)
            ORDER BY timestamp DESC
        """)

        with Session(self.engine) as session:
            result = session.execute(
                query,
                {
                    "start_time": start_time,
                    "end_time": end_time,
                    "model_name": model_name,
                    "model_version": model_version,
                },
            )
            rows = result.fetchall()

        if not rows:
            logger.warning(
                "no_inference_data",
                window_hours=window_hours,
                model_name=model_name,
            )
            return pd.DataFrame(), {
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "sample_count": 0,
            }

        # Read the logged feature values. A feature that was not logged
        # (e.g. rows written before it was added) becomes NaN and is excluded
        # from drift computation; it is never filled with a made-up constant,
        # which would register as drift on every run.
        monitored = self.config.numeric_features + self.config.categorical_features
        data = []
        predictions = []

        for row in rows:
            stats = row.numeric_feature_stats or {}
            if isinstance(stats, str):  # drivers without JSON decoding
                stats = json.loads(stats)
            data.append({feature: stats.get(feature) for feature in monitored})
            predictions.append(row.predicted_fare)

        df = pd.DataFrame(data, columns=monitored)
        for feature in self.config.numeric_features:
            df[feature] = pd.to_numeric(df[feature], errors="coerce")

        # Add predictions for prediction drift
        df["_predicted_fare"] = predictions

        window_metadata = {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "sample_count": len(df),
            "model_name": model_name,
            "model_version": model_version,
        }

        logger.info(
            "inference_data_fetched",
            window_hours=window_hours,
            sample_count=len(df),
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
        )

        return df, window_metadata

    def run_drift_detection(
        self,
        model_name: str | None = None,
        model_version: str | None = None,
    ) -> DriftResult | None:
        """Run drift detection comparing reference vs recent data.

        Args:
            model_name: Model name for filtering.
            model_version: Model version for logging.

        Returns:
            DriftResult or None if insufficient data.
        """
        settings = get_settings()
        model_name = model_name or settings.model_name
        model_version, model_run_id = self.resolve_model_version(
            model_name, model_version
        )

        run_id = self._generate_run_id()
        timestamp = datetime.now(UTC)

        logger.info(
            "drift_detection_started",
            run_id=run_id,
            model_name=model_name,
        )

        try:
            # Load the reference data the monitored model was trained on
            ref_full = self.load_reference_data(run_id=model_run_id)

            # Fetch recent inference data served by this model version only
            current_df, window_meta = self.fetch_recent_inference_data(
                model_name=model_name,
                model_version=model_version,
            )

            # Check minimum sample requirement
            if len(current_df) < self.config.min_samples:
                logger.warning(
                    "insufficient_samples",
                    current_samples=len(current_df),
                    required=self.config.min_samples,
                )
                return None

            # Extract predictions for prediction drift
            current_predictions = current_df["_predicted_fare"].values
            current_df = current_df.drop(columns=["_predicted_fare"])

            # Find common features between reference and current
            numeric_features = [
                f
                for f in self.config.numeric_features
                if f in ref_full.columns and f in current_df.columns
            ]
            categorical_features = [
                f
                for f in self.config.categorical_features
                if f in ref_full.columns and f in current_df.columns
            ]

            all_features = numeric_features + categorical_features
            reference_subset = ref_full[all_features]
            current_subset = current_df[all_features]

            # Baseline for prediction drift: the same model's predictions on
            # the reference data (None -> prediction drift is skipped)
            reference_predictions = None
            if self.config.monitor_prediction_drift:
                reference_predictions = self.compute_reference_predictions(
                    ref_full, model_name, model_version
                )

            # Run drift detection
            drift_result = self.drift_calculator.detect_drift(
                reference_df=reference_subset,
                current_df=current_subset,
                reference_predictions=reference_predictions,
                current_predictions=current_predictions,
                timestamp=timestamp.isoformat(),
                reference_window=("training_data", "training_data"),
                current_window=(window_meta["start_time"], window_meta["end_time"]),
            )

            # Store results in database
            self._store_drift_result(
                run_id=run_id,
                timestamp=timestamp,
                model_name=model_name,
                model_version=model_version or "unknown",
                drift_result=drift_result,
                window_meta=window_meta,
            )

            # Create alert if drift detected
            if drift_result.drift_detected:
                self._create_drift_alert(
                    run_id=run_id,
                    timestamp=timestamp,
                    drift_result=drift_result,
                )

            # Record drift metrics for observability
            app_metrics.record_drift_check(model_name=model_name)
            if drift_result.drift_detected:
                sev = self._severity_from_psi(drift_result.max_psi)
                app_metrics.record_drift_event(
                    drift_type="feature",
                    severity=sev.value,
                )

            logger.info(
                "drift_detection_completed",
                run_id=run_id,
                drift_detected=drift_result.drift_detected,
                max_psi=drift_result.max_psi,
                features_with_drift=drift_result.features_with_drift,
            )

            return drift_result

        except Exception as e:
            logger.error(
                "drift_detection_failed",
                run_id=run_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise

    def _store_drift_result(
        self,
        run_id: str,
        timestamp: datetime,
        model_name: str,
        model_version: str,
        drift_result: DriftResult,
        window_meta: dict[str, Any],
    ) -> None:
        """Store drift result in database."""
        current_start = datetime.fromisoformat(window_meta["start_time"])
        current_end = datetime.fromisoformat(window_meta["end_time"])

        feature_details = {
            fd.feature_name: fd.to_dict() for fd in drift_result.feature_drifts
        }

        db_record = DriftMetricDB(
            run_id=run_id,
            timestamp=timestamp,
            model_name=model_name,
            model_version=model_version,
            reference_window_start=None,
            reference_window_end=None,
            current_window_start=current_start,
            current_window_end=current_end,
            reference_sample_count=drift_result.reference_sample_count,
            current_sample_count=drift_result.current_sample_count,
            max_psi=drift_result.max_psi,
            avg_psi=drift_result.avg_psi,
            drift_detected=drift_result.drift_detected,
            features_with_drift=drift_result.features_with_drift,
            drift_count=len(drift_result.features_with_drift),
            feature_drift_details=feature_details,
            prediction_psi=(
                drift_result.prediction_drift.psi
                if drift_result.prediction_drift
                else None
            ),
            prediction_drift_detected=drift_result.prediction_drift_detected,
            psi_threshold=self.config.psi_threshold_critical,
            min_drift_features=self.config.min_features_for_retrain,
        )

        with Session(self.engine) as session:
            session.add(db_record)
            session.commit()

        logger.info(
            "drift_result_stored",
            run_id=run_id,
            drift_detected=drift_result.drift_detected,
        )

    def _create_drift_alert(
        self,
        run_id: str,
        timestamp: datetime,
        drift_result: DriftResult,
    ) -> None:
        """Create drift alert in database."""
        if drift_result.max_psi >= 0.25:
            severity = "high"
        elif drift_result.max_psi >= 0.2:
            severity = "medium"
        else:
            severity = "low"

        message = (
            f"Drift detected in {len(drift_result.features_with_drift)} features: "
            f"{', '.join(drift_result.features_with_drift) or 'none'}. "
            f"Max PSI: {drift_result.max_psi:.3f}, Avg PSI: {drift_result.avg_psi:.3f}"
        )
        if drift_result.prediction_drift_detected and drift_result.prediction_drift:
            message += f". Prediction PSI: {drift_result.prediction_drift.psi:.3f}"

        with Session(self.engine) as session:
            result = session.execute(
                select(DriftMetricDB.id).where(DriftMetricDB.run_id == run_id)
            )
            metric_row = result.first()
            drift_metric_id = metric_row[0] if metric_row else 0

            alert = DriftAlertDB(
                drift_metric_id=drift_metric_id,
                created_at=timestamp,
                severity=severity,
                message=message,
                features_affected=drift_result.features_with_drift,
                acknowledged=False,
                retrain_triggered=False,
            )
            session.add(alert)
            session.commit()

        logger.warning(
            "drift_alert_created",
            severity=severity,
            features_affected=drift_result.features_with_drift,
            max_psi=drift_result.max_psi,
        )

    def get_drift_summary(
        self,
        hours: int = 24,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Get drift summary for recent period."""
        settings = get_settings()
        model_name = model_name or settings.model_name

        since = datetime.now(UTC) - timedelta(hours=hours)

        with Session(self.engine) as session:
            query = (
                select(DriftMetricDB)
                .where(
                    DriftMetricDB.timestamp >= since,
                    DriftMetricDB.model_name == model_name,
                )
                .order_by(DriftMetricDB.timestamp.desc())
            )

            results = session.execute(query).scalars().all()

        if not results:
            return {
                "period_hours": hours,
                "model_name": model_name,
                "runs": 0,
                "drift_detected_count": 0,
                "latest_drift": None,
            }

        drift_detected_count = sum(1 for r in results if r.drift_detected)
        latest = results[0]

        return {
            "period_hours": hours,
            "model_name": model_name,
            "runs": len(results),
            "drift_detected_count": drift_detected_count,
            "latest_run": {
                "run_id": latest.run_id,
                "timestamp": latest.timestamp.isoformat(),
                "drift_detected": latest.drift_detected,
                "max_psi": latest.max_psi,
                "avg_psi": latest.avg_psi,
                "features_with_drift": latest.features_with_drift,
                "current_sample_count": latest.current_sample_count,
            },
            "avg_max_psi": float(np.mean([r.max_psi for r in results])),
            "avg_avg_psi": float(np.mean([r.avg_psi for r in results])),
        }

    def get_unacknowledged_alerts(self) -> list[dict[str, Any]]:
        """Get all unacknowledged drift alerts."""
        with Session(self.engine) as session:
            query = (
                select(DriftAlertDB)
                .where(DriftAlertDB.acknowledged == False)  # noqa: E712
                .order_by(DriftAlertDB.created_at.desc())
            )

            results = session.execute(query).scalars().all()

        return [
            {
                "id": alert.id,
                "created_at": alert.created_at.isoformat(),
                "severity": alert.severity,
                "message": alert.message,
                "features_affected": alert.features_affected,
            }
            for alert in results
        ]
