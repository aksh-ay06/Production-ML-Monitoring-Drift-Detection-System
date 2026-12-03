"""Drift monitoring configuration for NYC Yellow Taxi."""

from dataclasses import dataclass, field

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass
class DriftConfig:
    """Configuration for drift detection."""

    # Reference data
    reference_data_path: str = "data/processed/reference.csv"
    # Local cache for per-model reference artifacts and reference predictions
    reference_cache_dir: str = "data/cache/monitor"

    # Monitoring window
    window_hours: int = 24
    min_samples: int = 100

    # PSI thresholds
    psi_threshold_warning: float = 0.1
    psi_threshold_critical: float = 0.2

    # Drift trigger for retraining (from CLAUDE.md)
    min_features_for_retrain: int = 3

    # Numeric features to monitor (continuous values stored in stats)
    numeric_features: list[str] = field(
        default_factory=lambda: [
            "trip_distance",
            "trip_duration_minutes",
            "passenger_count",
            "pickup_hour",
            "pickup_day_of_week",
            "is_weekend",
            "is_rush_hour",
        ]
    )

    # Categorical features to monitor
    categorical_features: list[str] = field(
        default_factory=lambda: [
            "pickup_borough",
            "dropoff_borough",
            "RatecodeID",
            "payment_type",
        ]
    )

    # Prediction drift monitoring
    monitor_prediction_drift: bool = True
    prediction_feature_name: str = "predicted_fare"
    prediction_psi_threshold: float = 0.15

    # Database
    db_url: str | None = None

    @property
    def all_features(self) -> list[str]:
        """Get all monitored features."""
        return self.numeric_features + self.categorical_features


class DriftEnvSettings(BaseSettings):
    """Drift thresholds that can be overridden with PMMDS_DRIFT_* variables."""

    model_config = SettingsConfigDict(
        env_prefix="PMMDS_DRIFT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    psi_threshold: float = Field(default=0.2, gt=0)
    min_drift_features: int = Field(default=3, ge=1)
    current_window_hours: int = Field(default=24, ge=1)
    min_samples_required: int = Field(default=100, ge=1)
    prediction_psi_threshold: float = Field(default=0.15, gt=0)


def get_drift_config() -> DriftConfig:
    """Build the drift configuration, applying PMMDS_DRIFT_* overrides.

    Used by both the monitor and the retraining pipeline, so the two always
    agree on what counts as drift.
    """
    env = DriftEnvSettings()
    return DriftConfig(
        window_hours=env.current_window_hours,
        min_samples=env.min_samples_required,
        psi_threshold_critical=env.psi_threshold,
        min_features_for_retrain=env.min_drift_features,
        prediction_psi_threshold=env.prediction_psi_threshold,
    )
