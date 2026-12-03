"""Application settings using Pydantic Settings."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration.

    Loads from environment variables with PMMDS_ prefix.
    """

    model_config = SettingsConfigDict(
        env_prefix="PMMDS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False
    api_title: str = "PMMDS Inference API"
    api_version: str = "0.1.0"

    # Database settings
    db_host: str = "localhost"
    db_port: int = 5432
    db_user: str = "pmmds"
    db_password: str = "pmmds"
    db_name: str = "pmmds"

    # MLflow settings
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "nyc-taxi-fare"
    model_alias: str = "production"
    model_fallback_to_dummy: bool = True  # Use dummy model if MLflow unavailable

    # Inference API base URL (retraining asks it to reload after a promotion)
    api_url: str = "http://localhost:8000"

    # Shared secret for admin endpoints (POST /model/reload), sent as the
    # X-Admin-Token header. Unset or empty disables those endpoints.
    admin_token: SecretStr | None = None

    # MLflow tracing of /predict requests. Traces go to mlflow_tracking_uri,
    # into this existing experiment (never created by the API).
    tracing_enabled: bool = False
    tracing_experiment_id: str | None = None

    # Spark settings
    spark_master: str = "local[*]"
    spark_driver_memory: str = "2g"
    spark_app_name: str = "pmmds-taxi"

    # Logging
    log_level: str = "INFO"
    log_json: bool = True

    @property
    def database_url(self) -> str:
        """Construct database URL."""
        return (
            f"postgresql+asyncpg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def database_url_sync(self) -> str:
        """Construct sync database URL (monitor and retrain jobs).

        The driver is explicit: SQLAlchemy 2.1 changed the default for a bare
        ``postgresql://`` URL to psycopg 3, which is not installed.
        """
        return (
            f"postgresql+psycopg2://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
