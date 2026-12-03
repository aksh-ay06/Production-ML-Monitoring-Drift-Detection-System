"""Drift, retraining and promotion metrics read from Postgres.

The monitor and retrain jobs run in their own processes (Prefect flows,
scripts), so counters they increment in memory never reach the API's
/metrics endpoint. Everything they do is recorded in Postgres, though, so the
API derives these metrics from those tables at scrape time.

The values are row counts and latest-run readings, exported as gauges: they
can go down if old rows are pruned, which a Prometheus counter must not do.
"""

import contextlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from shared.utils import get_logger
from shared.utils.metrics import format_labels

logger = get_logger(__name__)


@dataclass
class GaugeFamily:
    """One exported gauge and its samples."""

    name: str
    description: str
    labels: list[str]
    samples: list[tuple[tuple[str, ...], float]] = field(default_factory=list)

    def add(self, value: float | None, *label_values: Any) -> None:
        if value is None:
            return
        self.samples.append(
            (tuple("" if v is None else str(v) for v in label_values), float(value))
        )

    def to_prometheus(self) -> str:
        lines = [
            f"# HELP {self.name} {self.description}",
            f"# TYPE {self.name} gauge",
        ]
        for label_values, value in self.samples:
            if self.labels:
                labels = format_labels(self.labels, label_values)
                lines.append(f"{self.name}{{{labels}}} {value}")
            else:
                lines.append(f"{self.name} {value}")
        return "\n".join(lines)

    def to_dict(self) -> list[dict[str, Any]]:
        return [
            {"labels": dict(zip(self.labels, lv, strict=True)), "value": value}
            for lv, value in self.samples
        ]


def _epoch_seconds(value: Any) -> float | None:
    """Timestamp column -> unix seconds (SQLite returns ISO strings)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value.timestamp()
    return None


class OperationalMetrics:
    """Drift / retraining / promotion gauges for one scrape."""

    def __init__(self) -> None:
        self.drift_checks = GaugeFamily(
            "pmmds_drift_checks",
            "Drift checks recorded in drift_metrics",
            ["model_name"],
        )
        self.drift_checks_with_drift = GaugeFamily(
            "pmmds_drift_checks_with_drift",
            "Drift checks that detected drift",
            ["model_name"],
        )
        self.drift_last_max_psi = GaugeFamily(
            "pmmds_drift_last_max_psi",
            "Max feature PSI in the latest drift check",
            ["model_name", "model_version"],
        )
        self.drift_last_prediction_psi = GaugeFamily(
            "pmmds_drift_last_prediction_psi",
            "Prediction PSI in the latest drift check",
            ["model_name", "model_version"],
        )
        self.drift_last_drifted_features = GaugeFamily(
            "pmmds_drift_last_drifted_features",
            "Features over the PSI threshold in the latest drift check",
            ["model_name", "model_version"],
        )
        self.drift_last_detected = GaugeFamily(
            "pmmds_drift_last_detected",
            "1 if the latest drift check detected drift, else 0",
            ["model_name", "model_version"],
        )
        self.drift_last_check_timestamp = GaugeFamily(
            "pmmds_drift_last_check_timestamp_seconds",
            "Unix time of the latest drift check",
            ["model_name", "model_version"],
        )
        self.drift_alerts = GaugeFamily(
            "pmmds_drift_alerts",
            "Drift alerts recorded, by severity",
            ["severity"],
        )
        self.drift_alerts_unacknowledged = GaugeFamily(
            "pmmds_drift_alerts_unacknowledged",
            "Drift alerts not yet acknowledged, by severity",
            ["severity"],
        )
        self.retraining_runs = GaugeFamily(
            "pmmds_retraining_runs",
            "Retraining runs recorded, by trigger and status",
            ["trigger_type", "status"],
        )
        self.promotion_decisions = GaugeFamily(
            "pmmds_promotion_decisions",
            "Champion/challenger decisions, by outcome",
            ["outcome"],
        )
        self.up = GaugeFamily(
            "pmmds_operational_metrics_up",
            "1 if every operational metrics query succeeded, else 0",
            [],
        )

    @property
    def families(self) -> list[GaugeFamily]:
        return [
            self.drift_checks,
            self.drift_checks_with_drift,
            self.drift_last_max_psi,
            self.drift_last_prediction_psi,
            self.drift_last_drifted_features,
            self.drift_last_detected,
            self.drift_last_check_timestamp,
            self.drift_alerts,
            self.drift_alerts_unacknowledged,
            self.retraining_runs,
            self.promotion_decisions,
            self.up,
        ]

    def to_prometheus(self) -> str:
        return "\n\n".join(f.to_prometheus() for f in self.families) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift": {
                "checks": self.drift_checks.to_dict(),
                "checks_with_drift": self.drift_checks_with_drift.to_dict(),
                "latest": {
                    "max_psi": self.drift_last_max_psi.to_dict(),
                    "prediction_psi": self.drift_last_prediction_psi.to_dict(),
                    "drifted_features": self.drift_last_drifted_features.to_dict(),
                    "drift_detected": self.drift_last_detected.to_dict(),
                    "timestamp": self.drift_last_check_timestamp.to_dict(),
                },
                "alerts": self.drift_alerts.to_dict(),
                "alerts_unacknowledged": self.drift_alerts_unacknowledged.to_dict(),
            },
            "retraining": {
                "runs": self.retraining_runs.to_dict(),
                "promotion_decisions": self.promotion_decisions.to_dict(),
            },
            "available": bool(self.up.samples and self.up.samples[0][1] == 1.0),
        }


_DRIFT_COUNTS = text("""
    SELECT model_name,
           COUNT(*) AS checks,
           SUM(CASE WHEN drift_detected THEN 1 ELSE 0 END) AS with_drift
    FROM drift_metrics
    GROUP BY model_name
""")

_DRIFT_LATEST = text("""
    SELECT d.model_name, d.model_version, d.max_psi, d.prediction_psi,
           d.drift_count, d.drift_detected, d.timestamp
    FROM drift_metrics d
    WHERE d.id = (
        SELECT d2.id FROM drift_metrics d2
        WHERE d2.model_name = d.model_name
        ORDER BY d2.timestamp DESC, d2.id DESC
        LIMIT 1
    )
""")

_ALERTS = text("""
    SELECT severity,
           COUNT(*) AS alerts,
           SUM(CASE WHEN acknowledged THEN 0 ELSE 1 END) AS unacknowledged
    FROM drift_alerts
    GROUP BY severity
""")

_RETRAINING = text("""
    SELECT trigger_type, status, COUNT(*) AS runs
    FROM retraining_runs
    GROUP BY trigger_type, status
""")

_PROMOTIONS = text("""
    SELECT promoted, COUNT(*) AS decisions
    FROM promotion_decisions
    GROUP BY promoted
""")


async def collect_operational_metrics(db: AsyncSession) -> OperationalMetrics:
    """Query the monitoring tables. Never raises.

    A missing table (e.g. migrations not applied yet) or a database outage
    drops that group of metrics and sets ``pmmds_operational_metrics_up`` to 0,
    so /metrics keeps serving the API's own metrics.
    """
    m = OperationalMetrics()
    ok = True

    async def rows(query: Any, name: str) -> list[Any]:
        nonlocal ok
        try:
            return list((await db.execute(query)).all())
        except Exception as e:
            ok = False
            logger.warning("operational_metrics_query_failed", query=name, error=str(e))
            # A failed statement aborts the Postgres transaction: reset it so
            # the remaining queries can still run
            with contextlib.suppress(Exception):
                await db.rollback()
            return []

    for r in await rows(_DRIFT_COUNTS, "drift_counts"):
        m.drift_checks.add(r.checks, r.model_name)
        m.drift_checks_with_drift.add(r.with_drift or 0, r.model_name)

    for r in await rows(_DRIFT_LATEST, "drift_latest"):
        labels = (r.model_name, r.model_version)
        m.drift_last_max_psi.add(r.max_psi, *labels)
        m.drift_last_prediction_psi.add(r.prediction_psi, *labels)
        m.drift_last_drifted_features.add(r.drift_count, *labels)
        m.drift_last_detected.add(1.0 if r.drift_detected else 0.0, *labels)
        m.drift_last_check_timestamp.add(_epoch_seconds(r.timestamp), *labels)

    for r in await rows(_ALERTS, "drift_alerts"):
        m.drift_alerts.add(r.alerts, r.severity)
        m.drift_alerts_unacknowledged.add(r.unacknowledged or 0, r.severity)

    for r in await rows(_RETRAINING, "retraining_runs"):
        m.retraining_runs.add(r.runs, r.trigger_type, r.status)

    for r in await rows(_PROMOTIONS, "promotion_decisions"):
        m.promotion_decisions.add(r.decisions, "promoted" if r.promoted else "rejected")

    m.up.add(1.0 if ok else 0.0)
    return m
