import math
from pathlib import Path

from app.storage.database import DB_PATH, database_connection, initialize_database


def get_monitoring_summary(
    db_path: Path = DB_PATH,
) -> dict[str, int | float | str | None]:
    initialize_database(db_path)

    with database_connection(db_path) as connection:
        summary = connection.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                COALESCE(SUM(prediction), 0) AS predicted_failures,
                COALESCE(AVG(inference_time_ms), 0.0) AS average_latency_ms,
                MAX(created_at) AS latest_prediction_at,
                COUNT(DISTINCT model_version) AS model_versions_observed
            FROM prediction_logs
            """
        ).fetchone()

        latencies = [
            row[0]
            for row in connection.execute(
                """
                SELECT inference_time_ms
                FROM prediction_logs
                ORDER BY inference_time_ms ASC
                """
            ).fetchall()
        ]

    total = int(summary[0])
    failures = int(summary[1])
    normal = total - failures

    if latencies:
        p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
        p95_latency = float(latencies[p95_index])
    else:
        p95_latency = 0.0

    failure_rate = (failures / total * 100) if total else 0.0

    return {
        "total_predictions": total,
        "predicted_failures": failures,
        "predicted_normal": normal,
        "failure_rate_percent": round(failure_rate, 2),
        "average_latency_ms": round(float(summary[2]), 4),
        "p95_latency_ms": round(p95_latency, 4),
        "latest_prediction_at": summary[3],
        "model_versions_observed": int(summary[4]),
    }
