import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "predictions.db"


@contextmanager
def database_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(db_path)

    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with database_connection(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                machine_type TEXT NOT NULL,
                air_temperature_k REAL NOT NULL,
                process_temperature_k REAL NOT NULL,
                rotational_speed_rpm REAL NOT NULL,
                torque_nm REAL NOT NULL,
                tool_wear_min REAL NOT NULL,
                prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
                failure_probability REAL NOT NULL,
                decision_threshold REAL NOT NULL DEFAULT 0.50
                    CHECK (decision_threshold >= 0 AND decision_threshold <= 1),
                inference_time_ms REAL NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL
            )
            """
        )

        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(prediction_logs)").fetchall()
        }

        if "decision_threshold" not in columns:
            connection.execute(
                """
                ALTER TABLE prediction_logs
                ADD COLUMN decision_threshold REAL NOT NULL DEFAULT 0.50
                CHECK (decision_threshold >= 0 AND decision_threshold <= 1)
                """
            )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at
            ON prediction_logs (created_at)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_prediction_logs_model_version
            ON prediction_logs (model_version)
            """
        )


def record_prediction(
    *,
    machine_type: str,
    air_temperature_k: float,
    process_temperature_k: float,
    rotational_speed_rpm: float,
    torque_nm: float,
    tool_wear_min: float,
    prediction: int,
    failure_probability: float,
    inference_time_ms: float,
    model_name: str,
    model_version: str,
    decision_threshold: float = 0.50,
    db_path: Path = DB_PATH,
) -> int:
    if prediction not in (0, 1):
        raise ValueError("Prediction must be either 0 or 1.")

    if not math.isfinite(failure_probability) or not 0 <= failure_probability <= 1:
        raise ValueError("Failure probability must be between 0 and 1.")

    if not math.isfinite(decision_threshold) or not 0 <= decision_threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")

    if not math.isfinite(inference_time_ms) or inference_time_ms < 0:
        raise ValueError("Inference time must be finite and non-negative.")

    initialize_database(db_path)

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO prediction_logs (
                created_at,
                machine_type,
                air_temperature_k,
                process_temperature_k,
                rotational_speed_rpm,
                torque_nm,
                tool_wear_min,
                prediction,
                failure_probability,
                decision_threshold,
                inference_time_ms,
                model_name,
                model_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                machine_type,
                air_temperature_k,
                process_temperature_k,
                rotational_speed_rpm,
                torque_nm,
                tool_wear_min,
                prediction,
                failure_probability,
                decision_threshold,
                inference_time_ms,
                model_name,
                model_version,
            ),
        )

        return int(cursor.lastrowid)


def get_prediction_history(
    *,
    limit: int = 100,
    offset: int = 0,
    db_path: Path = DB_PATH,
) -> list[dict[str, object]]:
    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    initialize_database(db_path)

    with database_connection(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT *
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

    return [dict(row) for row in rows]
