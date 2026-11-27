import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .predictor import measure


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class ObservationConflict(Exception):
    pass


class Monitor:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL CHECK (source IN ('replay', 'api')),
                    version TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    forecast TEXT NOT NULL,
                    actual TEXT,
                    created_at TEXT NOT NULL,
                    observed_at TEXT
                )
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        return db

    def save(self, source: str, key: dict, forecast: dict, actual: list | None = None) -> str:
        run_id = hashlib.sha256(canonical([source, forecast["version"], key]).encode()).hexdigest()[:32]
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO runs (id, source, version, target_date, forecast, created_at, actual, observed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO NOTHING
            """, (
                run_id, source, forecast["version"], forecast["date"], canonical(forecast), now(),
                canonical(actual) if actual is not None else None, now() if actual is not None else None,
            ))
        return run_id

    def observe(self, run_id: str, actual: list[int | None]) -> dict:
        data = canonical(actual)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT source, forecast, actual FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None or row["source"] != "api":
                raise LookupError("Previsão de API não encontrada.")
            if row["actual"] is not None and row["actual"] != data:
                raise ObservationConflict("Esta previsão já foi conferida com outra série de observações.")
            if row["actual"] is None:
                db.execute("UPDATE runs SET actual = ?, observed_at = ? WHERE id = ?", (data, now(), run_id))
            forecast = json.loads(row["forecast"])
        return measure(actual, forecast["rows"])

    def overview(self) -> dict:
        with closing(self.connect()) as db:
            groups = [dict(row) for row in db.execute("""
                SELECT source, version, count(*) AS forecasts, count(actual) AS evaluated
                FROM runs GROUP BY source, version ORDER BY source, version
            """)]
            latest = list(db.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 20"))
        return {
            "groups": groups,
            "recent": [{
                "id": row["id"], "source": row["source"], "version": row["version"],
                "date": row["target_date"], "created_at": row["created_at"], "observed_at": row["observed_at"],
                "metrics": measure(json.loads(row["actual"]), json.loads(row["forecast"])["rows"]) if row["actual"] else None,
            } for row in latest],
        }
