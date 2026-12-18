"""SQLite storage. The database file is the source of truth for every record.

SQLite in WAL mode lets the web server, the worker and short-lived CLI commands share
one file safely. Each thread gets its own connection.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from workbench.util import loads

MIGRATIONS: list[str] = [
    # 1: initial schema
    """
    CREATE TABLE models (
      id TEXT PRIMARY KEY,
      repo TEXT NOT NULL,
      revision TEXT NOT NULL,
      sha TEXT NOT NULL,
      name TEXT NOT NULL,
      interface TEXT,
      architecture TEXT,
      parameters INTEGER,
      license TEXT,
      gated INTEGER NOT NULL DEFAULT 0,
      pipeline_tag TEXT,
      source TEXT NOT NULL,
      metadata TEXT NOT NULL DEFAULT '{}',
      created_at REAL NOT NULL,
      UNIQUE (repo, sha)
    );
    CREATE TABLE datasets (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      version INTEGER NOT NULL,
      format TEXT NOT NULL,
      path TEXT NOT NULL,
      digest TEXT NOT NULL,
      rows INTEGER NOT NULL,
      train_rows INTEGER NOT NULL,
      eval_rows INTEGER NOT NULL,
      eval_fraction REAL NOT NULL,
      source TEXT NOT NULL,
      description TEXT NOT NULL DEFAULT '',
      created_at REAL NOT NULL,
      UNIQUE (name, version)
    );
    CREATE TABLE suites (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      version INTEGER NOT NULL,
      path TEXT NOT NULL,
      digest TEXT NOT NULL,
      items INTEGER NOT NULL,
      description TEXT NOT NULL DEFAULT '',
      created_at REAL NOT NULL,
      UNIQUE (name, version)
    );
    CREATE TABLE recipes (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL UNIQUE,
      description TEXT NOT NULL DEFAULT '',
      executor TEXT NOT NULL,
      config TEXT NOT NULL,
      providers TEXT NOT NULL,
      default_model_id TEXT,
      default_dataset_id TEXT,
      suite_id TEXT,
      revision INTEGER NOT NULL DEFAULT 1,
      created_at REAL NOT NULL,
      updated_at REAL NOT NULL
    );
    CREATE TABLE runs (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      kind TEXT NOT NULL,
      status TEXT NOT NULL,
      provider TEXT NOT NULL,
      executor TEXT NOT NULL,
      model_id TEXT,
      recipe_id TEXT,
      dataset_id TEXT,
      suite_id TEXT,
      snapshot TEXT NOT NULL,
      phase TEXT,
      progress REAL,
      cost_cap_usd REAL,
      deadline_at REAL,
      hourly_rate_usd REAL,
      cost_usd REAL,
      best_step INTEGER,
      error TEXT,
      resource_id TEXT,
      lease_owner TEXT,
      lease_expires_at REAL,
      last_seq INTEGER NOT NULL DEFAULT 0,
      heartbeat_at REAL,
      stop_requested_at REAL,
      created_at REAL NOT NULL,
      started_at REAL,
      finished_at REAL
    );
    CREATE INDEX runs_status ON runs(status);
    CREATE TABLE events (
      run_id TEXT NOT NULL,
      seq INTEGER NOT NULL,
      type TEXT NOT NULL,
      ts REAL NOT NULL,
      received_at REAL NOT NULL,
      payload TEXT NOT NULL,
      PRIMARY KEY (run_id, seq)
    );
    CREATE TABLE checkpoints (
      run_id TEXT NOT NULL,
      step INTEGER NOT NULL,
      path TEXT NOT NULL,
      eval_loss REAL,
      score REAL,
      is_best INTEGER NOT NULL DEFAULT 0,
      created_at REAL NOT NULL,
      PRIMARY KEY (run_id, step)
    );
    CREATE TABLE evaluations (
      id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL,
      target TEXT NOT NULL,
      model_id TEXT,
      source_run_id TEXT,
      checkpoint_step INTEGER,
      suite_id TEXT,
      suite_digest TEXT,
      metrics TEXT NOT NULL,
      samples TEXT NOT NULL DEFAULT '[]',
      created_at REAL NOT NULL,
      UNIQUE (run_id, target)
    );
    CREATE TABLE artifacts (
      id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL,
      kind TEXT NOT NULL,
      name TEXT NOT NULL,
      path TEXT NOT NULL,
      bytes INTEGER NOT NULL,
      sha256 TEXT NOT NULL,
      verified INTEGER NOT NULL DEFAULT 0,
      created_at REAL NOT NULL,
      UNIQUE (run_id, name)
    );
    CREATE TABLE resources (
      id TEXT PRIMARY KEY,
      provider TEXT NOT NULL,
      external_id TEXT NOT NULL,
      owner_kind TEXT NOT NULL,
      owner_id TEXT NOT NULL,
      state TEXT NOT NULL,
      hourly_rate_usd REAL,
      started_at REAL NOT NULL,
      stopped_at REAL,
      details TEXT NOT NULL DEFAULT '{}',
      UNIQUE (provider, external_id)
    );
    CREATE TABLE deployments (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      provider TEXT NOT NULL,
      status TEXT NOT NULL,
      model_id TEXT,
      source_run_id TEXT,
      checkpoint_step INTEGER,
      hf_repo TEXT,
      adapter_repo TEXT,
      endpoint_url TEXT,
      api_key TEXT,
      resource_id TEXT,
      config TEXT NOT NULL DEFAULT '{}',
      error TEXT,
      created_at REAL NOT NULL,
      stopped_at REAL
    );
    CREATE TABLE publications (
      id TEXT PRIMARY KEY,
      run_id TEXT NOT NULL,
      checkpoint_step INTEGER,
      repo TEXT NOT NULL,
      revision TEXT,
      private INTEGER NOT NULL DEFAULT 1,
      status TEXT NOT NULL,
      error TEXT,
      created_at REAL NOT NULL
    );
    """,
]


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self.migrate()

    def connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            self._local.connection = connection
        return connection

    def migrate(self) -> None:
        connection = self.connection()
        connection.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        row = connection.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
        current = row["v"] or 0
        for index, script in enumerate(MIGRATIONS, 1):
            if index <= current:
                continue
            with self.transaction() as tx:
                for statement in script.split(";"):
                    if statement.strip():
                        tx.execute(statement)
                tx.execute("INSERT INTO schema_version (version) VALUES (?)", (index,))

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connection()
        with self._write_lock:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            else:
                connection.execute("COMMIT")

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._write_lock:
            return self.connection().execute(sql, params)

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        row = self.connection().execute(sql, params).fetchone()
        return row_dict(row) if row else None

    def all(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        return [row_dict(row) for row in self.connection().execute(sql, params).fetchall()]

    def insert(self, table: str, values: dict[str, Any]) -> None:
        columns = ",".join(values)
        marks = ",".join("?" for _ in values)
        self.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(values.values()))

    def update(self, table: str, key: str, values: dict[str, Any], where: str = "id") -> None:
        assignments = ",".join(f"{column}=?" for column in values)
        self.execute(f"UPDATE {table} SET {assignments} WHERE {where}=?", [*values.values(), key])


JSON_COLUMNS = {"metadata", "config", "providers", "snapshot", "payload", "metrics", "samples", "details"}


def row_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for key in JSON_COLUMNS & result.keys():
        if isinstance(result[key], str):
            result[key] = loads(result[key], {})
    return result
