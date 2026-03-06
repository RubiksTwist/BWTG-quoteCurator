from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA_BASE_SQL = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  stage TEXT NOT NULL,
  status TEXT NOT NULL,
  details_json TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quotes (
  id TEXT PRIMARY KEY,
  quote_text TEXT NOT NULL,
  author TEXT NOT NULL,
  source TEXT NOT NULL,
  source_url TEXT,
  language TEXT DEFAULT 'en',
  dedupe_hash TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quote_themes (
  quote_id TEXT NOT NULL,
  theme TEXT NOT NULL,
  score REAL,
  PRIMARY KEY (quote_id, theme),
  FOREIGN KEY (quote_id) REFERENCES quotes(id)
);

CREATE TABLE IF NOT EXISTS quote_scores (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  quote_id TEXT NOT NULL,
  brand TEXT NOT NULL,
  relevance_score REAL NOT NULL,
  confidence REAL,
  rationale TEXT,
  model_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  scored_at TEXT NOT NULL,
  FOREIGN KEY (quote_id) REFERENCES quotes(id)
);

CREATE TABLE IF NOT EXISTS quote_embeddings (
  quote_id TEXT PRIMARY KEY,
  embedding_model TEXT NOT NULL,
  vector_json TEXT NOT NULL,
  embedded_at TEXT NOT NULL,
  FOREIGN KEY (quote_id) REFERENCES quotes(id)
);

CREATE TABLE IF NOT EXISTS clean_audit (
  run_id TEXT NOT NULL,
  reason TEXT NOT NULL,
  count INTEGER NOT NULL,
  min_words INTEGER NOT NULL,
  max_words INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (run_id, reason)
);

CREATE TABLE IF NOT EXISTS semantic_candidates (
  run_id TEXT NOT NULL,
  quote_id TEXT NOT NULL,
  semantic_score REAL NOT NULL,
  theme TEXT,
  candidate_source TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (run_id, quote_id)
);

CREATE TABLE IF NOT EXISTS score_queue_runs (
  queue_id TEXT PRIMARY KEY,
  brand TEXT NOT NULL,
  scorer TEXT NOT NULL,
  model TEXT NOT NULL,
  candidate_source TEXT NOT NULL,
  batch_size INTEGER NOT NULL,
  status TEXT NOT NULL,
  total_items INTEGER NOT NULL,
  completed_items INTEGER NOT NULL,
  failed_items INTEGER NOT NULL,
  fallback_items INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS score_queue_items (
  queue_id TEXT NOT NULL,
  item_order INTEGER NOT NULL,
  quote_id TEXT NOT NULL,
  semantic_score REAL NOT NULL,
  status TEXT NOT NULL,
  attempts INTEGER NOT NULL,
  last_error TEXT,
  provider_done INTEGER,
  provider_done_reason TEXT,
  used_fallback INTEGER,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (queue_id, item_order)
);

CREATE TABLE IF NOT EXISTS score_queue_batches (
  batch_id TEXT PRIMARY KEY,
  queue_id TEXT NOT NULL,
  batch_no INTEGER NOT NULL,
  status TEXT NOT NULL,
  items_total INTEGER NOT NULL,
  items_done INTEGER NOT NULL,
  items_failed INTEGER NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  details_json TEXT
);
"""

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_quotes_author ON quotes(author);
CREATE INDEX IF NOT EXISTS idx_quotes_source ON quotes(source);
CREATE INDEX IF NOT EXISTS idx_quotes_candidate ON quotes(is_candidate, language, word_count);
CREATE INDEX IF NOT EXISTS idx_quotes_rejection_reason ON quotes(rejection_reason);
CREATE INDEX IF NOT EXISTS idx_scores_brand ON quote_scores(brand);
CREATE INDEX IF NOT EXISTS idx_scores_quote_brand ON quote_scores(quote_id, brand);
CREATE INDEX IF NOT EXISTS idx_scores_brand_final ON quote_scores(brand, final_score DESC);
CREATE INDEX IF NOT EXISTS idx_semantic_candidates_run ON semantic_candidates(run_id, semantic_score DESC);
CREATE INDEX IF NOT EXISTS idx_queue_items_status ON score_queue_items(queue_id, status, item_order);
CREATE INDEX IF NOT EXISTS idx_queue_batches_queue ON score_queue_batches(queue_id, batch_no);
"""

MIGRATION_COLUMNS: dict[str, dict[str, str]] = {
    "quotes": {
        "word_count": "INTEGER",
        "is_candidate": "INTEGER DEFAULT 0",
        "rejection_reason": "TEXT",
    },
    "quote_scores": {
        "semantic_score": "REAL DEFAULT 0",
        "final_score": "REAL DEFAULT 0",
        "candidate_source": "TEXT DEFAULT 'all'",
    },
}


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _column_exists(conn: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(r["name"] == column_name for r in rows)


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_BASE_SQL)

    for table_name, columns in MIGRATION_COLUMNS.items():
        for column_name, column_type in columns.items():
            if not _column_exists(conn, table_name, column_name):
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")

    conn.executescript(INDEX_SQL)
    conn.commit()


@contextmanager
def db_session(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        ensure_schema(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    with db_session(db_path):
        pass


def executemany(conn: sqlite3.Connection, sql: str, rows: Iterable[tuple]) -> None:
    conn.executemany(sql, rows)
    conn.commit()


def log_run(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    stage: str,
    status: str,
    details: dict,
    created_at: str,
) -> None:
    conn.execute(
        "INSERT INTO runs (run_id, stage, status, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, stage, status, json.dumps(details), created_at),
    )
