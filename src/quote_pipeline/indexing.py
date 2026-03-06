from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from .text_utils import vectorize


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_index(conn: sqlite3.Connection, embedding_model: str = "token-counter-v1") -> int:
    rows = conn.execute("SELECT id, quote_text FROM quotes").fetchall()
    upserts = 0

    for row in rows:
        vec = vectorize(row["quote_text"])
        payload = json.dumps(dict(vec), sort_keys=True)
        conn.execute(
            """
            INSERT INTO quote_embeddings (quote_id, embedding_model, vector_json, embedded_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(quote_id) DO UPDATE SET
              embedding_model=excluded.embedding_model,
              vector_json=excluded.vector_json,
              embedded_at=excluded.embedded_at
            """,
            (row["id"], embedding_model, payload, utc_now_iso()),
        )
        upserts += 1

    conn.commit()
    return upserts
