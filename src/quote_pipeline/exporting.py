from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path


def export_ranked(
    conn: sqlite3.Connection,
    brand: str,
    out_prefix: str | Path,
    limit: int = 300,
    max_words: int = 15,
) -> dict[str, str]:
    rows = conn.execute(
        """
        SELECT
          q.id,
          q.quote_text,
          q.word_count,
          q.author,
          q.source,
          q.source_url,
          s.relevance_score,
          s.confidence,
          s.semantic_score,
          s.final_score,
          s.rationale,
          s.model_id,
          s.candidate_source,
          s.run_id,
          s.scored_at
        FROM quote_scores s
        JOIN quotes q ON q.id = s.quote_id
        WHERE s.brand = ?
          AND COALESCE(q.word_count, 9999) <= ?
        ORDER BY s.final_score DESC, s.relevance_score DESC, s.confidence DESC
        LIMIT ?
        """,
        (brand, max_words, limit),
    ).fetchall()

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = str(out_prefix.with_suffix(".csv"))
    json_path = str(out_prefix.with_suffix(".json"))

    csv_columns = [
        "id",
        "quote_text",
        "word_count",
        "author",
        "source",
        "source_url",
        "relevance_score",
        "confidence",
        "semantic_score",
        "final_score",
        "rationale",
        "model_id",
        "candidate_source",
        "run_id",
        "scored_at",
    ]

    with Path(csv_path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))

    with Path(json_path).open("w", encoding="utf-8") as f:
        json.dump([dict(r) for r in rows], f, indent=2)

    return {"csv": csv_path, "json": json_path, "count": str(len(rows))}
