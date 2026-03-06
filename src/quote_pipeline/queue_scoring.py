from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .db import log_run
from .scoring import _compute_final_score, score_one_quote, semantic_prefilter


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_score_queue(
    conn: sqlite3.Connection,
    *,
    brand: str,
    brand_profile: dict[str, Any],
    scorer: str,
    model: str,
    candidate_source: str,
    top_k_per_theme: int,
    max_candidates: int,
    min_semantic_score: float,
    batch_size: int,
) -> dict[str, Any]:
    queue_id = str(uuid.uuid4())
    created_at = utc_now_iso()

    candidates = semantic_prefilter(
        conn,
        brand_profile,
        candidate_source=candidate_source,
        top_k_per_theme=top_k_per_theme,
        max_candidates=max_candidates,
        min_semantic_score=min_semantic_score,
        run_id=queue_id,
    )

    conn.execute(
        """
        INSERT INTO score_queue_runs (
            queue_id, brand, scorer, model, candidate_source, batch_size, status,
            total_items, completed_items, failed_items, fallback_items, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?)
        """,
        (
            queue_id,
            brand,
            scorer,
            model,
            candidate_source,
            batch_size,
            "queued",
            len(candidates),
            created_at,
            created_at,
        ),
    )

    for idx, (quote_id, semantic_score) in enumerate(candidates, start=1):
        conn.execute(
            """
            INSERT INTO score_queue_items (
                queue_id, item_order, quote_id, semantic_score, status, attempts, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)
            """,
            (queue_id, idx, quote_id, semantic_score, created_at, created_at),
        )

    conn.commit()
    return {
        "queue_id": queue_id,
        "queued": len(candidates),
    }


def _next_pending_batch(conn: sqlite3.Connection, queue_id: str, batch_size: int) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT queue_id, item_order, quote_id, semantic_score, attempts
        FROM score_queue_items
        WHERE queue_id = ? AND status = 'pending'
        ORDER BY item_order ASC
        LIMIT ?
        """,
        (queue_id, batch_size),
    ).fetchall()
    return rows


def run_score_queue(
    conn: sqlite3.Connection,
    *,
    brand: str,
    brand_profile: dict[str, Any],
    scorer: str = "ollama",
    model: str = "qwen3:30b",
    ollama_url: str = "http://127.0.0.1:11434/api/generate",
    allow_fallback: bool = False,
    candidate_source: str = "clean",
    top_k_per_theme: int = 2000,
    max_candidates: int = 8000,
    min_semantic_score: float = 0.0,
    weight_relevance: float = 0.55,
    weight_confidence: float = 0.25,
    weight_semantic: float = 0.20,
    batch_size: int = 20,
    max_retries: int = 3,
    retry_backoff_seconds: float = 1.5,
    resume_queue_id: str | None = None,
) -> dict[str, Any]:
    if resume_queue_id:
        queue_id = resume_queue_id
        row = conn.execute(
            "SELECT queue_id, batch_size FROM score_queue_runs WHERE queue_id = ?",
            (queue_id,),
        ).fetchone()
        if not row:
            raise RuntimeError(f"Queue id not found: {queue_id}")
        batch_size = int(row["batch_size"])
    else:
        init = init_score_queue(
            conn,
            brand=brand,
            brand_profile=brand_profile,
            scorer=scorer,
            model=model,
            candidate_source=candidate_source,
            top_k_per_theme=top_k_per_theme,
            max_candidates=max_candidates,
            min_semantic_score=min_semantic_score,
            batch_size=batch_size,
        )
        queue_id = str(init["queue_id"])

    conn.execute(
        "UPDATE score_queue_runs SET status = 'running', updated_at = ? WHERE queue_id = ?",
        (utc_now_iso(), queue_id),
    )
    conn.commit()

    batch_no = 0
    total_done = 0
    total_failed = 0
    total_fallback = 0

    while True:
        batch = _next_pending_batch(conn, queue_id, batch_size=batch_size)
        if not batch:
            break

        batch_no += 1
        batch_id = str(uuid.uuid4())
        started_at = utc_now_iso()
        conn.execute(
            """
            INSERT INTO score_queue_batches (
              batch_id, queue_id, batch_no, status, items_total, items_done,
              items_failed, started_at, finished_at, details_json
            ) VALUES (?, ?, ?, 'running', ?, 0, 0, ?, NULL, ?)
            """,
            (batch_id, queue_id, batch_no, len(batch), started_at, json.dumps({})),
        )

        conn.executemany(
            "UPDATE score_queue_items SET status='in_progress', updated_at=? WHERE queue_id=? AND item_order=?",
            [(started_at, queue_id, r["item_order"]) for r in batch],
        )
        conn.commit()

        batch_done = 0
        batch_failed = 0
        done_provider = 0
        for item in batch:
            quote_row = conn.execute(
                "SELECT quote_text, author FROM quotes WHERE id = ?",
                (item["quote_id"],),
            ).fetchone()
            if not quote_row:
                conn.execute(
                    """
                    UPDATE score_queue_items
                    SET status='failed', attempts=attempts+1, last_error='missing quote row', updated_at=?
                    WHERE queue_id=? AND item_order=?
                    """,
                    (utc_now_iso(), queue_id, item["item_order"]),
                )
                batch_failed += 1
                continue

            try:
                result, used_fallback = score_one_quote(
                    quote_row["quote_text"],
                    quote_row["author"],
                    brand_profile,
                    scorer=scorer,
                    model=model,
                    ollama_url=ollama_url,
                    allow_fallback=allow_fallback,
                )

                final_score = _compute_final_score(
                    float(result["relevance_score"]),
                    float(result["confidence"]),
                    float(item["semantic_score"]),
                    weight_relevance=weight_relevance,
                    weight_confidence=weight_confidence,
                    weight_semantic=weight_semantic,
                )

                conn.execute(
                    """
                    INSERT INTO quote_scores (
                      quote_id, brand, relevance_score, confidence, semantic_score, final_score,
                      rationale, model_id, candidate_source, run_id, scored_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["quote_id"],
                        brand,
                        float(result["relevance_score"]),
                        float(result["confidence"]),
                        float(item["semantic_score"]),
                        final_score,
                        str(result.get("rationale", "")),
                        str(result.get("model_id", model)),
                        candidate_source,
                        queue_id,
                        utc_now_iso(),
                    ),
                )

                for theme in result.get("themes", []):
                    conn.execute(
                        """
                        INSERT INTO quote_themes (quote_id, theme, score)
                        VALUES (?, ?, ?)
                        ON CONFLICT(quote_id, theme) DO UPDATE SET score = excluded.score
                        """,
                        (item["quote_id"], str(theme), float(result["confidence"])),
                    )

                conn.execute(
                    """
                    UPDATE score_queue_items
                    SET status='done', attempts=attempts+1, last_error=NULL,
                        provider_done=?, provider_done_reason=?, used_fallback=?, updated_at=?
                    WHERE queue_id=? AND item_order=?
                    """,
                    (
                        int(bool(result.get("provider_done", True))),
                        str(result.get("provider_done_reason", "")),
                        int(bool(used_fallback)),
                        utc_now_iso(),
                        queue_id,
                        item["item_order"],
                    ),
                )
                batch_done += 1
                if bool(result.get("provider_done", True)):
                    done_provider += 1
                if used_fallback:
                    total_fallback += 1
            except Exception as err:
                attempts = int(item["attempts"]) + 1
                if attempts >= max_retries:
                    next_status = "failed"
                    batch_failed += 1
                else:
                    next_status = "pending"
                    time.sleep(retry_backoff_seconds * attempts)

                conn.execute(
                    """
                    UPDATE score_queue_items
                    SET status=?, attempts=attempts+1, last_error=?, updated_at=?
                    WHERE queue_id=? AND item_order=?
                    """,
                    (next_status, str(err), utc_now_iso(), queue_id, item["item_order"]),
                )

            conn.commit()

        finished_at = utc_now_iso()
        conn.execute(
            """
            UPDATE score_queue_batches
            SET status=?, items_done=?, items_failed=?, finished_at=?, details_json=?
            WHERE batch_id=?
            """,
            (
                "completed" if batch_failed == 0 else "completed_with_errors",
                batch_done,
                batch_failed,
                finished_at,
                json.dumps({"provider_done": done_provider}),
                batch_id,
            ),
        )
        conn.commit()

        total_done += batch_done
        total_failed += batch_failed

    pending = conn.execute(
        "SELECT COUNT(*) FROM score_queue_items WHERE queue_id=? AND status='pending'",
        (queue_id,),
    ).fetchone()[0]
    failed = conn.execute(
        "SELECT COUNT(*) FROM score_queue_items WHERE queue_id=? AND status='failed'",
        (queue_id,),
    ).fetchone()[0]
    done = conn.execute(
        "SELECT COUNT(*) FROM score_queue_items WHERE queue_id=? AND status='done'",
        (queue_id,),
    ).fetchone()[0]

    final_status = "completed" if pending == 0 and failed == 0 else "completed_with_errors"
    conn.execute(
        """
        UPDATE score_queue_runs
        SET status=?, completed_items=?, failed_items=?, fallback_items=?, updated_at=?
        WHERE queue_id=?
        """,
        (final_status, int(done), int(failed), int(total_fallback), utc_now_iso(), queue_id),
    )

    log_run(
        conn,
        run_id=queue_id,
        stage="score_queue",
        status=final_status,
        details={
            "brand": brand,
            "scorer": scorer,
            "model": model,
            "batch_size": batch_size,
            "done": int(done),
            "failed": int(failed),
            "pending": int(pending),
            "fallbacks": int(total_fallback),
        },
        created_at=utc_now_iso(),
    )
    conn.commit()

    return {
        "queue_id": queue_id,
        "status": final_status,
        "done": int(done),
        "failed": int(failed),
        "pending": int(pending),
        "fallbacks": int(total_fallback),
        "batch_size": batch_size,
    }
