from __future__ import annotations

import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone

from .db import log_run
from .text_utils import tokenize

NOISE_PATTERNS = [
    re.compile(r"^see also\b", re.IGNORECASE),
    re.compile(r"^external links\b", re.IGNORECASE),
    re.compile(r"^references\b", re.IGNORECASE),
    re.compile(r"^category:", re.IGNORECASE),
    re.compile(r"^template:", re.IGNORECASE),
    re.compile(r"^file:", re.IGNORECASE),
    re.compile(r"^source:", re.IGNORECASE),
    re.compile(r"^chapter\b", re.IGNORECASE),
    re.compile(r"^ch\.\s*\d+", re.IGNORECASE),
    re.compile(r"^english equivalent:", re.IGNORECASE),
    re.compile(r"^translation:", re.IGNORECASE),
    re.compile(r"^meaning:", re.IGNORECASE),
    re.compile(r"\bvol\.\b", re.IGNORECASE),
    re.compile(r"\bp\.\s*\d+\b", re.IGNORECASE),
    re.compile(r"\{\{|\}\}"),
    re.compile(r"\[\[|\]\]"),
    re.compile(r"\[[^\]]+\]"),
    re.compile(r"https?://", re.IGNORECASE),
    re.compile(r"www\.", re.IGNORECASE),
    re.compile(r"\b(17|18|19|20)\d{2}\b"),
    re.compile(r"\b(lyrics|movie|soundtrack|paper mario|paper luigi|scroob)\b", re.IGNORECASE),
    re.compile(r"(?:\uFFFD|\u00E2|\u00C3)"),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def word_count(text: str) -> int:
    return len(tokenize(text or ""))


def _has_repeated_token_noise(text: str) -> bool:
    toks = tokenize(text)
    if not toks:
        return True

    repeat_run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            repeat_run += 1
            if repeat_run >= 3:
                return True
        else:
            repeat_run = 1

    uniq = len(set(toks))
    if len(toks) >= 8 and uniq / len(toks) < 0.45:
        return True

    return False


def _is_likely_header_or_metadata(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return True

    if len(cleaned.split()) <= 8 and (" - " in cleaned or ":" in cleaned) and not re.search(r"[.!?]", cleaned):
        return True

    if not re.match(r"^[A-Za-z]", cleaned):
        return True

    if cleaned.endswith((":", ";")):
        return True

    return False


def is_noise_quote(text: str) -> bool:
    cleaned = (text or "").strip()
    low = cleaned.lower()
    if not cleaned:
        return True
    if low.startswith("#redirect"):
        return True

    if any(p.search(cleaned) for p in NOISE_PATTERNS):
        return True
    if _is_likely_header_or_metadata(cleaned):
        return True
    if _has_repeated_token_noise(cleaned):
        return True

    return False


def _reject_reason(row: sqlite3.Row, min_words: int, max_words: int) -> str | None:
    quote_text = row["quote_text"] or ""
    author = (row["author"] or "").strip()
    source = (row["source"] or "").strip()
    language = (row["language"] or "").lower().strip()
    wc = word_count(quote_text)

    if language != "en":
        return "non_english"
    if not author or not source:
        return "missing_attribution"
    if wc < min_words:
        return "too_short"
    if wc > max_words:
        return "too_long"
    if is_noise_quote(quote_text):
        return "noise"
    return None


def clean_quotes(
    conn: sqlite3.Connection,
    *,
    min_words: int = 4,
    max_words: int = 15,
) -> dict[str, int | str]:
    run_id = str(uuid.uuid4())
    counts: Counter[str] = Counter()

    rows = conn.execute("SELECT id, quote_text, author, source, language FROM quotes").fetchall()
    updates: list[tuple[int, int, str | None, str]] = []

    for row in rows:
        wc = word_count(row["quote_text"])
        reason = _reject_reason(row, min_words=min_words, max_words=max_words)
        candidate = 0 if reason else 1
        updates.append((wc, candidate, reason, row["id"]))
        counts[reason or "candidate"] += 1

    conn.executemany(
        "UPDATE quotes SET word_count = ?, is_candidate = ?, rejection_reason = ? WHERE id = ?",
        updates,
    )
    updated = len(updates)

    created_at = utc_now_iso()
    for reason, count in counts.items():
        conn.execute(
            """
            INSERT INTO clean_audit (run_id, reason, count, min_words, max_words, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, reason, int(count), min_words, max_words, created_at),
        )

    log_run(
        conn,
        run_id=run_id,
        stage="clean",
        status="completed",
        details={
            "total": updated,
            "candidate": int(counts.get("candidate", 0)),
            "too_short": int(counts.get("too_short", 0)),
            "too_long": int(counts.get("too_long", 0)),
            "noise": int(counts.get("noise", 0)),
            "non_english": int(counts.get("non_english", 0)),
            "missing_attribution": int(counts.get("missing_attribution", 0)),
            "min_words": min_words,
            "max_words": max_words,
        },
        created_at=created_at,
    )

    return {
        "run_id": run_id,
        "total": updated,
        "candidate": int(counts.get("candidate", 0)),
        "too_short": int(counts.get("too_short", 0)),
        "too_long": int(counts.get("too_long", 0)),
        "noise": int(counts.get("noise", 0)),
        "non_english": int(counts.get("non_english", 0)),
        "missing_attribution": int(counts.get("missing_attribution", 0)),
    }
