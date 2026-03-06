from __future__ import annotations

import bz2
import csv
import json
import re
import sqlite3
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .text_utils import dedupe_hash, normalize_text


WIKI_BULLET_RE = re.compile(r"^\*+\s*(.+)$")
WIKI_LINK_RE = re.compile(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]")
WIKI_TEMPLATE_RE = re.compile(r"\{\{[^}]+\}\}")
WIKI_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.IGNORECASE)
WIKI_TAG_RE = re.compile(r"<[^>]+>")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_row(row: dict, source: str) -> dict | None:
    quote_text = normalize_text(row.get("quote") or row.get("quote_text") or row.get("content") or "")
    author = normalize_text(row.get("author") or row.get("quoteAuthor") or row.get("a") or "")
    source_url = normalize_text(row.get("source_url") or row.get("sourceUrl") or "")
    language = normalize_text(row.get("language") or "en") or "en"

    if not quote_text or not author:
        return None
    if not source and not source_url:
        return None

    return {
        "id": str(uuid.uuid4()),
        "quote_text": quote_text,
        "author": author,
        "source": source,
        "source_url": source_url or None,
        "language": language,
        "dedupe_hash": dedupe_hash(quote_text),
        "created_at": utc_now_iso(),
    }


def _clean_wiki_text(text: str) -> str:
    text = WIKI_REF_RE.sub("", text)
    text = WIKI_TEMPLATE_RE.sub("", text)
    text = WIKI_LINK_RE.sub(r"\1", text)
    text = WIKI_TAG_RE.sub("", text)
    text = text.replace("''", "")
    return normalize_text(text)


def _extract_quotes_from_wiki_page(page_text: str) -> list[str]:
    out: list[str] = []
    for line in page_text.splitlines():
        matched = WIKI_BULLET_RE.match(line.strip())
        if not matched:
            continue
        cleaned = _clean_wiki_text(matched.group(1))
        # Keep plausible quotes; avoid tiny fragments and metadata bullets.
        if len(cleaned.split()) < 5:
            continue
        if cleaned.lower().startswith(("see also", "external links", "references")):
            continue
        out.append(cleaned)
    return out


def _looks_like_person_title(title: str) -> bool:
    if not title:
        return False
    bad_prefixes = ("Category:", "Template:", "File:", "Wikiquote:", "Help:", "Portal:")
    if title.startswith(bad_prefixes):
        return False
    return ":" not in title


def load_wikiquote_dump(path: str | Path, source: str) -> list[dict]:
    path = Path(path)
    opener = bz2.open if path.suffix.lower() == ".bz2" else open
    out: list[dict] = []

    with opener(path, "rb") as stream:
        context = ET.iterparse(stream, events=("end",))
        for _, elem in context:
            if not elem.tag.endswith("page"):
                continue

            title = ""
            page_text = ""
            for child in elem.iter():
                if child.tag.endswith("title") and child.text:
                    title = child.text.strip()
                if child.tag.endswith("text") and child.text:
                    page_text = child.text

            if _looks_like_person_title(title) and page_text:
                source_url = f"https://en.wikiquote.org/wiki/{title.replace(' ', '_')}"
                for quote in _extract_quotes_from_wiki_page(page_text):
                    row = _normalize_row(
                        {
                            "quote_text": quote,
                            "author": title,
                            "source_url": source_url,
                            "language": "en",
                        },
                        source=source,
                    )
                    if row:
                        out.append(row)

            elem.clear()

    return out


def load_csv(path: str | Path, source: str) -> list[dict]:
    out: list[dict] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            normalized = _normalize_row(row, source)
            if normalized:
                out.append(normalized)
    return out


def load_json(path: str | Path, source: str) -> list[dict]:
    out: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        payload = payload.get("data", [])
    if not isinstance(payload, list):
        return out
    for row in payload:
        if not isinstance(row, dict):
            continue
        normalized = _normalize_row(row, source)
        if normalized:
            out.append(normalized)
    return out


def load_jsonl(path: str | Path, source: str) -> list[dict]:
    out: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            normalized = _normalize_row(row, source)
            if normalized:
                out.append(normalized)
    return out


def load_from_file(path: str | Path, source: str) -> list[dict]:
    path = Path(path)
    name = path.name.lower()

    if name.endswith(".xml") or name.endswith(".xml.bz2"):
        return load_wikiquote_dump(path, source=source)
    if name.endswith(".csv"):
        return load_csv(path, source=source)
    if name.endswith(".jsonl") or name.endswith(".ndjson"):
        return load_jsonl(path, source=source)
    if name.endswith(".json"):
        return load_json(path, source=source)
    if name.endswith(".parquet"):
        raise RuntimeError(
            "Parquet input requires conversion to CSV/JSONL first (or add duckdb/pyarrow support)."
        )

    raise ValueError(f"Unsupported input format: {path}")


def fetch_zenquotes(limit: int = 50, source: str = "zenquotes") -> list[dict]:
    url = "https://zenquotes.io/api/quotes"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    out: list[dict] = []
    for row in payload[:limit]:
        mapped = {
            "quote_text": row.get("q", ""),
            "author": row.get("a", ""),
            "source_url": "https://zenquotes.io/",
            "language": "en",
        }
        normalized = _normalize_row(mapped, source)
        if normalized:
            out.append(normalized)
    return out


def insert_quotes(conn: sqlite3.Connection, rows: Iterable[dict]) -> tuple[int, int]:
    inserted = 0
    skipped = 0
    sql = """
    INSERT INTO quotes (id, quote_text, author, source, source_url, language, dedupe_hash, created_at)
    VALUES (:id, :quote_text, :author, :source, :source_url, :language, :dedupe_hash, :created_at)
    ON CONFLICT(dedupe_hash) DO NOTHING
    """
    cur = conn.cursor()
    for row in rows:
        cur.execute(sql, row)
        if cur.rowcount:
            inserted += 1
        else:
            skipped += 1
    conn.commit()
    return inserted, skipped
