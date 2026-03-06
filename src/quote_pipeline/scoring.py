from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import uuid
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .db import log_run
from .text_utils import cosine_similarity, vectorize


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _theme_queries(brand_profile: dict[str, Any]) -> dict[str, str]:
    return {
        "hygiene": "cleanliness hygiene personal care body health",
        "water": "water conservation eco sustainability waste reduction",
        "wellness": "comfort confidence daily routine self care",
        "nature": "nature purity fresh environment",
        "brand_terms": " ".join(brand_profile.get("keywords", [])),
    }


def _load_vectors(conn: sqlite3.Connection, candidate_source: str) -> dict[str, Counter[str]]:
    if candidate_source == "clean":
        rows = conn.execute(
            """
            SELECT e.quote_id, e.vector_json
            FROM quote_embeddings e
            JOIN quotes q ON q.id = e.quote_id
            WHERE q.is_candidate = 1
            """
        ).fetchall()
    else:
        rows = conn.execute("SELECT quote_id, vector_json FROM quote_embeddings").fetchall()

    out: dict[str, Counter[str]] = {}
    for row in rows:
        out[row["quote_id"]] = Counter(json.loads(row["vector_json"]))
    return out


def semantic_prefilter(
    conn: sqlite3.Connection,
    brand_profile: dict[str, Any],
    *,
    candidate_source: str = "clean",
    top_k_per_theme: int = 2000,
    max_candidates: int = 8000,
    min_semantic_score: float = 0.0,
    run_id: str | None = None,
) -> list[tuple[str, float]]:
    vectors = _load_vectors(conn, candidate_source=candidate_source)
    if not vectors:
        return []

    best: dict[str, tuple[float, str]] = {}
    for theme, query in _theme_queries(brand_profile).items():
        qv = vectorize(query)
        scored = []
        for quote_id, vec in vectors.items():
            score = cosine_similarity(qv, vec)
            if score >= min_semantic_score:
                scored.append((quote_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        for quote_id, score in scored[:top_k_per_theme]:
            prev = best.get(quote_id)
            if not prev or score > prev[0]:
                best[quote_id] = (score, theme)

    ranked = sorted(best.items(), key=lambda x: x[1][0], reverse=True)[:max_candidates]

    if run_id:
        created_at = utc_now_iso()
        for quote_id, (score, theme) in ranked:
            conn.execute(
                """
                INSERT INTO semantic_candidates (run_id, quote_id, semantic_score, theme, candidate_source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, quote_id) DO UPDATE SET
                  semantic_score = excluded.semantic_score,
                  theme = excluded.theme,
                  candidate_source = excluded.candidate_source,
                  created_at = excluded.created_at
                """,
                (run_id, quote_id, score, theme, candidate_source, created_at),
            )

    return [(quote_id, payload[0]) for quote_id, payload in ranked]


def _heuristic_score(quote_text: str, author: str, brand_profile: dict[str, Any]) -> dict[str, Any]:
    base_terms = [t.lower() for t in brand_profile.get("keywords", [])]
    themes_map: dict[str, list[str]] = brand_profile.get("theme_terms", {})

    text = f"{quote_text} {author}".lower()
    hits = sum(1 for term in base_terms if term in text)

    theme_scores: dict[str, float] = {}
    for theme, terms in themes_map.items():
        theme_hits = sum(1 for term in terms if term.lower() in text)
        theme_scores[theme] = min(1.0, theme_hits / max(1, len(terms)))

    max_theme = max(theme_scores.values(), default=0.0)
    relevance = min(10.0, round(3.0 + hits * 1.2 + max_theme * 4.0, 2))
    confidence = min(1.0, round(0.45 + (hits * 0.05) + (max_theme * 0.3), 2))
    selected_themes = [k for k, v in theme_scores.items() if v >= 0.25][:4]

    return {
        "relevance_score": relevance,
        "confidence": confidence,
        "themes": selected_themes,
        "rationale": "Keyword/theme overlap with bidet brand profile.",
        "model_id": "heuristic-v1",
    }


def _extract_json_from_text(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise RuntimeError("Model returned empty response")

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]

    return json.loads(raw)


def _openai_score(
    quote_text: str,
    author: str,
    brand_profile: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    prompt = {
        "task": "Score quote relevance for a bidet marketing brand.",
        "brand_profile": brand_profile,
        "quote": quote_text,
        "author": author,
        "output_schema": {
            "relevance_score": "number 1-10",
            "confidence": "number 0-1",
            "themes": "array of short strings",
            "rationale": "short reason",
        },
    }

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": json.dumps(prompt)},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    content = payload["choices"][0]["message"]["content"]
    parsed = _extract_json_from_text(content)
    return {
        "relevance_score": float(parsed["relevance_score"]),
        "confidence": float(parsed["confidence"]),
        "themes": parsed.get("themes", []),
        "rationale": str(parsed.get("rationale", "")),
        "model_id": model,
    }




def _resolve_gemini_model(model: str) -> str:
    model_name = (model or '').strip()
    if model_name.startswith('models/'):
        model_name = model_name.split('/', 1)[1]

    # Google currently blocks gemini-2.0-flash for new users.
    if model_name == 'gemini-2.0-flash':
        return 'gemini-2.0-flash-lite'

    return model_name


def _compact_brand_context(brand_profile: dict[str, Any], max_keywords: int = 8, max_terms_per_theme: int = 3) -> str:
    brand_name = str(brand_profile.get("brand", "Brand")).strip() or "Brand"
    keywords = [str(k).strip().lower() for k in brand_profile.get("keywords", []) if str(k).strip()]
    keywords = keywords[:max_keywords]

    theme_terms: dict[str, list[str]] = brand_profile.get("theme_terms", {})
    compact_themes: list[str] = []
    for theme, terms in theme_terms.items():
        clean_terms = [str(t).strip().lower() for t in terms if str(t).strip()][:max_terms_per_theme]
        if clean_terms:
            compact_themes.append(f"{theme}: " + ", ".join(clean_terms))

    return (
        f"brand={brand_name}; "
        f"keywords={', '.join(keywords)}; "
        f"themes={' | '.join(compact_themes)}"
    )

def _gemini_score(
    quote_text: str,
    author: str,
    brand_profile: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    brand_context = _compact_brand_context(brand_profile)
    compact_prompt = (
        "Score quote relevance for a bidet marketing brand. "
        "Return strict JSON only with keys: relevance_score, confidence, themes, rationale. "
        "relevance_score must be number 1-10. confidence must be number 0-1. "
        f"Context: {brand_context}. "
        f"Quote: {quote_text} Author: {author}"
    )

    resolved_model = _resolve_gemini_model(model)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(resolved_model)}:generateContent"

    payload = None
    last_error: Exception | None = None
    for attempt in range(4):
        body = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": compact_prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "relevance_score": {"type": "NUMBER"},
                        "confidence": {"type": "NUMBER"},
                        "themes": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "rationale": {"type": "STRING"},
                    },
                    "required": ["relevance_score", "confidence", "themes", "rationale"],
                },
            },
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            parts = payload["candidates"][0]["content"].get("parts", [])
            text = "".join(str(part.get("text", "")) for part in parts)
            parsed = _extract_json_from_text(text)
            return {
                "relevance_score": float(parsed["relevance_score"]),
                "confidence": max(0.0, min(1.0, float(parsed["confidence"]))),
                "themes": parsed.get("themes", []),
                "rationale": str(parsed.get("rationale", "")),
                "model_id": resolved_model,
            }
        except urllib.error.HTTPError as err:
            last_error = err
            if err.code in (429, 500, 503) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as err:
            last_error = err
            if attempt < 3:
                time.sleep(1.0 + attempt)
                continue
            raise RuntimeError(f"Gemini returned invalid JSON after retries: {err}") from err

    raise RuntimeError(f"Gemini request failed after retries: {last_error}")


def _ollama_score(
    quote_text: str,
    author: str,
    brand_profile: dict[str, Any],
    model: str,
    ollama_url: str,
) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict JSON API. Return only JSON with keys: "
                "relevance_score (1-10), confidence (0-1), themes (array), rationale (short string)."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "Score quote relevance for a bidet marketing brand.",
                    "brand_context": _compact_brand_context(brand_profile),
                    "quote": quote_text,
                    "author": author,
                }
            ),
        },
    ]

    chat_url = ollama_url.replace('/api/generate', '/api/chat')
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    message = payload.get("message", {})
    raw = message.get("content", "")
    if not raw:
        raw = message.get("thinking", "")
    parsed = _extract_json_from_text(raw)

    relevance = float(parsed["relevance_score"])
    confidence = float(parsed["confidence"])
    if confidence > 1.0 and confidence <= 100.0:
        confidence = confidence / 100.0

    return {
        "relevance_score": relevance,
        "confidence": max(0.0, min(1.0, confidence)),
        "themes": parsed.get("themes", []),
        "rationale": str(parsed.get("rationale", "")),
        "model_id": model,
        "provider_done": bool(payload.get("done", True)),
        "provider_done_reason": str(payload.get("done_reason", "")),
    }


def score_one_quote(
    quote_text: str,
    author: str,
    brand_profile: dict[str, Any],
    *,
    scorer: str,
    model: str,
    ollama_url: str,
    allow_fallback: bool,
) -> tuple[dict[str, Any], bool]:
    try:
        if scorer == "openai":
            result = _openai_score(quote_text, author, brand_profile, model=model)
        elif scorer == "gemini":
            result = _gemini_score(quote_text, author, brand_profile, model=model)
        elif scorer == "ollama":
            result = _ollama_score(
                quote_text,
                author,
                brand_profile,
                model=model,
                ollama_url=ollama_url,
            )
        else:
            result = _heuristic_score(quote_text, author, brand_profile)
        return result, False
    except Exception:
        if not allow_fallback:
            raise
        return _heuristic_score(quote_text, author, brand_profile), True


def _compute_final_score(
    relevance_score: float,
    confidence: float,
    semantic_score: float,
    *,
    weight_relevance: float,
    weight_confidence: float,
    weight_semantic: float,
) -> float:
    rel_norm = max(0.0, min(1.0, relevance_score / 10.0))
    conf_norm = max(0.0, min(1.0, confidence))
    sem_norm = max(0.0, min(1.0, semantic_score))
    return round(
        (weight_relevance * rel_norm) + (weight_confidence * conf_norm) + (weight_semantic * sem_norm),
        6,
    )


def score_candidates(
    conn: sqlite3.Connection,
    brand: str,
    brand_profile: dict[str, Any],
    max_candidates: int = 8000,
    *,
    scorer: str = "heuristic",
    model: str = "qwen3:30b",
    ollama_url: str = "http://127.0.0.1:11434/api/generate",
    allow_fallback: bool = True,
    candidate_source: str = "clean",
    top_k_per_theme: int = 2000,
    min_semantic_score: float = 0.0,
    weight_relevance: float = 0.55,
    weight_confidence: float = 0.25,
    weight_semantic: float = 0.20,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    candidates = semantic_prefilter(
        conn,
        brand_profile,
        candidate_source=candidate_source,
        top_k_per_theme=top_k_per_theme,
        max_candidates=max_candidates,
        min_semantic_score=min_semantic_score,
        run_id=run_id,
    )

    inserted = 0
    fallbacks = 0
    for quote_id, semantic_score in candidates:
        row = conn.execute(
            "SELECT quote_text, author FROM quotes WHERE id = ?",
            (quote_id,),
        ).fetchone()
        if not row:
            continue

        result, used_fallback = score_one_quote(
            row["quote_text"],
            row["author"],
            brand_profile,
            scorer=scorer,
            model=model,
            ollama_url=ollama_url,
            allow_fallback=allow_fallback,
        )
        if used_fallback:
            fallbacks += 1

        final_score = _compute_final_score(
            result["relevance_score"],
            result["confidence"],
            semantic_score,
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
                quote_id,
                brand,
                result["relevance_score"],
                result["confidence"],
                semantic_score,
                final_score,
                result["rationale"],
                result["model_id"],
                candidate_source,
                run_id,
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
                (quote_id, theme, result["confidence"]),
            )
        inserted += 1

    log_run(
        conn,
        run_id=run_id,
        stage="score",
        status="completed",
        details={
            "scorer": scorer,
            "model": model,
            "candidate_source": candidate_source,
            "candidates": len(candidates),
            "inserted": inserted,
            "fallbacks": fallbacks,
            "top_k_per_theme": top_k_per_theme,
            "max_candidates": max_candidates,
            "min_semantic_score": min_semantic_score,
            "weights": {
                "relevance": weight_relevance,
                "confidence": weight_confidence,
                "semantic": weight_semantic,
            },
        },
        created_at=utc_now_iso(),
    )

    conn.commit()

    return {
        "run_id": run_id,
        "candidates": len(candidates),
        "inserted": inserted,
        "fallbacks": fallbacks,
        "scorer": scorer,
        "model": model,
    }
