from __future__ import annotations

import json
import tempfile
from pathlib import Path

from quote_pipeline.cleaning import clean_quotes, is_noise_quote, word_count
from quote_pipeline.config import load_brand_profile
from quote_pipeline.db import db_session, init_db
from quote_pipeline.exporting import export_ranked
from quote_pipeline.indexing import build_index
from quote_pipeline.ingest import insert_quotes, load_csv, load_wikiquote_dump
from quote_pipeline.queue_scoring import run_score_queue
from quote_pipeline.scoring import score_candidates
from quote_pipeline.social_media import export_canva_bulk_csv, load_social_payload


def test_word_count_and_noise_rules() -> None:
    assert word_count("Clean water improves health.") == 4
    assert word_count("") == 0

    # Existing noise
    assert is_noise_quote("See also")
    assert is_noise_quote("[[Template:foo]]")

    # New strict filters from quality audit.
    assert is_noise_quote("Nature, [https://genius.com/...](22 October 2001)")
    assert is_noise_quote("Ralph Waldo Emerson, Nature (1836) Ch. 1, Nature")
    assert is_noise_quote("Source: Nature Cat: Nature Cat's Nature Movie Special Extraordinaire (2024)")
    assert is_noise_quote("Chapter 12, Health And Health Care, p. 290")
    assert is_noise_quote("English equivalent: Confidence begets confidence.")
    assert is_noise_quote("bad \u00E2 text")
    assert is_noise_quote("Nature - Nature and Religion")

    assert not is_noise_quote("Save water, save trees, protect tomorrow.")


def test_end_to_end_clean_score_export_with_max_words() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "quotes.db"
        out_prefix = Path(tmp) / "top_quotes"

        init_db(db_path)
        with db_session(db_path) as conn:
            rows = load_csv("data/sample_quotes.csv", source="fixture")
            rows.append(
                {
                    "id": "long-quote-id",
                    "quote_text": "This intentionally long quote should be removed because it has far more than fifteen words for social use.",
                    "author": "Long Author",
                    "source": "fixture",
                    "source_url": "https://example.com/long",
                    "language": "en",
                    "dedupe_hash": "long-hash-001",
                    "created_at": "2026-03-05T00:00:00+00:00",
                }
            )
            inserted, _ = insert_quotes(conn, rows)
            assert inserted >= 2

            clean_result = clean_quotes(conn, min_words=4, max_words=15)
            assert clean_result["candidate"] >= 1
            assert clean_result["too_long"] >= 1

            upserts = build_index(conn)
            assert upserts >= clean_result["candidate"]

            profile = load_brand_profile("data/brand_profile_bidet.json")
            score_result = score_candidates(
                conn,
                brand="bidet_marketing",
                brand_profile=profile,
                candidate_source="clean",
                top_k_per_theme=100,
                max_candidates=300,
            )
            assert score_result["inserted"] >= 1

            exported = export_ranked(
                conn,
                brand="bidet_marketing",
                out_prefix=out_prefix,
                limit=50,
                max_words=15,
            )
            items = json.loads(Path(exported["json"]).read_text(encoding="utf-8"))
            assert len(items) >= 1
            assert all(item["word_count"] <= 15 for item in items)

            scored_total = conn.execute(
                "SELECT COUNT(*) FROM quote_scores WHERE brand = 'bidet_marketing'"
            ).fetchone()[0]
            scored_from_clean = conn.execute(
                """
                SELECT COUNT(*)
                FROM quote_scores s
                JOIN quotes q ON q.id = s.quote_id
                WHERE s.brand = 'bidet_marketing' AND q.is_candidate = 1
                """
            ).fetchone()[0]
            assert scored_total == scored_from_clean


def test_queue_scoring_flow() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "quotes.db"
        init_db(db_path)

        with db_session(db_path) as conn:
            rows = load_csv("data/sample_quotes.csv", source="fixture")
            inserted, _ = insert_quotes(conn, rows)
            assert inserted >= 1
            clean_quotes(conn, min_words=4, max_words=15)
            build_index(conn)

            profile = load_brand_profile("data/brand_profile_bidet_reforestation.json")
            result = run_score_queue(
                conn,
                brand="queue_test_brand",
                brand_profile=profile,
                scorer="heuristic",
                model="heuristic-v1",
                candidate_source="clean",
                top_k_per_theme=5,
                max_candidates=6,
                batch_size=2,
                max_retries=2,
                allow_fallback=False,
            )

            assert result["done"] >= 1
            assert result["pending"] == 0

            queue_row = conn.execute(
                "SELECT status, completed_items FROM score_queue_runs WHERE queue_id = ?",
                (result["queue_id"],),
            ).fetchone()
            assert queue_row["status"] in ("completed", "completed_with_errors")
            assert queue_row["completed_items"] == result["done"]


def test_wikiquote_dump_loader() -> None:
    rows = load_wikiquote_dump("data/sample_wikiquote.xml", source="wikiquote")
    assert len(rows) >= 2
    assert all(r["author"] == "Jane Doe" for r in rows)
    assert all("wikiquote.org" in (r["source_url"] or "") for r in rows)


def test_social_manifest_and_canva_csv_export() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        payload_path = Path(tmp) / "payload.json"
        manifest_path = Path(tmp) / "manifest.json"
        csv_path = Path(tmp) / "canva_bulk.csv"

        payload = {
            "items": [
                {
                    "quote_id": "q1",
                    "theme": "tree_protection",
                    "quote_text": "Save trees, save tomorrow.",
                    "author": "A. Author",
                    "overlay_spec": {"author_text": "- A. Author"},
                    "image_prompt": "A forest background with empty center.",
                    "word_count": 4,
                }
            ]
        }
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = load_social_payload(payload_path)
        assert len(loaded) == 1

        manifest_path.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "quote_id": "q1",
                            "theme": "tree_protection",
                            "quote_text": "Save trees, save tomorrow.",
                            "author_text": "- A. Author",
                            "author": "A. Author",
                            "word_count": 4,
                            "image_file": str(Path(tmp) / "001_q1.png"),
                            "image_prompt": "A forest background with empty center.",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        result = export_canva_bulk_csv(manifest_path=manifest_path, out_csv=csv_path)
        assert result["rows"] == 1
        content = csv_path.read_text(encoding="utf-8")
        assert "quote_text" in content
        assert "Save trees, save tomorrow." in content
