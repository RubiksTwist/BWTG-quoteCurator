from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cleaning import clean_quotes
from .config import load_brand_profile
from .db import db_session, init_db
from .exporting import export_ranked
from .indexing import build_index
from .ingest import fetch_zenquotes, insert_quotes, load_from_file
from .queue_scoring import run_score_queue
from .scoring import score_candidates
from .social_media import export_canva_bulk_csv, generate_gpt_backgrounds, run_social_canva_prep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local semantic quote pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    init_cmd = sub.add_parser("init-db", help="Initialize SQLite schema")
    init_cmd.add_argument("--db", required=True)

    ingest_cmd = sub.add_parser("ingest", help="Ingest quotes from sources")
    ingest_cmd.add_argument("--db", required=True)
    ingest_cmd.add_argument("--source", default="dataset")
    ingest_cmd.add_argument(
        "--input",
        action="append",
        default=[],
        help="Input path (can repeat). Supports .csv, .jsonl, .json, .xml, .xml.bz2",
    )
    ingest_cmd.add_argument("--zenquotes", action="store_true")
    ingest_cmd.add_argument("--zenquotes-limit", type=int, default=50)

    clean_cmd = sub.add_parser("clean", help="Apply hard filtering rules and mark candidates")
    clean_cmd.add_argument("--db", required=True)
    clean_cmd.add_argument("--min-words", type=int, default=4)
    clean_cmd.add_argument("--max-words", type=int, default=15)

    index_cmd = sub.add_parser("index", help="Build/update local semantic vectors")
    index_cmd.add_argument("--db", required=True)
    index_cmd.add_argument("--embedding-model", default="token-counter-v1")

    score_cmd = sub.add_parser("score", help="Score semantically filtered quotes")
    score_cmd.add_argument("--db", required=True)
    score_cmd.add_argument("--brand", required=True)
    score_cmd.add_argument("--brand-profile", required=True)
    score_cmd.add_argument("--candidate-source", choices=["clean", "all"], default="clean")
    score_cmd.add_argument("--top-k-per-theme", type=int, default=2000)
    score_cmd.add_argument("--max-candidates", type=int, default=8000)
    score_cmd.add_argument("--min-semantic-score", type=float, default=0.0)
    score_cmd.add_argument("--weight-relevance", type=float, default=0.55)
    score_cmd.add_argument("--weight-confidence", type=float, default=0.25)
    score_cmd.add_argument("--weight-semantic", type=float, default=0.20)
    score_cmd.add_argument("--scorer", choices=["heuristic", "openai", "gemini", "ollama"], default="ollama")
    score_cmd.add_argument("--model", default="qwen3:30b")
    score_cmd.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    score_cmd.add_argument("--no-fallback", action="store_true")

    queue_cmd = sub.add_parser("score-queue", help="Robust queued scoring with retries/resume (recommended for local LLM)")
    queue_cmd.add_argument("--db", required=True)
    queue_cmd.add_argument("--brand", required=True)
    queue_cmd.add_argument("--brand-profile", required=True)
    queue_cmd.add_argument("--resume-queue-id")
    queue_cmd.add_argument("--candidate-source", choices=["clean", "all"], default="clean")
    queue_cmd.add_argument("--top-k-per-theme", type=int, default=2000)
    queue_cmd.add_argument("--max-candidates", type=int, default=8000)
    queue_cmd.add_argument("--min-semantic-score", type=float, default=0.0)
    queue_cmd.add_argument("--weight-relevance", type=float, default=0.55)
    queue_cmd.add_argument("--weight-confidence", type=float, default=0.25)
    queue_cmd.add_argument("--weight-semantic", type=float, default=0.20)
    queue_cmd.add_argument("--scorer", choices=["heuristic", "openai", "gemini", "ollama"], default="ollama")
    queue_cmd.add_argument("--model", default="qwen3:30b")
    queue_cmd.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    queue_cmd.add_argument("--batch-size", type=int, default=20)
    queue_cmd.add_argument("--max-retries", type=int, default=3)
    queue_cmd.add_argument("--retry-backoff-seconds", type=float, default=1.5)
    queue_cmd.add_argument("--no-fallback", action="store_true")

    export_cmd = sub.add_parser("export", help="Export top scored quotes")
    export_cmd.add_argument("--db", required=True)
    export_cmd.add_argument("--brand", required=True)
    export_cmd.add_argument("--out-prefix", required=True)
    export_cmd.add_argument("--limit", type=int, default=300)
    export_cmd.add_argument("--max-words", type=int, default=15)

    img_cmd = sub.add_parser("social-generate-images", help="Generate GPT-image backgrounds from social payload")
    img_cmd.add_argument("--input", required=True, help="Path to social payload JSON")
    img_cmd.add_argument("--out-dir", required=True, help="Output directory for images and manifest")
    img_cmd.add_argument("--model", default="gpt-image-1")
    img_cmd.add_argument("--size", default="1024x1280")
    img_cmd.add_argument("--quality", default="high")
    img_cmd.add_argument("--max-items", type=int)
    img_cmd.add_argument("--sleep-seconds", type=float, default=0.8)

    canva_cmd = sub.add_parser("social-export-canva", help="Export Canva Bulk Create CSV from generated manifest")
    canva_cmd.add_argument("--manifest", required=True, help="Path to social manifest JSON")
    canva_cmd.add_argument("--out-csv", required=True, help="Output CSV path for Canva Bulk Create")


    prep_cmd = sub.add_parser("social-run-canva-prep", help="One-shot social prep: GPT-image generation + Canva CSV")
    prep_cmd.add_argument("--input", required=True, help="Path to social payload JSON")
    prep_cmd.add_argument("--out-dir", required=True, help="Output directory for images/manifest/csv")
    prep_cmd.add_argument("--model", default="gpt-image-1")
    prep_cmd.add_argument("--size", default="1024x1280")
    prep_cmd.add_argument("--quality", default="high")
    prep_cmd.add_argument("--max-items", type=int)
    prep_cmd.add_argument("--sleep-seconds", type=float, default=0.8)
    prep_cmd.add_argument("--canva-csv-name", default="canva_bulk.csv")

    return parser


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2))


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "init-db":
        init_db(args.db)
        _print({"status": "ok", "db": args.db})
        return 0

    if args.command == "ingest":
        rows = []
        for input_path in args.input:
            rows.extend(load_from_file(input_path, source=args.source))
        if args.zenquotes:
            rows.extend(fetch_zenquotes(limit=args.zenquotes_limit, source="zenquotes"))

        with db_session(args.db) as conn:
            inserted, skipped = insert_quotes(conn, rows)
        _print({"status": "ok", "loaded": len(rows), "inserted": inserted, "skipped": skipped})
        return 0

    if args.command == "clean":
        with db_session(args.db) as conn:
            result = clean_quotes(
                conn,
                min_words=args.min_words,
                max_words=args.max_words,
            )
        _print({"status": "ok", **result, "min_words": args.min_words, "max_words": args.max_words})
        return 0

    if args.command == "index":
        with db_session(args.db) as conn:
            upserts = build_index(conn, embedding_model=args.embedding_model)
        _print({"status": "ok", "upserts": upserts, "embedding_model": args.embedding_model})
        return 0

    if args.command == "score":
        profile = load_brand_profile(Path(args.brand_profile))
        with db_session(args.db) as conn:
            result = score_candidates(
                conn,
                brand=args.brand,
                brand_profile=profile,
                max_candidates=args.max_candidates,
                scorer=args.scorer,
                model=args.model,
                ollama_url=args.ollama_url,
                allow_fallback=(not args.no_fallback),
                candidate_source=args.candidate_source,
                top_k_per_theme=args.top_k_per_theme,
                min_semantic_score=args.min_semantic_score,
                weight_relevance=args.weight_relevance,
                weight_confidence=args.weight_confidence,
                weight_semantic=args.weight_semantic,
            )
        _print({"status": "ok", **result})
        return 0

    if args.command == "score-queue":
        profile = load_brand_profile(Path(args.brand_profile))
        with db_session(args.db) as conn:
            result = run_score_queue(
                conn,
                brand=args.brand,
                brand_profile=profile,
                scorer=args.scorer,
                model=args.model,
                ollama_url=args.ollama_url,
                allow_fallback=(not args.no_fallback),
                candidate_source=args.candidate_source,
                top_k_per_theme=args.top_k_per_theme,
                max_candidates=args.max_candidates,
                min_semantic_score=args.min_semantic_score,
                weight_relevance=args.weight_relevance,
                weight_confidence=args.weight_confidence,
                weight_semantic=args.weight_semantic,
                batch_size=args.batch_size,
                max_retries=args.max_retries,
                retry_backoff_seconds=args.retry_backoff_seconds,
                resume_queue_id=args.resume_queue_id,
            )
        _print({"status": "ok", **result})
        return 0

    if args.command == "export":
        with db_session(args.db) as conn:
            paths = export_ranked(
                conn,
                brand=args.brand,
                out_prefix=args.out_prefix,
                limit=args.limit,
                max_words=args.max_words,
            )
        _print({"status": "ok", **paths})
        return 0

    if args.command == "social-generate-images":
        result = generate_gpt_backgrounds(
            payload_path=args.input,
            out_dir=args.out_dir,
            model=args.model,
            size=args.size,
            quality=args.quality,
            max_items=args.max_items,
            sleep_seconds=args.sleep_seconds,
        )
        _print({"status": "ok", **result})
        return 0

    if args.command == "social-export-canva":
        result = export_canva_bulk_csv(
            manifest_path=args.manifest,
            out_csv=args.out_csv,
        )
        _print({"status": "ok", **result})
        return 0


    if args.command == "social-run-canva-prep":
        result = run_social_canva_prep(
            payload_path=args.input,
            out_dir=args.out_dir,
            model=args.model,
            size=args.size,
            quality=args.quality,
            max_items=args.max_items,
            sleep_seconds=args.sleep_seconds,
            canva_csv_name=args.canva_csv_name,
        )
        _print({"status": "ok", **result})
        return 0


    parser.print_help()
    return 1
