# Quote Pipeline (v1)

Local Python CLI to build a semantic quote database for marketing workflows.

## Features
- SQLite canonical quote store with provenance and scoring history
- Stage 1 hard filter (`clean`) with strict social-length guard (`<=15` words by default)
- Stage 2 semantic prefilter from candidate quotes only
- Stage 3 AI/local relevance scoring with weighted final rank
- Robust queued scoring (`score-queue`) with retries, resume, and per-batch tracking
- Ingestion from CSV/JSONL/JSON and Wikiquote XML dumps (`.xml`, `.xml.bz2`)
- CSV/JSON exports for campaign use

## Command flow (3-stage filter)
1. Initialize schema:
   - `python main.py init-db --db data/quotes.db`
2. Ingest source data:
   - `python main.py ingest --db data/quotes.db --source wikiquote --input data/enwikiquote-latest-pages-articles.xml.bz2`
3. Stage 1 hard filtering:
   - `python main.py clean --db data/quotes.db --min-words 4 --max-words 15`
4. Build vectors:
   - `python main.py index --db data/quotes.db`
5. Queue scoring (recommended for local qwen):
   - `python main.py score-queue --db data/quotes.db --brand bidet_reforestation --brand-profile data/brand_profile_bidet_reforestation.json --scorer ollama --model qwen3:30b --batch-size 20 --max-retries 3`
6. Export top social quotes:
   - `python main.py export --db data/quotes.db --brand bidet_reforestation --out-prefix exports/bidet_social_top --limit 300 --max-words 15`

## Canva + GPT-image workflow
1. Build a social payload (example already created):
   - `exports/social_seed_3_canva_payload.json`
2. Generate background images via GPT-image:
   - `python main.py social-generate-images --input exports/social_seed_3_canva_payload.json --out-dir exports/social_seed_3_assets --model gpt-image-1 --size 1024x1280 --quality high --max-items 3`
3. Export Canva Bulk Create CSV:
   - `python main.py social-export-canva --manifest exports/social_seed_3_assets/manifest.json --out-csv exports/social_seed_3_assets/canva_bulk.csv`

Or run one command for steps 2+3:
- `python main.py social-run-canva-prep --input exports/social_seed_3_canva_payload.json --out-dir exports/social_seed_3_assets --model gpt-image-1 --size 1024x1280 --quality high --max-items 3`

4. In Canva:
   - Open your quote template and launch Bulk Create.
   - Upload `canva_bulk.csv`.
   - Map fields: `quote_text`, `author_text`, and `image_file` to template elements.
   - Generate designs and export PNG/JPG.

Notes:
- Set `OPENAI_API_KEY` before `social-generate-images`.
- `image_file` is an absolute local path for desktop workflows.
- If your Canva setup requires hosted image URLs, add an upload/hosting step and replace `image_file` with public URLs.

## Resume queue
- If interrupted, resume by queue id:
  - `python main.py score-queue --db data/quotes.db --brand bidet_reforestation --brand-profile data/brand_profile_bidet_reforestation.json --resume-queue-id <queue_id>`

## Ingest notes
- `ingest --input` can be repeated.
- Supports: `.csv`, `.jsonl`, `.ndjson`, `.json`, `.xml`, `.xml.bz2`.
- Parquet should be converted to CSV/JSONL first.

## Scoring notes
- `score` stores semantic score and weighted final score.
- Default ranking weights:
  - relevance: `0.55`
  - confidence: `0.25`
  - semantic: `0.20`
- Local qwen via Ollama is supported and tracked per batch in queue tables.
