from __future__ import annotations

import base64
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import error, request


def _slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", (value or "").strip().lower())
    value = value.strip("-")
    return value or "item"


def load_social_payload(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data and isinstance(data["items"], list):
        return data["items"]
    if isinstance(data, list):
        return data
    raise ValueError("Invalid payload format: expected {'items': [...]} or list")


def generate_gpt_backgrounds(
    payload_path: str | Path,
    out_dir: str | Path,
    model: str = "gpt-image-1",
    size: str = "1024x1280",
    quality: str = "high",
    api_key_env: str = "OPENAI_API_KEY",
    max_items: int | None = None,
    sleep_seconds: float = 0.8,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} is not set")

    items = load_social_payload(payload_path)
    if max_items is not None:
        items = items[: max(0, max_items)]

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        prompt = str(item.get("image_prompt") or "").strip()
        if not prompt:
            continue

        body = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
        }
        req = request.Request(
            "https://api.openai.com/v1/images/generations",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Image generation failed ({exc.code}): {details}") from exc

        data = payload.get("data") or []
        if not data:
            raise RuntimeError("Image generation returned no data")

        b64 = data[0].get("b64_json")
        if not b64:
            raise RuntimeError("Image generation returned no b64_json content")

        quote_id = str(item.get("quote_id") or f"item-{idx}")
        theme = str(item.get("theme") or "theme")
        fname = f"{idx:03d}_{_slugify(theme)}_{_slugify(quote_id)}.png"
        file_path = out_root / fname
        file_path.write_bytes(base64.b64decode(b64))

        overlay = item.get("overlay_spec") or {}
        manifest.append(
            {
                "quote_id": quote_id,
                "theme": theme,
                "quote_text": item.get("quote_text", ""),
                "author": item.get("author", ""),
                "author_text": overlay.get("author_text", f"- {item.get('author', '')}"),
                "word_count": item.get("word_count"),
                "image_prompt": prompt,
                "image_file": str(file_path.resolve()),
            }
        )

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps({"items": manifest}, indent=2), encoding="utf-8")
    return {
        "generated": len(manifest),
        "manifest": str(manifest_path),
        "out_dir": str(out_root.resolve()),
    }


def export_canva_bulk_csv(
    manifest_path: str | Path,
    out_csv: str | Path,
) -> dict[str, Any]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) and "items" in data else data
    if not isinstance(items, list):
        raise ValueError("Invalid manifest format")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "quote_id",
        "theme",
        "quote_text",
        "author_text",
        "author",
        "word_count",
        "image_file",
        "image_prompt",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in items:
            overlay = item.get("overlay_spec") if isinstance(item, dict) else {}
            row = {k: item.get(k, "") for k in fields}
            if not row["author_text"] and isinstance(overlay, dict):
                row["author_text"] = overlay.get("author_text", "")
            if not row["author_text"] and row["author"]:
                row["author_text"] = f"- {row['author']}"
            writer.writerow(row)

    return {"rows": len(items), "csv": str(out_path.resolve())}


def run_social_canva_prep(
    payload_path: str | Path,
    out_dir: str | Path,
    model: str = "gpt-image-1",
    size: str = "1024x1280",
    quality: str = "high",
    max_items: int | None = None,
    sleep_seconds: float = 0.8,
    canva_csv_name: str = "canva_bulk.csv",
) -> dict[str, Any]:
    generated = generate_gpt_backgrounds(
        payload_path=payload_path,
        out_dir=out_dir,
        model=model,
        size=size,
        quality=quality,
        max_items=max_items,
        sleep_seconds=sleep_seconds,
    )
    csv_path = Path(out_dir) / canva_csv_name
    exported = export_canva_bulk_csv(
        manifest_path=generated["manifest"],
        out_csv=csv_path,
    )
    return {
        "generated": generated["generated"],
        "manifest": generated["manifest"],
        "csv": exported["csv"],
        "rows": exported["rows"],
        "out_dir": generated["out_dir"],
    }
