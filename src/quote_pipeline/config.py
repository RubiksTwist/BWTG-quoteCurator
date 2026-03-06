from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_brand_profile(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
