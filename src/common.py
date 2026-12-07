"""Shared paths and small helpers."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRIVATE = DATA / "private"
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"
MODELS = ROOT / "models"

# Public (anonymized) files: safe to commit
ORDERS_PUBLIC = DATA / "orders_anonymized.csv"
REGEX_FEATURES = DATA / "features_regex.csv"
LLM_FEATURES = DATA / "features_llm.csv"
GOLD_PUBLIC = DATA / "gold_labels_public.csv"

# Private files: contain free text with client names, gitignored
ORDERS_PRIVATE = PRIVATE / "orders_with_text.csv"
MAPPINGS = PRIVATE / "id_mappings.json"
SECRET = PRIVATE / "secret.json"
LLM_CACHE = PRIVATE / "llm_cache.json"
GOLD_TODO = PRIVATE / "gold_labels_TODO.xlsx"
GOLD_DONE = PRIVATE / "gold_labels.xlsx"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines) so we don't need python-dotenv."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


for _d in (DATA, PRIVATE, RESULTS, ASSETS, MODELS):
    _d.mkdir(parents=True, exist_ok=True)
