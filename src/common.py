"""Shared paths and small helpers."""
from __future__ import annotations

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

# Private files: contain free text with client names, gitignored
ORDERS_PRIVATE = PRIVATE / "orders_with_text.csv"
MAPPINGS = PRIVATE / "id_mappings.json"
SECRET = PRIVATE / "secret.json"


for _d in (DATA, PRIVATE, RESULTS, ASSETS, MODELS):
    _d.mkdir(parents=True, exist_ok=True)
