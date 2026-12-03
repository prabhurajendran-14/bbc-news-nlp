"""Loading the BBC full-text news dataset (Greene & Cunningham, 2006)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

CATEGORIES = ("business", "entertainment", "politics", "sport", "tech")
DATASET_URL = "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip"


def _record(category: str, filename: str, raw: str) -> dict:
    # Text is kept exactly as stored so entity character offsets stay valid.
    title = raw.strip().split("\n", 1)[0].strip()
    return {
        "doc_id": f"{category}/{filename}",
        "category": category,
        "filename": filename,
        "title": title,
        "text": raw,
    }


def load_bbc(path: str | Path) -> pd.DataFrame:
    """Load the dataset from ``bbc-fulltext.zip`` or an extracted ``bbc/`` folder.

    Returns one row per article with columns ``doc_id`` (``"sport/042.txt"``),
    ``category``, ``filename``, ``title`` and ``text``, sorted by ``doc_id`` so
    every downstream step sees the documents in the same order.
    """
    path = Path(path)
    rows: list[dict] = []
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                parts = name.strip("/").split("/")
                if len(parts) < 2 or not parts[-1].endswith(".txt"):
                    continue
                category, filename = parts[-2], parts[-1]
                if category in CATEGORIES:
                    raw = archive.read(name).decode("utf-8", errors="ignore")
                    rows.append(_record(category, filename, raw))
    else:
        root = path / "bbc" if (path / "bbc").is_dir() else path
        for category in CATEGORIES:
            for file in sorted((root / category).glob("*.txt")):
                raw = file.read_text(encoding="utf-8", errors="ignore")
                rows.append(_record(category, file.name, raw))

    if not rows:
        raise FileNotFoundError(f"No BBC articles found in {path}")
    return pd.DataFrame(rows).sort_values("doc_id", ignore_index=True)
