"""Named entity recognition with spaCy.

Usage::

    python -m spacy download en_core_web_sm
    python -m bbc_nlp.ner data/bbc-fulltext.zip --out results/entities.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bbc_nlp.data import load_bbc


def extract_entities(docs: pd.DataFrame, nlp, batch_size: int = 32) -> pd.DataFrame:
    """Run ``nlp`` over every article and return one row per entity.

    Character offsets refer to the article text exactly as loaded by
    :func:`bbc_nlp.data.load_bbc`.
    """
    rows = []
    texts = docs["text"].tolist()
    for doc_id, parsed in zip(docs["doc_id"], nlp.pipe(texts, batch_size=batch_size), strict=True):
        rows += [
            {
                "doc_id": doc_id,
                "entity": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            }
            for ent in parsed.ents
        ]
    return pd.DataFrame(rows, columns=["doc_id", "entity", "label", "start_char", "end_char"])


def main() -> None:
    import spacy

    parser = argparse.ArgumentParser(description="Extract named entities with spaCy.")
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/entities.csv"))
    parser.add_argument("--model", default="en_core_web_sm")
    args = parser.parse_args()

    entities = extract_entities(load_bbc(args.data), spacy.load(args.model))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    entities.to_csv(args.out, index=False)
    print(entities["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
