"""Audit and correct the subcategory names from the July 2025 submission.

The submitted ``bbc-labeled.zip`` grouped articles into sensible clusters, but
the names were attached by topic ID and landed on the wrong clusters. This
script keeps every cluster exactly as submitted, recomputes each cluster's most
distinctive terms (against its sibling clusters) and renames it with the
content-based lexicon in ``bbc_nlp.labelling``. Clusters submitted as
"Miscellaneous" mix outliers with unnamed topics, so they keep that name.

Usage:
    python scripts/audit_2025_labels.py path/to/bbc-labeled.zip

Writes:
    results/doc_subcategories.csv   one row per article, corrected label
    results/label_audit_2025.csv    old name -> new name, with evidence
"""

from __future__ import annotations

import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from bbc_nlp.labelling import MISC, name_topic

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main(labeled_zip: str) -> None:
    clusters: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    with zipfile.ZipFile(labeled_zip) as archive:
        for name in sorted(archive.namelist()):
            parts = name.strip("/").split("/")
            if len(parts) == 3 and parts[2].endswith(".txt"):
                category, old_label, filename = parts
                text = archive.read(name).decode("utf-8", errors="ignore")
                clusters[(category, old_label)].append((filename, text))

    audit_rows, doc_rows = [], []
    for category in sorted({c for c, _ in clusters}):
        keys = sorted(k for k in clusters if k[0] == category)
        corpus = [" ".join(t for _, t in clusters[k]) for k in keys]
        vectoriser = CountVectorizer(stop_words="english", min_df=1)
        counts = vectoriser.fit_transform(corpus).toarray().astype(float) + 0.5
        terms = np.array(vectoriser.get_feature_names_out())
        # Distinctiveness: each term's contribution to the KL divergence between
        # the cluster's word distribution and that of its sibling clusters.
        p_in = counts / counts.sum(axis=1, keepdims=True)
        rest = counts.sum(axis=0, keepdims=True) - counts
        p_rest = rest / rest.sum(axis=1, keepdims=True)
        weights = p_in * np.log(p_in / p_rest)

        for (cat, old_label), row in zip(keys, weights, strict=True):
            top_terms = terms[row.argsort()[::-1][:30]].tolist()
            new_label = MISC if old_label == MISC else name_topic(cat, top_terms)
            docs = clusters[(cat, old_label)]
            audit_rows.append(
                {
                    "category": cat,
                    "submitted_label": old_label,
                    "corrected_label": new_label,
                    "changed": old_label != new_label,
                    "n_docs": len(docs),
                    "top_terms": ", ".join(top_terms[:10]),
                    "example_titles": " | ".join(t.split("\n", 1)[0] for _, t in docs[:3]),
                }
            )
            doc_rows += [
                {
                    "doc_id": f"{cat}/{filename}",
                    "category": cat,
                    "subcategory": new_label,
                    "submitted_subcategory": old_label,
                }
                for filename, _ in docs
            ]

    RESULTS.mkdir(exist_ok=True)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(RESULTS / "label_audit_2025.csv", index=False)
    pd.DataFrame(doc_rows).sort_values("doc_id").to_csv(RESULTS / "doc_subcategories.csv", index=False)
    changed = audit[audit["changed"]]
    print(
        f"{len(changed)} of {len(audit)} clusters renamed "
        f"({changed['n_docs'].sum()} of {audit['n_docs'].sum()} articles)."
    )
    print(audit[["category", "submitted_label", "corrected_label", "n_docs"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bbc-labeled.zip")
