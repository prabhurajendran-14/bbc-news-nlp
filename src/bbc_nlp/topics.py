"""Discover subcategories within each BBC category with BERTopic.

Each category is fitted once and the per-document topic assignments from that
same fit are kept. (The 2025 notebooks fitted a second time to export the
documents, in a different file order, so the topic IDs from the labelling
step no longer referred to the same clusters.) Topics are then named from
their keywords with :func:`bbc_nlp.labelling.name_topic`.

Usage::

    python -m bbc_nlp.topics data/bbc-fulltext.zip --out results/topics
    python -m bbc_nlp.topics data/bbc-fulltext.zip --fast   # no model download

``--fast`` swaps the sentence-transformer for TF-IDF + SVD embeddings, which
needs no download and is what the test suite uses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bbc_nlp.data import CATEGORIES, load_bbc
from bbc_nlp.labelling import MISC, name_topic

DEFAULT_EMBEDDING = "all-mpnet-base-v2"


def _fast_embedder(n_components: int = 100):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    return make_pipeline(
        TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2),
        TruncatedSVD(n_components=n_components, random_state=42),
        Normalizer(),
    )


def fit_category(
    texts: list[str],
    category: str,
    embedding_model=DEFAULT_EMBEDDING,
    min_topic_size: int = 15,
    nr_topics: int | None = 10,
    seed: int = 42,
) -> tuple[list[int], pd.DataFrame]:
    """Fit BERTopic to one category's articles.

    Returns the topic ID of every document (in input order) and a table of
    topics with their keywords, size and content-based name.
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    n_neighbors = max(2, min(15, len(texts) - 1))
    model = BERTopic(
        embedding_model=embedding_model,
        umap_model=UMAP(
            n_neighbors=n_neighbors,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=seed,
        ),
        hdbscan_model=HDBSCAN(
            min_cluster_size=min_topic_size,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        ),
        vectorizer_model=CountVectorizer(stop_words="english"),
        nr_topics=nr_topics,
        calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(texts)

    rows = []
    for topic_id, size in pd.Series(topics).value_counts().sort_index().items():
        keywords = [word for word, _ in (model.get_topic(topic_id) or [])][:30]
        label = MISC if topic_id == -1 else name_topic(category, keywords)
        rows.append(
            {
                "category": category,
                "topic_id": int(topic_id),
                "size": int(size),
                "subcategory": label,
                "keywords": ", ".join(keywords[:10]),
            }
        )
    return [int(t) for t in topics], pd.DataFrame(rows)


def discover_subcategories(
    docs: pd.DataFrame,
    embedding_model=DEFAULT_EMBEDDING,
    categories=CATEGORIES,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run :func:`fit_category` for every category.

    Returns ``(doc_labels, topic_table)``; ``doc_labels`` has ``doc_id``,
    ``category``, ``topic_id`` and ``subcategory`` for every article.
    """
    doc_frames, topic_frames = [], []
    for category in categories:
        subset = docs[docs["category"] == category].sort_values("doc_id")
        if subset.empty:
            continue
        embedder = embedding_model() if callable(embedding_model) else embedding_model
        topics, table = fit_category(subset["text"].tolist(), category, embedder, **kwargs)
        names = dict(zip(table["topic_id"], table["subcategory"], strict=True))
        doc_frames.append(
            pd.DataFrame(
                {
                    "doc_id": subset["doc_id"].to_numpy(),
                    "category": category,
                    "topic_id": topics,
                    "subcategory": [names[t] for t in topics],
                }
            )
        )
        topic_frames.append(table)
    return pd.concat(doc_frames, ignore_index=True), pd.concat(topic_frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="bbc-fulltext.zip or extracted folder")
    parser.add_argument("--out", type=Path, default=Path("results/topics"))
    parser.add_argument("--fast", action="store_true", help="TF-IDF + SVD embeddings")
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    args = parser.parse_args()

    embedding = _fast_embedder if args.fast else args.embedding
    doc_labels, topics = discover_subcategories(load_bbc(args.data), embedding)
    args.out.mkdir(parents=True, exist_ok=True)
    doc_labels.to_csv(args.out / "doc_subcategories.csv", index=False)
    topics.to_csv(args.out / "topics.csv", index=False)
    print(topics.to_string(index=False))


if __name__ == "__main__":
    main()
