"""Tests for the optional model-based steps (``uv sync --extra topics --extra ner``)."""

import pytest

pytestmark = pytest.mark.models


def test_topics_fit_once_and_label_every_document():
    pytest.importorskip("bertopic")
    import random

    import pandas as pd

    from bbc_nlp.topics import _fast_embedder, discover_subcategories

    random.seed(0)
    vocab = {
        "football": "chelsea arsenal liverpool league club striker goal manager cup",
        "rugby": "rugby scrum wales ireland nations flanker try lions england",
        "tennis": "tennis seed roddick federer open set match hewitt henman",
    }
    texts, truth = [], []
    for sport, words in vocab.items():
        for _ in range(40):
            texts.append(" ".join(random.choices(words.split(), k=30)))
            truth.append(sport)
    docs = pd.DataFrame(
        {
            "doc_id": [f"sport/{i:03d}.txt" for i in range(len(texts))],
            "category": "sport",
            "text": texts,
        }
    )

    labels, topics = discover_subcategories(
        docs,
        lambda: _fast_embedder(n_components=10),
        categories=["sport"],
        min_topic_size=10,
        nr_topics=None,
    )
    assert len(labels) == len(docs)
    assert list(labels["doc_id"]) == list(docs["doc_id"])
    # Each synthetic sport should end up under its own name.
    named = (
        labels.assign(truth=truth).groupby("truth")["subcategory"].agg(lambda s: s.value_counts().idxmax())
    )
    assert named.to_dict() == {"football": "Football", "rugby": "Rugby", "tennis": "Tennis"}


def test_ner_offsets_match_text():
    spacy = pytest.importorskip("spacy")
    import pandas as pd

    from bbc_nlp.ner import extract_entities

    nlp = spacy.blank("en")
    nlp.add_pipe("entity_ruler").add_patterns(
        [{"label": "PERSON", "pattern": [{"LOWER": "gordon"}, {"LOWER": "brown"}]}]
    )
    docs = pd.DataFrame({"doc_id": ["politics/001.txt"], "text": ["Chancellor Gordon Brown spoke."]})
    entities = extract_entities(docs, nlp)
    row = entities.iloc[0]
    assert docs.loc[0, "text"][row.start_char : row.end_char] == "Gordon Brown"
