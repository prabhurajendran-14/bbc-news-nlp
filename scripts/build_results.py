"""Build the result tables and figures from the dataset, labels and entities.

Usage:
    python scripts/build_results.py data/bbc-fulltext.zip

Reads:
    results/doc_subcategories.csv   subcategory of every article
    results/entities.csv            spaCy entities (python -m bbc_nlp.ner)
    results/evaluation/*.csv        manual spot-checks
Writes:
    results/subcategory_counts.csv
    results/media_personalities.csv
    results/april_events.csv, results/april_summaries.csv
    results/metrics.json
    docs/figures/*.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bbc_nlp.april import april_events, summarise_by_article  # noqa: E402
from bbc_nlp.data import load_bbc  # noqa: E402
from bbc_nlp.professions import extract_personalities  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
PALETTE = {
    "business": "#2563eb",
    "entertainment": "#db2777",
    "politics": "#7c3aed",
    "sport": "#059669",
    "tech": "#ea580c",
}


def plot_subcategories(counts: pd.DataFrame, path: Path) -> None:
    data = counts[counts["subcategory"] != "Miscellaneous"].sort_values(["category", "n_articles"])
    fig, ax = plt.subplots(figsize=(9, 9))
    labels = data["category"] + " · " + data["subcategory"]
    ax.barh(labels, data["n_articles"], color=data["category"].map(PALETTE))
    ax.set_xlabel("Articles")
    ax.set_title("Discovered subcategories (excluding Miscellaneous)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_jobs(people: pd.DataFrame, path: Path) -> None:
    jobs = people.loc[people["job_source"] == "context", "job"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(jobs.index, jobs.to_numpy(), color="#334155")
    ax.set_xlabel("People")
    ax.set_title("Jobs identified from context, by person", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(data_path: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    docs = load_bbc(data_path)
    labels = pd.read_csv(RESULTS / "doc_subcategories.csv")
    docs = docs.merge(labels[["doc_id", "subcategory"]], on="doc_id", how="left")

    counts = labels.groupby(["category", "subcategory"]).size().rename("n_articles").reset_index()
    counts.to_csv(RESULTS / "subcategory_counts.csv", index=False)
    plot_subcategories(counts, FIGURES / "subcategories.png")

    entities = pd.read_csv(RESULTS / "entities.csv")
    people = extract_personalities(entities, dict(zip(docs["doc_id"], docs["text"], strict=True)))
    people.to_csv(RESULTS / "media_personalities.csv", index=False)
    plot_jobs(people, FIGURES / "jobs.png")

    events = april_events(docs)
    events.to_csv(RESULTS / "april_events.csv", index=False)
    summaries = summarise_by_article(events)
    original = RESULTS / "evaluation" / "april_abstractive_summaries_2025.csv"
    if original.exists():
        summaries = summaries.merge(pd.read_csv(original), on="doc_id", how="left")
    summaries.to_csv(RESULTS / "april_summaries.csv", index=False)

    evaluation = RESULTS / "evaluation"
    subs = pd.read_csv(evaluation / "subcategory_spot_check.csv")
    jobs = pd.read_csv(evaluation / "profession_spot_check.csv")
    april = pd.read_csv(evaluation / "april_spot_check.csv")
    metrics = {
        "articles": len(docs),
        "subcategories": {
            "clusters": int(len(counts)),
            "named_clusters": int((counts["subcategory"] != "Miscellaneous").sum()),
            "articles_in_named_subcategories": int(
                counts.loc[counts["subcategory"] != "Miscellaneous", "n_articles"].sum()
            ),
            "spot_check_n": len(subs),
            "spot_check_accuracy_corrected": round(subs["corrected_ok"].mean(), 3),
            "spot_check_accuracy_as_submitted": round(subs["submitted_ok"].mean(), 3),
        },
        "media_personalities": {
            "people": len(people),
            "people_with_job_from_context": int((people["job_source"] == "context").sum()),
            "spot_check_n": len(jobs),
            "spot_check_accuracy": round((jobs["reviewer_verdict"] == "correct").mean(), 3),
        },
        "april": {
            "sentences": len(events),
            "articles": int(events["doc_id"].nunique()),
            "spot_check_n": len(april),
            "spot_check_is_april_event": round(april["is_april_event"].mean(), 3),
            "spot_check_timing_correct": round(april["timing_correct"].mean(), 3),
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/bbc-fulltext.zip")
