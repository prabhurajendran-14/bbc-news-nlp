# BBC News NLP: subcategories, media personalities and April events

[![CI](https://github.com/prabhurajendran-14/bbc-news-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/prabhurajendran-14/bbc-news-nlp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![BERTopic](https://img.shields.io/badge/topics-BERTopic-6f42c1)
![spaCy](https://img.shields.io/badge/NER-spaCy-09A3D5?logo=spacy&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Three NLP tasks on the [BBC News dataset](http://mlg.ucd.ie/datasets/bbc.html) (2,225 articles, 2004–05, five categories):

1. **Subcategory discovery**: split each category into finer topics (business → oil & energy, M&A, aviation...; sport → football, rugby, tennis...) with BERTopic.
2. **Media personalities**: find the people in the news and say what they do (politician, actor, football manager...), with the sentence that shows it.
3. **April events**: pull out everything that happened, or was scheduled to happen, in April.

I first built this for HM Land Registry's 2025 Data Scientist technical challenge. This is a revised version. Reviewing it later, I found that the subcategory names had been attached to the wrong clusters. This version fixes that, rebuilds the other two tasks on firmer ground, and adds tests and measured accuracy. The original notebooks are kept in [`notebooks/2025-submission/`](notebooks/2025-submission/).

## Results at a glance

| Task | Output | Measured quality |
| --- | --- | --- |
| Subcategories | 32 clusters, 28 named; 1,583 of 2,225 articles in a named subcategory | **90%** of 60 sampled articles correctly labelled (vs **22%** as originally submitted) |
| Media personalities | 4,918 people; 1,890 with a job taken from the text | **88%** of 60 sampled job assignments correct |
| April events | 118 sentences from 105 articles, each tagged past or upcoming | **95%** are genuine April events; **82.5%** timing correct (40 sampled) |

Accuracy comes from manual spot-checks of random samples. Every sample, with a verdict and a note on each error, is in [`results/evaluation/`](results/evaluation/). Headline numbers are in [`results/metrics.json`](results/metrics.json).

<p align="center"><img src="docs/figures/subcategories.png" width="640" alt="Article counts per discovered subcategory"></p>

## What changed since the 2025 submission

**The subcategory names were attached to the wrong clusters.** The original notebook named topics with a hard-coded `{topic_id: name}` dictionary. It then fitted BERTopic a second time, with the files read in a different order, to export the documents. Topic IDs are only cluster indices, so the names landed on the wrong groups. For example, 172 football articles were filed as "Olympics", 151 rugby articles as "Doping" and Broadway musicals as "Music Industry". 23 of the 32 clusters (1,216 articles) had the wrong name.

The fix has two parts:

- **The submitted clusters are kept and renamed from their content.** [`scripts/audit_2025_labels.py`](scripts/audit_2025_labels.py) finds each cluster's most distinctive words against its sibling clusters, then names it with a small keyword lexicon. [`results/label_audit_2025.csv`](results/label_audit_2025.csv) lists every rename with its evidence words and example headlines.
- **The pipeline can no longer make this mistake.** [`bbc_nlp.topics`](src/bbc_nlp/topics.py) fits each category once and keeps that fit's document assignments. Topics are named by [what their keywords say](src/bbc_nlp/labelling.py), not by their index. A regression test checks the names against the original run's keywords.

**Jobs now come from the text, not the topic.** Before, everyone in a "Football" article was a "Football_Player", including managers, chairmen and politicians quoted in the story. Single-word tagging errors such as "Glasgow" and "WiFi" also counted as people. Now:

- The job is read from the words around the name, e.g. "*Chancellor* Gordon Brown", "Arsenal *boss* Arsene Wenger", "Hilary Swank, *the Oscar-winning actress*".
- Surname-only mentions ("Mr Brown") are resolved to the full name used in the same article.
- Each person's mentions vote on their job, and the evidence sentence is kept.
- People with no explicit cue are marked "inferred from topic" instead of being given a guessed job.

**April events are now specific.** Before, every article containing the string "april" went through an abstractive summariser, which usually summarised the main story rather than the April event. Now each April sentence is extracted, its day and year are parsed, it is labelled upcoming or past, and false hits such as the first name "April" are skipped. The original summaries are kept alongside for comparison.

## Pipeline

```mermaid
flowchart LR
    A[(BBC full text<br/>2,225 articles)] --> B[BERTopic per category<br/>mpnet · UMAP · HDBSCAN]
    B --> C[Name topics<br/>from keywords]
    C --> D[(doc_subcategories.csv)]
    A --> E[spaCy NER]
    E --> F[Role cues around<br/>each PERSON]
    F --> G[(media_personalities.csv)]
    A --> H[April sentence<br/>extraction + timing]
    D --> H
    H --> I[(april_events.csv<br/>april_summaries.csv)]
```

## Examples

| Person | Job (from context) | Person | Job (from context) |
| --- | --- | --- | --- |
| Gordon Brown | Politician | Jose Mourinho | Coach/Manager |
| Martin Scorsese | Film/TV Director or Producer | Jonny Wilkinson | Athlete |
| Jamie Foxx | Actor | Mikhail Khodorkovsky | Business Executive |
| Ray Charles | Musician | Dan Brown | Author |

<p align="center"><img src="docs/figures/jobs.png" width="560" alt="Number of people per job group"></p>

April events come out as one dated row each, e.g. *business/216* · upcoming · "Mr Ghosn is to become chairman and chief executive of Renault… in April."

## Run it

You need Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev                         # core install: pandas, scikit-learn, matplotlib
uv run python scripts/download_data.py      # BBC dataset -> data/ (not committed; see below)
uv run python scripts/build_results.py      # rebuild results/ and docs/figures/ from the committed labels + entities
uv run pytest                               # tests
```

To re-run the model steps from scratch, install the optional extras:

```bash
uv sync --extra topics --extra ner
uv run python -m spacy download en_core_web_sm
uv run python -m bbc_nlp.topics data/bbc-fulltext.zip --out results/topics   # BERTopic, all-mpnet-base-v2
uv run python -m bbc_nlp.ner data/bbc-fulltext.zip --out results/entities.csv
```

Add `--fast` to the topics command to use TF-IDF + SVD embeddings in place of the sentence-transformer. This needs no model download, and the tests use it. CI runs linting, the core tests on Python 3.10–3.13, and the BERTopic and spaCy tests on CPU.

## Repository layout

```text
src/bbc_nlp/
  data.py          load the dataset from the zip or a folder
  topics.py        BERTopic per category, fitted once
  labelling.py     name topics from their keywords
  ner.py           spaCy entity extraction
  professions.py   people + jobs from context, with evidence
  april.py         April sentences, dates and timing
scripts/
  download_data.py
  audit_2025_labels.py   correct the 2025 cluster names
  build_results.py       tables, figures, metrics
results/                 outputs (CSV/JSON) and evaluation/ spot-checks
notebooks/2025-submission/   original notebooks, unchanged apart from trimmed outputs
tests/
```

## Limitations

- **Miscellaneous is large in entertainment (64%) and politics (60%).** These clusters hold BERTopic's outliers plus topics too broad to name, such as general music news and day-to-day election coverage. A second pass on just those articles, or a smaller `min_topic_size`, would split them further.
- **Some cluster names are broader than their contents.** For example, "Mergers & Acquisitions" also holds company results stories. The spot-check errors show the typical cases.
- **Only 38% of people get a job from context.** Many people are mentioned without a title. The rest are labelled by topic and flagged as inferred. Systematic errors include music producers read as film producers and trade union leaders read as politicians.
- **Timing uses tense and keywords, not a parser.** Sentences that mention an upcoming event in passing ("could upset her preparations for the marathon on 17 April") can be tagged past.
- The spot-checks were judged by one reviewer (the author) against the evidence sentence or headline. They estimate accuracy; they are not a labelled test set.

## Data and licence

The code is MIT-licensed. The BBC articles are copyright the BBC and are distributed by University College Dublin for research use, so they are not included here. `scripts/download_data.py` fetches them. If you use the dataset, please cite:

> D. Greene and P. Cunningham. "Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering", *Proc. ICML 2006*.
