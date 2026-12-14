import pandas as pd

from bbc_nlp.april import april_events, split_sentences, summarise_by_article


def _docs(*texts):
    return pd.DataFrame(
        {
            "doc_id": [f"sport/{i:03d}.txt" for i in range(len(texts))],
            "category": "sport",
            "title": "Title",
            "text": list(texts),
        }
    )


def test_extracts_dated_april_sentences_with_timing():
    events = april_events(
        _docs(
            "Title\n\nShe will run the London Marathon on 17 April. "
            "He won the title in April 2003. Nothing else happened."
        )
    )
    assert list(events["date_mention"]) == ["17 April", "April 2003"]
    assert events["day"].tolist() == [17, pd.NA]
    assert list(events["timing"]) == ["upcoming/scheduled", "past/ongoing"]


def test_skips_april_as_a_first_name():
    assert april_events(_docs("Title\n\nApril Ashley gave an interview.")).empty


def test_since_april_is_past_even_with_future_wording():
    events = april_events(_docs("Title\n\nShares would hit their highest since April 2004."))
    assert events["timing"].tolist() == ["past/ongoing"]


def test_summary_joins_sentences_per_article():
    events = april_events(_docs("Title\n\nTickets go on sale in April. The final is on 30 April."))
    summary = summarise_by_article(events)
    assert summary.loc[0, "n_april_mentions"] == 2
    assert "30 April" in summary.loc[0, "april_summary"]


def test_sentence_splitter_keeps_quotes():
    assert split_sentences('He said "yes." Then left.') == ['He said "yes."', "Then left."]
