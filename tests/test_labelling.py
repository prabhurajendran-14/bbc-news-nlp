import pytest

from bbc_nlp.labelling import MISC, name_topic

# Topic keywords from the July 2025 BERTopic run, with the name each should get.
# The first version named these by topic ID and got every one of them wrong.
CASES = [
    ("business", "yukos, oil, russian, gazprom, russia, rosneft, yugansk", "Oil & Energy"),
    (
        "business",
        "lse, boerse, deutsche, euronext, london, bid, exchange",
        "Stock Markets & Exchanges",
    ),
    ("business", "gm, fiat, car, sales, bmw, said, year, cars, rover", "Automotive"),
    ("sport", "england, wales, ireland, rugby, nations, game, france", "Rugby"),
    ("sport", "said, chelsea, club, arsenal, liverpool, united, league", "Football"),
    ("sport", "open, roddick, said, set, seed, australian, year, win", "Tennis"),
    ("politics", "kennedy, lib, party, election, said, people, tax, dems", "Liberal Democrats"),
    ("tech", "games, game, gaming, said, nintendo, gamers, play", "Gaming"),
]


@pytest.mark.parametrize(("category", "keywords", "expected"), CASES)
def test_topics_are_named_by_content(category, keywords, expected):
    assert name_topic(category, keywords.split(", ")) == expected


def test_generic_topic_is_miscellaneous():
    assert name_topic("business", ["said", "year", "company", "new", "mr"]) == MISC


def test_unknown_category_is_miscellaneous():
    assert name_topic("weather", ["rain", "storm"]) == MISC
