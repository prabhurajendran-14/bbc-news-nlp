import pandas as pd
import pytest

from bbc_nlp.professions import extract_personalities, find_role, role_to_job


def _span(text, name):
    start = text.index(name)
    return start, start + len(name)


@pytest.mark.parametrize(
    ("text", "name", "category", "job"),
    [
        ("Chancellor Gordon Brown spoke.", "Gordon Brown", "politics", "Politician"),
        ("Chelsea boss Jose Mourinho said.", "Jose Mourinho", "sport", "Coach/Manager"),
        ("Hilary Swank, the Oscar-winning actress, won.", "Hilary Swank", "entertainment", "Actor"),
        ("Man Utd boss Sir Alex Ferguson said.", "Alex Ferguson", "sport", "Coach/Manager"),
        (
            "said Jim Cardwell, president of Warner Home Video.",
            "Jim Cardwell",
            "tech",
            "Business Executive",
        ),
        ("Egyptian President Hosni Mubarak said.", "Hosni Mubarak", "business", "Politician"),
        (
            "Factory manager Herbert Stueker said.",
            "Herbert Stueker",
            "business",
            "Business Executive",
        ),
        ("Tennis star Kim Clijsters will return.", "Kim Clijsters", "sport", "Athlete"),
    ],
)
def test_role_from_context(text, name, category, job):
    found = find_role(text, *_span(text, name))
    assert found is not None
    assert role_to_job(*found, category) == job


def test_role_belonging_to_next_person_is_ignored():
    text = "guests include John Lydon, former EastEnders actress Danniella Westbrook"
    assert find_role(text, *_span(text, "John Lydon")) is None


def test_extract_personalities_groups_and_resolves_surnames():
    texts = {
        "politics/001.txt": "Chancellor Gordon Brown spoke. Mr Brown said growth was strong.",
        "sport/001.txt": "Manchester United won. Striker Wayne Rooney scored.",
    }
    entities = pd.DataFrame(
        [
            ("politics/001.txt", "Gordon Brown", "PERSON"),
            ("politics/001.txt", "Brown", "PERSON"),
            ("sport/001.txt", "Manchester United", "PERSON"),  # tagging error
            ("sport/001.txt", "Wayne Rooney", "PERSON"),
        ],
        columns=["doc_id", "entity", "label"],
    )
    entities["start_char"] = [texts[d].index(e) for d, e, _ in entities.itertuples(index=False)]
    entities["end_char"] = entities["start_char"] + entities["entity"].str.len()

    people = extract_personalities(entities, texts).set_index("person")
    assert set(people.index) == {"Gordon Brown", "Wayne Rooney"}
    assert people.at["Gordon Brown", "job"] == "Politician"
    assert people.at["Gordon Brown", "job_source"] == "context"
    assert people.at["Wayne Rooney", "job"] == "Athlete"
