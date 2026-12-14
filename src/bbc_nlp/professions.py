"""Identify media personalities and their jobs from PERSON entities.

The first version of this project (2025) gave every person the job implied by their article's
subcategory, so a football manager or a politician quoted in a sports story
became a "Football_Player". Here the job comes from the words around the
name, the way a reader would work it out:

* a title or role just before the name: "Chancellor Gordon Brown",
  "singer Joss Stone", "Arsenal boss Arsene Wenger"
* an appositive just after it: "Hilary Swank, the Oscar-winning actress,"

Mentions are grouped by person (surname-only mentions are resolved to the full
name used in the same article), each person's job is decided by a majority
vote over their cues, and the cue text is kept as evidence. People with no
explicit cue fall back to the domain of the articles they appear in, and are
marked as such.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd

# Role phrase -> job group. Longer phrases are matched first.
ROLE_GROUPS: dict[str, str] = {
    # Politics
    "prime minister": "Politician",
    "chancellor": "Politician",
    "home secretary": "Politician",
    "foreign secretary": "Politician",
    "secretary": "Politician",
    "minister": "Politician",
    "mp": "Politician",
    "mep": "Politician",
    "tory leader": "Politician",
    "leader": "Politician",
    "president": "Politician",
    "senator": "Politician",
    "lord": "Politician",
    "spokesman": "Spokesperson",
    "spokeswoman": "Spokesperson",
    # Music
    "singer": "Musician",
    "rapper": "Musician",
    "guitarist": "Musician",
    "drummer": "Musician",
    "musician": "Musician",
    "composer": "Musician",
    "frontman": "Musician",
    "songwriter": "Musician",
    "co-star": "Actor",
    "star": "Celebrity",
    # Film, TV, stage
    "actress": "Actor",
    "actor": "Actor",
    "comedian": "Comedian",
    "director": "Film/TV Director or Producer",
    "film-maker": "Film/TV Director or Producer",
    "producer": "Film/TV Director or Producer",
    "presenter": "TV/Radio Presenter",
    "host": "TV/Radio Presenter",
    "dj": "TV/Radio Presenter",
    "broadcaster": "TV/Radio Presenter",
    "author": "Author",
    "writer": "Author",
    "novelist": "Author",
    "playwright": "Author",
    "poet": "Author",
    # Sport
    "manager": "Coach/Manager",
    "boss": "Coach/Manager",
    "coach": "Coach/Manager",
    "striker": "Athlete",
    "midfielder": "Athlete",
    "defender": "Athlete",
    "goalkeeper": "Athlete",
    "keeper": "Athlete",
    "captain": "Athlete",
    "winger": "Athlete",
    "fly-half": "Athlete",
    "flanker": "Athlete",
    "prop": "Athlete",
    "lock": "Athlete",
    "centre": "Athlete",
    "sprinter": "Athlete",
    "runner": "Athlete",
    "champion": "Athlete",
    "seed": "Athlete",
    "player": "Athlete",
    # Business, tech, other
    "vice president": "Business Executive",
    "vice-president": "Business Executive",
    "general secretary": "Trade Union/Organisation Official",
    "chief executive": "Business Executive",
    "chairman": "Business Executive",
    "chairwoman": "Business Executive",
    "founder": "Business Executive",
    "boss of": "Business Executive",
    "executive": "Business Executive",
    "analyst": "Analyst/Economist",
    "economist": "Analyst/Economist",
    "governor": "Central Banker",
    "judge": "Judge/Lawyer",
    "lawyer": "Judge/Lawyer",
    "prosecutor": "Judge/Lawyer",
    "correspondent": "Journalist",
    "editor": "Journalist",
    "journalist": "Journalist",
    "columnist": "Journalist",
    "prince": "Royalty",
    "princess": "Royalty",
    "queen": "Royalty",
}

# Fallback when no explicit cue is found: the domain of the person's articles.
DOMAIN_FALLBACK = {
    "politics": "Politician (inferred from topic)",
    "sport": "Sportsperson (inferred from topic)",
    "entertainment": "Entertainment figure (inferred from topic)",
    "business": "Business figure (inferred from topic)",
    "tech": "Technology figure (inferred from topic)",
}

_roles_by_length = sorted(ROLE_GROUPS, key=len, reverse=True)
_ROLE = r"(?:" + "|".join(re.escape(r) for r in _roles_by_length) + r")"
# Role words right before the name, allowing a few modifiers in between
# ("Arsenal boss", "former Labour minister", "Oscar-winning actress").
BEFORE = re.compile(
    r"\b(" + _ROLE + r")(?:\s+of\s+[A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*)*)?"
    r"\s*,?(?:\s+(?:Sir|Dame|Dr|Lord|Lady))?\s*$",
    re.I,
)
# Appositive right after the name: ", the singer," / ", 45, chief executive of".
AFTER = re.compile(
    r"^\s*,\s*(?:\d{1,3},\s*)?(?:the|a|an|its|their|his|her)?\s*"
    r"(?:(?!who\b|which\b|that\b|said\b|says\b|has\b|had\b|is\b|was\b|and\b)[\w'-]+\s+){0,3}?"
    r"(" + _ROLE + r")\b(?!\s+(?-i:[A-Z]))",  # not "..., actress Jane Doe": that role is hers
    re.I,
)
_NAME_OK = re.compile(r"^[A-Z][\w'.-]+(?:\s+(?:[A-Z][\w'.-]+|de|van|von|da|di|le))*$")
_HONORIFIC = re.compile(r"^(?:Mr|Mrs|Ms|Miss|Dr|Sir|Dame|Lord|Lady)\.?\s+")
# Tokens that show a "PERSON" is really a club, party or group.
_NOT_A_PERSON = {
    "united",
    "city",
    "rovers",
    "athletic",
    "fc",
    "lib",
    "dem",
    "dems",
    "labour",
    "tory",
    "tories",
    "party",
    "club",
    "inc",
    "plc",
    "ltd",
}
_PARTY_CONTEXT = re.compile(r"\b(conservative|tory|labour|lib dem|liberal|party|ukip)\b", re.I)
_SPORT_CONTEXT = re.compile(r"\b(tennis|football|rugby|sport|sports|athletics|cricket|golf|olympic)\b", re.I)
_MUSIC_CONTEXT = re.compile(r"\b(pop|rock|music|soul|r&b|rap|hip-hop|jazz|country)\b", re.I)
_SCREEN_CONTEXT = re.compile(r"\b(film|movie|hollywood|tv|television|screen|soap|oscar)\b", re.I)


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    name = re.sub(r"'s$|’s$", "", name)
    return _HONORIFIC.sub("", name)


def _looks_like_person(name: str) -> bool:
    return bool(_NAME_OK.match(name)) and not ({t.lower() for t in name.split()} & _NOT_A_PERSON)


def role_to_job(role: str, context: str, category: str) -> str | None:
    """Map a role phrase to a job group.

    Several role words depend on context: a "director" is a film director in
    an entertainment story but a company director in a business one, and a
    "manager" is only a football manager in sport. ``context`` is the text
    around the role phrase and ``category`` the article's main category.
    Returns ``None`` when the cue is too ambiguous to use.
    """
    is_title = role[:1].isupper()  # "President Kerekou" vs "president of Wipro"
    role = role.lower()
    job = ROLE_GROUPS[role]
    if (
        role in {"director", "producer"}
        and category != "entertainment"
        and not _SCREEN_CONTEXT.search(context)
    ):
        return "Business Executive"
    if role in {"manager", "boss", "coach"} and category != "sport" and not _SPORT_CONTEXT.search(context):
        return "Business Executive"
    if role == "president" and not is_title and category in {"business", "tech"}:
        return "Business Executive"
    if (
        role in {"champion", "seed", "player", "captain"}
        and category != "sport"
        and not _SPORT_CONTEXT.search(context)
    ):
        return None
    if job == "Business Executive" and _PARTY_CONTEXT.search(context):
        return "Politician"
    if role == "star":
        for pattern, group in (
            (_SPORT_CONTEXT, "Athlete"),
            (_MUSIC_CONTEXT, "Musician"),
            (_SCREEN_CONTEXT, "Actor"),
        ):
            if pattern.search(context):
                return group
        if category == "sport":
            return "Athlete"
    return job


def find_role(text: str, start: int, end: int, window: int = 60) -> tuple[str, str] | None:
    """Return ``(role phrase, surrounding words)`` for the person at ``text[start:end]``.

    The role phrase keeps its original capitalisation ("President" as a title
    versus "president of Warner Home Video").
    """
    before = text[max(0, start - window) : start]
    before = re.split(r"[.!?\n]", before)[-1]  # stay inside the sentence
    match = BEFORE.search(before)
    if match:
        return match.group(1), before[: match.end(1)]
    after = re.split(r"[.!?\n]", text[end : end + window])[0]
    match = AFTER.match(after)
    return (match.group(1), after[: match.end(1)]) if match else None


def extract_personalities(entities: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    """Build one row per person with their job, evidence and articles.

    ``entities`` needs columns ``doc_id``, ``entity``, ``label``, ``start_char``,
    ``end_char``; ``texts`` maps ``doc_id`` to the article text the offsets
    refer to. Only people named in full (two or more words) at least once are
    kept, which removes most single-word tagging errors such as place names.
    """
    people = entities[entities["label"] == "PERSON"].copy()
    people["name"] = people["entity"].map(_clean_name)
    people = people[people["name"].map(_looks_like_person)]

    # Resolve surname-only mentions to the full name used in the same article.
    full_names: dict[str, dict[str, str]] = defaultdict(dict)
    for doc_id, name in people.loc[people["name"].str.contains(" "), ["doc_id", "name"]].itertuples(
        index=False
    ):
        full_names[doc_id].setdefault(name.split()[-1], name)
    people["person"] = [
        name if " " in name else full_names[doc].get(name)
        for doc, name in zip(people["doc_id"], people["name"], strict=True)
    ]
    people = people.dropna(subset=["person"])

    cues: dict[str, Counter] = defaultdict(Counter)
    evidence: dict[str, str] = {}
    docs: dict[str, set] = defaultdict(set)
    for row in people.itertuples(index=False):
        docs[row.person].add(row.doc_id)
        text = texts.get(row.doc_id)
        if text is None:
            continue
        found = find_role(text, row.start_char, row.end_char)
        group = role_to_job(*found, row.doc_id.split("/", 1)[0]) if found else None
        if group:
            cues[row.person][group] += 1
            if row.person not in evidence or group == cues[row.person].most_common(1)[0][0]:
                left = max(0, row.start_char - 50)
                evidence[row.person] = " ".join(text[left : row.end_char + 50].split())

    rows = []
    for person, doc_ids in docs.items():
        categories = Counter(d.split("/", 1)[0] for d in doc_ids)
        main_category = categories.most_common(1)[0][0]
        if cues[person]:
            job, votes = cues[person].most_common(1)[0]
            source, confidence = "context", votes / sum(cues[person].values())
        else:
            job, source, confidence = DOMAIN_FALLBACK[main_category], "topic", None
        rows.append(
            {
                "person": person,
                "job": job,
                "job_source": source,
                "cue_agreement": confidence,
                "n_cues": sum(cues[person].values()),
                "n_articles": len(doc_ids),
                "main_category": main_category,
                "evidence": evidence.get(person, ""),
                "example_articles": ";".join(sorted(doc_ids)[:5]),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["n_articles", "person"], ascending=[False, True], ignore_index=True)
