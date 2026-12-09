"""Title search rules: pure, no I/O.

Normalization, for comparison only (the database keeps titles as written): casefold;
œ -> oe, æ -> ae; accents removed; & -> and; a trailing ", the" / ", a" / ", an"
removed (only after a comma: "in A" is a key); apostrophes removed; any other
non-alphanumeric character -> space; a leading article removed.

Grouping: rows with the same normalized title and composers are one tune found in
several sources. The group shows its smallest id and takes its best scores.

Status:
- exact: one group has the query's title (a non-empty one). If several do, the
  composer, when given and matching, breaks the tie. Only that candidate is returned.
- ambiguous: several groups have the exact title, and only they are listed;
  otherwise every group found is listed.
- not_found: no row.
The composer never removes a candidate: it matches when all of its words are among
one composer's words, and ranks matching groups first. Then similarity,
word_similarity (both descending), id. `more`: the list had over 5 groups.
"""

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Literal

MAX_CANDIDATES = 5

Status = Literal["exact", "ambiguous", "not_found"]

# NFKD leaves these ligatures whole.
_LIGATURES = str.maketrans({"œ": "oe", "Œ": "Oe", "æ": "ae", "Æ": "Ae"})
_APOSTROPHES = str.maketrans("", "", "'’ʼ")
_TRAILING_ARTICLE = re.compile(r",\s*(?:the|a|an)\s*$")
_ARTICLES = {"the", "a", "an"}


@dataclass(frozen=True)
class Row:
    id: int
    title: str
    composers: str
    year: int | None
    similarity: float
    word_similarity: float


@dataclass(frozen=True)
class Decision:
    status: Status
    candidates: list[Row]
    more: bool


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.translate(_LIGATURES))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _words(text: str) -> list[str]:
    folded = strip_accents(text.casefold()).replace("&", " and ")
    return re.findall(r"[^\W_]+", folded.translate(_APOSTROPHES))


def normalize_title(title: str) -> str:
    words = _words(_TRAILING_ARTICLE.sub("", strip_accents(title.casefold())))
    if words and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(words)


def _composer_matches(wanted: set[str], composers: str) -> bool:
    return any(wanted <= set(_words(name)) for name in composers.split(";"))


def _groups(rows: list[Row]) -> dict[str, list[Row]]:
    """Normalized title -> one row per tune: smallest id, best scores."""
    tunes: dict[tuple[str, tuple[str, ...]], list[Row]] = {}
    for row in rows:
        names = tuple(sorted(" ".join(_words(n)) for n in row.composers.split(";")))
        tunes.setdefault((normalize_title(row.title), names), []).append(row)
    by_title: dict[str, list[Row]] = {}
    for (title, _), same in tunes.items():
        best = max(same, key=lambda r: (r.similarity, r.word_similarity))
        shown = min(same, key=lambda r: r.id)
        by_title.setdefault(title, []).append(
            replace(
                shown,
                similarity=best.similarity,
                word_similarity=best.word_similarity,
            )
        )
    return by_title


def decide(rows: list[Row], title: str, composer: str | None) -> Decision:
    by_title = _groups(rows)
    query = normalize_title(title)
    wanted = set(_words(composer or ""))

    def matches(group: Row) -> bool:
        return bool(wanted) and _composer_matches(wanted, group.composers)

    exact = by_title.get(query, []) if query else []
    if len(exact) > 1 and any(map(matches, exact)):
        exact = [g for g in exact if matches(g)]
    if len(exact) == 1:
        return Decision("exact", exact, False)
    listed = exact or [g for groups in by_title.values() for g in groups]
    if not listed:
        return Decision("not_found", [], False)
    listed.sort(key=lambda g: (not matches(g), -g.similarity, -g.word_similarity, g.id))
    return Decision("ambiguous", listed[:MAX_CANDIDATES], len(listed) > MAX_CANDIDATES)
