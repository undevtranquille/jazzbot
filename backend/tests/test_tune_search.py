"""Title search rules (charts/search.py): normalization and status decision, no DB."""

import pytest

from jazzbot.charts.search import Row, decide, normalize_title


def row(
    id: int,
    title: str,
    composers: str = "Kkkk, L.",
    *,
    sim: float = 0.5,
    wsim: float = 0.5,
) -> Row:
    return Row(
        id=id,
        title=title,
        composers=composers,
        year=None,
        similarity=sim,
        word_similarity=wsim,
    )


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        ("AAAA bbbb", "Aaaa  Bbbb", True),
        ("Éeee Ffff", "Eeee Ffff", True),
        ("Œeee Ææææ", "Oeeee Aeaeaeae", True),
        ("Aaaa & Bbbb", "Aaaa and Bbbb", True),
        ("Aaaa's Bbbb-Cccc!", "Aaaas Bbbb Cccc", True),
        ("The Aaaa Bbbb", "Aaaa Bbbb", True),
        ("Aaaa Bbbb, The", "Aaaa Bbbb", True),
        # A final article is dropped only after a comma: "in A" is a key.
        ("Aaaa in A", "Aaaa in", False),
        # An article alone leaves nothing.
        ("The", "", True),
    ],
)
def test_normalized_titles_are_equal(a: str, b: str, equal: bool) -> None:
    assert (normalize_title(a) == normalize_title(b)) is equal


TWO_EXACTS = [
    row(1, "Aaaa Bbbb", "Cccc, D.", sim=1.0, wsim=1.0),
    row(2, "Aaaa Bbbb", "Hhhh, J.", sim=1.0, wsim=1.0),
]
SIX_NEAR = [
    row(i, title, sim=sim, wsim=1.0)
    for i, (title, sim) in enumerate(
        [
            ("Aaaa Gggg", 0.9),
            ("Aaaa Hhhh", 0.8),
            ("Aaaa Jjjj", 0.7),
            ("Aaaa Kkkk", 0.6),
            ("Aaaa Llll", 0.5),
            ("Aaaa Mmmm", 0.4),
        ],
        start=1,
    )
]


@pytest.mark.parametrize(
    ("rows", "query", "composer", "status", "ids", "more"),
    [
        pytest.param(
            [row(1, "Aaaa Bbbb", sim=1.0, wsim=1.0), row(2, "Aaaa Bbbb Gggg", sim=0.7)],
            "Aaaa Bbbb", None, "exact", [1], False,
            id="single exact: only its candidate",
        ),
        pytest.param(
            TWO_EXACTS, "Aaaa Bbbb", None, "ambiguous", [1, 2], False,
            id="two exacts by different composers",
        ),
        pytest.param(
            [
                row(1, "Aaaa Bbbb", "Cccc, D.", sim=1.0, wsim=1.0),
                row(3, "Aaaa Bbbb Gggg", sim=0.9, wsim=1.0),
                row(2, "Aaaa Bbbb, The", "Hhhh, J.", sim=0.8, wsim=1.0),
            ],
            "Aaaa Bbbb", None, "ambiguous", [1, 2], False,
            id="two exacts plus a close neighbour: only the exacts",
        ),
        pytest.param(
            [
                row(7, "Aaaa Bbbb", "Cccc, D.", sim=1.0, wsim=1.0),
                row(3, "AAAA BBBB", "Cccc, D.", sim=0.6, wsim=1.0),
            ],
            "Aaaa Bbbb", None, "exact", [3], False,
            id="same tune in two sources: one candidate, smallest id",
        ),
        pytest.param(
            TWO_EXACTS, "Aaaa Bbbb", "D. Cccc", "exact", [1], False,
            id="composer breaks the tie",
        ),
        pytest.param(
            TWO_EXACTS, "Aaaa Bbbb", "Kkkk", "ambiguous", [1, 2], False,
            id="unmatched composer removes nothing",
        ),
        pytest.param(
            [row(1, "Aaaa Bbbb Gggg", sim=0.3, wsim=1.0)],
            "Gggg", None, "ambiguous", [1], False,
            id="one near candidate is never accepted alone",
        ),
        pytest.param(
            [row(1, "Aaaa Gggg", sim=0.4, wsim=0.7), row(2, "Aaaa Hhhh", sim=0.6, wsim=0.7)],
            "Aaaa", None, "ambiguous", [2, 1], False,
            id="several near candidates, ordered by similarity",
        ),
        pytest.param(
            [row(1, "Aaaa Gggg", sim=0.5, wsim=0.6), row(2, "Aaaa Hhhh", sim=0.5, wsim=0.8)],
            "Aaaa", None, "ambiguous", [2, 1], False,
            id="equal similarity: word_similarity decides, not id",
        ),
        pytest.param(
            [], "Aaaa", None, "not_found", [], False,
            id="no rows",
        ),
        pytest.param(
            SIX_NEAR, "Aaaa", None, "ambiguous", [1, 2, 3, 4, 5], True,
            id="six groups: five candidates and more",
        ),
    ],
)  # fmt: skip
def test_status(
    rows: list[Row],
    query: str,
    composer: str | None,
    status: str,
    ids: list[int],
    more: bool,
) -> None:
    decision = decide(rows, query, composer)

    assert decision.status == status
    assert [c.id for c in decision.candidates] == ids
    assert decision.more is more
