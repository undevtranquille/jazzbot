"""The embedding client against a mock transport: request, response, refusals."""

import asyncio
import json

import httpx2
import pytest
from rag_doubles import MODEL, FakeEmbeddings, embedder, vector

from jazzbot.rag.embedder import EmbeddingError


def test_request_and_ordered_vectors() -> None:
    urls: list[str] = []

    def reversed_answer(request: httpx2.Request) -> httpx2.Response:
        # The server may answer out of order: each vector carries its index.
        urls.append(str(request.url))
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": vector(t)} for i, t in enumerate(texts)]
        return httpx2.Response(200, json={"data": data[::-1]})

    fake = FakeEmbeddings()
    vectors = asyncio.run(embedder(fake).embed(["first", "second"]))
    reordered = asyncio.run(embedder(reversed_answer).embed(["first", "second"]))

    assert fake.requests == [{"model": MODEL, "input": ["first", "second"]}]
    assert vectors == reordered == [vector("first"), vector("second")]
    assert urls == ["http://embed.test/v1/embeddings"]


@pytest.mark.parametrize(
    "body",
    [
        {"data": [{"index": 0, "embedding": [1.0] * 1023}]},  # wrong dimension
        {"data": []},  # wrong count
        {"unexpected": True},  # malformed
    ],
)
def test_bad_answer_raises(body: object) -> None:
    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=body)

    with pytest.raises(EmbeddingError):
        asyncio.run(embedder(answer).embed(["x"]))


def test_http_error_raises() -> None:
    with pytest.raises(httpx2.HTTPStatusError):
        asyncio.run(embedder(FakeEmbeddings(fail_on=1)).embed(["x"]))


def test_empty_input_makes_no_request() -> None:
    fake = FakeEmbeddings()

    assert asyncio.run(embedder(fake).embed([])) == []
    assert fake.requests == []
