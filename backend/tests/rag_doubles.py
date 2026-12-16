"""Invented RAG sources and a fake embedding server: no real text, no network."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx2

from jazzbot.rag.embedder import Embedder
from jazzbot.rag.models import DIM

MODEL = "test-embed"
HEADER = "Invented Topic › Invented Section"  # unlike the title: a swap shows
# .invalid never resolves (RFC 6761): no test can reach a real site.
URL = "https://docs.invalid/invented-topic"
TEXTS = (
    "The zorblat is an invented instrument with seven brass loops.",
    "Plinkety rhythm is an invented groove in five beats.",
    "The quovian scale is invented and has nine notes.",
)
EMBEDDING = {
    "model": MODEL,
    "dim": DIM,
    "distance": "cosine",
    "doc_format": "{header}\\n{text}",  # a TOML escape: a newline once parsed
    "query_format": "{query}",
}


def node(folder: str, n: int, text: str) -> dict[str, Any]:
    """One chunks.jsonl line, shaped like the real ones."""
    metadata = {
        "source": folder,
        "header": HEADER,
        "title": "Invented Topic",
        "url": URL,
    }
    prev_id = f"{folder}:1-{n - 1}" if n else None
    return {
        "id": f"{folder}:1-{n}",
        "text": text,
        "prev_id": prev_id,
        "metadata": metadata,
    }


def write_source(
    data: Path,
    folder: str = "alpha",
    nodes: list[dict[str, Any]] | None = None,
    *,
    raw: str | None = None,
    embedding: dict[str, Any] | None = None,
    **toml: Any,
) -> Path:
    """DATA/<folder>/source.toml and chunks.jsonl; sha256 and chunks match the file
    unless overridden in `toml`, `raw` replaces the file's content."""
    directory = data / folder
    directory.mkdir(parents=True, exist_ok=True)
    nodes = nodes or [node(folder, i, t) for i, t in enumerate(TEXTS)]
    content = raw if raw is not None else "".join(json.dumps(n) + "\n" for n in nodes)
    (directory / "chunks.jsonl").write_text(content, encoding="utf-8")
    fields = {
        "name": "Invented Test Set",
        "license": "CC0-1.0",
        "citation": "Invented for the tests",
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
        "chunks": len(content.splitlines()),
    } | toml
    lines = [f"{k} = {json.dumps(v)}" for k, v in fields.items()] + ["[embedding]"]
    # json.dumps would escape the backslash of doc_format's \n: written as is.
    lines += [
        f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v}"
        for k, v in (EMBEDDING | (embedding or {})).items()
    ]
    (directory / "source.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def vector(text: str, salt: str = "") -> list[float]:
    """A deterministic bag of words: shared words make vectors close. Dimension 0 is
    always set, so no vector is zero (cosine needs a norm)."""
    values = [1.0] + [0.0] * (DIM - 1)
    for word in re.findall(r"\w+", text.lower()):
        digest = hashlib.blake2b((salt + word).encode(), digest_size=4).digest()
        values[1 + int.from_bytes(digest) % (DIM - 1)] += 1.0
    return values


class FakeEmbeddings:
    """Mock transport for POST /embeddings (OpenAI format). `salt` makes another
    "model"; `fail_on` (1-based) answers that request with a 500."""

    def __init__(self, salt: str = "", fail_on: int | None = None, dim: int = DIM):
        self.salt, self.fail_on, self.dim = salt, fail_on, dim
        self.requests: list[dict[str, Any]] = []  # each request body, as sent

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if len(self.requests) == self.fail_on:
            return httpx2.Response(500, json={"error": {"message": "down"}})
        data = [
            {"index": i, "embedding": vector(t, self.salt)[: self.dim]}
            for i, t in enumerate(body["input"])
        ]
        return httpx2.Response(200, json={"data": data, "model": body["model"]})


def embedder(handler: Any, model: str = MODEL) -> Embedder:
    """An Embedder whose requests go to `handler`, never to the network."""
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(handler), base_url="http://embed.test/v1"
    )
    return Embedder(client, model=model, dim=DIM)
