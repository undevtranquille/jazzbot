"""Embedding client: the OpenAI embeddings format over httpx2.

Any compatible server works (Ollama's /v1, vLLM, TEI, a cloud provider). Not the openai
SDK: only the LLM gateway imports it. Tests inject a client with a mock transport.
"""

from collections.abc import Sequence

import httpx2
from pydantic import BaseModel, ValidationError

from jazzbot.config import Settings


class EmbeddingError(Exception):
    """The server answered, but not with one vector of the right size per text."""


class _EmbeddingItem(BaseModel):
    index: int
    embedding: list[float]


class _EmbeddingResponse(BaseModel):
    data: list[_EmbeddingItem]


class Embedder:
    def __init__(self, client: httpx2.AsyncClient, model: str, dim: int) -> None:
        self._client = client
        self.model = model
        self.dim = dim

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order. Raises httpx2.HTTPError or EmbeddingError."""
        if not texts:
            return []
        # Relative path, joined to base_url: …/v1 → …/v1/embeddings.
        response = await self._client.post(
            "embeddings", json={"model": self.model, "input": list(texts)}
        )
        response.raise_for_status()
        try:
            items = _EmbeddingResponse.model_validate_json(response.content).data
        except ValidationError:
            raise EmbeddingError("malformed response") from None  # never the body
        # Each vector carries its index: the order of the answer is not guaranteed.
        items.sort(key=lambda item: item.index)
        if [i.index for i in items] != list(range(len(texts))):
            raise EmbeddingError(
                f"vector count or indexes differ from {len(texts)} texts"
            )
        if any(len(i.embedding) != self.dim for i in items):
            raise EmbeddingError(f"vector dimension is not {self.dim}")
        return [i.embedding for i in items]

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedder(settings: Settings, dim: int) -> Embedder:
    # A key only for a provider that needs one; a local server takes none.
    key = settings.embed_api_key
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
    client = httpx2.AsyncClient(
        base_url=str(settings.embed_base_url),
        timeout=settings.embed_timeout,
        headers=headers,
    )
    return Embedder(client, settings.embed_model, dim)
