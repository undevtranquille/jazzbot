"""search_docs: the reference passages nearest the agent's query, ready to cite."""

import time
from typing import Annotated, Any, Literal

from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy.ext.asyncio import AsyncEngine

from jazzbot import telemetry
from jazzbot.agent.tools.contract import Tool
from jazzbot.rag.embedder import Embedder
from jazzbot.rag.search import index_config, nearest

TOP_K = 10  # passages per call: evaluated as hit@10
# Bounds what one passage sends the LLM; above the usual passage size, so rarely cut.
MAX_PASSAGE_CHARS = 3000

DESCRIPTION = (
    "Search reference passages on jazz: history, musicians, styles, recordings,"
    " vocabulary, harmony, scales, voicings, progressions and practice. Call it for"
    " any jazz question you answer, so the answer is grounded in a reference; not"
    " for a piece's chord chart (find_tune, get_chart). query: your own short search"
    " for what you need, not the user's message copied; search once more with other"
    ' words if the passages miss the point. status "found": answer from the'
    " passages that answer the question, in their vocabulary, and cite each one you"
    ' use by its title and url. If none answers, or "empty": for facts, say you'
    " found no source; for harmony or practice, you may answer from your own"
    " knowledge and say it is not from a reference."
)


class SearchDocsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]


class PassageOut(BaseModel):
    title: str
    section: str
    url: str
    text: str


class SourceOut(BaseModel):
    title: str
    license: str
    citation: str


class DocsFound(BaseModel):
    status: Literal["found"] = "found"
    passages: list[PassageOut]  # closest first
    sources: list[SourceOut]  # each distinct source, for its license and citation


class DocsEmpty(BaseModel):
    status: Literal["empty"] = "empty"


def build_search_docs(
    engine: AsyncEngine, embedder: Embedder, *, log_content: bool
) -> Tool:
    async def search_docs(args: SearchDocsIn) -> DocsFound | DocsEmpty:
        # Ids and scores are not user content; the query is (GDPR, as llm.call).
        fields: dict[str, Any] = {"model": embedder.model, "top_k": TOP_K}
        if log_content:
            fields["query"] = args.query
        kind = OpenInferenceSpanKindValues.RETRIEVER
        with telemetry.traced("rag.search", kind, fields) as span:
            # Connections are held for the queries only, never during the HTTP call.
            async with engine.connect() as conn:
                configs = await index_config(conn)
            if not configs:
                return DocsEmpty()
            # Vectors from another model are not comparable: the ranking would be noise.
            if len(configs) != 1 or configs[0][0] != embedder.model:
                raise ValueError("the index was not built with EMBED_MODEL alone")

            start = time.perf_counter()
            embed = OpenInferenceSpanKindValues.EMBEDDING
            with telemetry.span("rag.embed", embed) as embed_span:
                embed_span.set_attribute(
                    SpanAttributes.EMBEDDING_MODEL_NAME, embedder.model
                )
                [vector] = await embedder.embed(
                    [configs[0][1].format(query=args.query)]
                )
            fields["embed_ms"] = round((time.perf_counter() - start) * 1000)

            async with engine.connect() as conn:
                passages = await nearest(conn, vector, TOP_K)
            fields["chunk_ids"] = [p.id for p in passages]
            fields["scores"] = [round(p.score, 3) for p in passages]
            for i, p in enumerate(passages):
                doc = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}."
                span.set_attribute(doc + DocumentAttributes.DOCUMENT_ID, p.id)
                span.set_attribute(doc + DocumentAttributes.DOCUMENT_SCORE, p.score)
                if log_content:
                    span.set_attribute(
                        doc + DocumentAttributes.DOCUMENT_CONTENT, p.text
                    )

        sources = {
            p.source_title: SourceOut(
                title=p.source_title, license=p.license, citation=p.citation
            )
            for p in passages
        }
        return DocsFound(
            passages=[
                PassageOut(
                    title=p.title,
                    section=p.section,
                    url=p.url,
                    text=p.text[:MAX_PASSAGE_CHARS],
                )
                for p in passages
            ],
            sources=list(sources.values()),
        )

    return Tool(
        name="search_docs",
        description=DESCRIPTION,
        input_model=SearchDocsIn,
        output_models=(DocsFound, DocsEmpty),
        fn=search_docs,
    )
