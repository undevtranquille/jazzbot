"""POST /v1/chat and the guest's conversation, kept by the server (GET, DELETE)."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import AfterValidator, BaseModel

from jazzbot import traces
from jazzbot.agent.agent import Agent, AgentStepLimit
from jazzbot.agent.conversations import Conversations
from jazzbot.api.auth import require_token
from jazzbot.llm.gateway import LLMError

# Caps bounding the demo's cost, checked by validation (422) before any LLM call.
MAX_USER_WORDS = 100
# Char cap = this × word cap, so a long word without spaces is still caught.
CHARS_PER_WORD = 10
# A longer reply is cut: it is kept in memory and sent back to the LLM each turn.
MAX_REPLY_CHARS = 5000
STEP_LIMIT_REPLY = "I couldn't reach a conclusion. Try asking a simpler question."

router = APIRouter()


def _check_message(message: str) -> str:
    # Characters first, so split() never runs on an oversized string.
    if len(message) > MAX_USER_WORDS * CHARS_PER_WORD:
        raise ValueError(f"more than {MAX_USER_WORDS * CHARS_PER_WORD} characters")
    words = len(message.split())
    if words == 0:
        raise ValueError("empty message")
    if words > MAX_USER_WORDS:
        raise ValueError(f"more than {MAX_USER_WORDS} words")
    return message


class ChatRequest(BaseModel):
    message: Annotated[str, AfterValidator(_check_message)]
    conversation_id: UUID | None = None  # none: start a new conversation


class ChatResponse(BaseModel):
    # First: scripts/smoke.sh reads it from the start of the body.
    conversation_id: UUID
    reply: str


class StoredMessage(BaseModel):
    role: str
    content: str


class ConversationResponse(BaseModel):
    conversation_id: UUID
    messages: list[StoredMessage]


def get_agent(request: Request) -> Agent:
    agent: Agent = request.app.state.agent
    return agent


def get_conversations(request: Request) -> Conversations:
    conversations: Conversations = request.app.state.conversations
    return conversations


Sub = Annotated[str, Depends(require_token)]
Memory = Annotated[Conversations, Depends(get_conversations)]


# These routes stay `async def`: Conversations relies on it.
@router.post("/chat")
async def chat(
    body: ChatRequest,
    sub: Sub,
    conversations: Memory,
    agent: Annotated[Agent, Depends(get_agent)],
) -> ChatResponse:
    conversation = conversations.begin(sub, body.conversation_id)
    trace_token = traces.conversation_id.set(str(conversation.id))
    # Fixed body: the endpoint is public, and the error type is already traced.
    unavailable = HTTPException(status_code=503, detail="LLM unavailable")
    question = {"role": "user", "content": body.message}
    try:
        reply = await agent.run([*conversation.messages, question])
        if not reply.strip():
            # The model wrote nothing: storing it would leave a question unanswered.
            raise unavailable
        reply = reply[:MAX_REPLY_CHARS]
        conversations.save(conversation, question, reply)
    except AgentStepLimit:
        # The model did not conclude, the server did not fail: a fixed reply, 200.
        reply = STEP_LIMIT_REPLY
        conversations.save(conversation, question, reply)
    except LLMError:
        raise unavailable from None
    finally:
        conversations.end(conversation)
        traces.conversation_id.reset(trace_token)
    return ChatResponse(conversation_id=conversation.id, reply=reply)


@router.get("/conversation")
async def read_conversation(sub: Sub, conversations: Memory) -> ConversationResponse:
    conversation = conversations.get(sub)
    return ConversationResponse(
        conversation_id=conversation.id,
        messages=[StoredMessage.model_validate(m) for m in conversation.messages],
    )


@router.delete("/conversation", status_code=204)
async def delete_conversation(sub: Sub, conversations: Memory) -> None:
    conversations.delete(sub)
